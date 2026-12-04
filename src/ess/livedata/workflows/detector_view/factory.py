# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Factory for detector view Sciline workflow creation.

This module provides the DetectorViewScilineFactory for creating detector view
workflows with configurable projection types and parameters.
"""

from __future__ import annotations

import scipp as sc
from ess.reduce.nexus.types import NeXusData, SampleRun
from ess.reduce.unwrap.types import LookupTableRelativeErrorThreshold
from scippnexus import NXdetector

# Import types unconditionally for runtime type hint resolution
# (used by workflow_factory.attach_factory to inspect parameter types)
from ...config.roi_names import get_roi_mapper, roi_stream_name
from ...config.spectral_coords import SpectralAxis, spectral_output_name
from ...config.workflow_spec import Temporality
from ...preprocessors.accumulators import make_no_copy_accumulator_pair
from ...preprocessors.downsample_pixel_ids import SOURCE_RESOLUTION
from ..detector_view_specs import DetectorViewParamsBase, make_detector_view_outputs
from ..lut_context import detector_lookup_table
from ..stream_processor_workflow import StreamProcessorWorkflow
from ..workflow_factory import SplitWorkflow, WorkflowFactory
from .data_source import DetectorDataSource, DetectorNumberSource
from .providers import spectrum_view
from .types import (
    DETECTOR_TRANSFORM,
    SAMPLE_POSITION,
    AccumulatedHistogram,
    CountsInRange,
    CountsTotal,
    Cumulative,
    Current,
    DetectorImage,
    GeometricViewConfig,
    LogicalViewConfig,
    ROICountsInRange,
    ROIPolygonReadback,
    ROIPolygonRequest,
    ROIRectangleReadback,
    ROIRectangleRequest,
    ROISpectra,
    SpectrumView,
    SpectrumViewTransform,
    UsePixelWeighting,
    ViewConfig,
)
from .workflow import (
    add_geometric_projection,
    add_logical_projection,
    create_base_workflow,
)


class DetectorViewFactory:
    """
    Factory for creating Sciline-based detector view workflows.

    This factory creates StreamProcessorWorkflow instances that use the
    Sciline-based detector view workflow for accumulating detector data
    and producing cumulative and current detector images.

    Supports two projection modes via ViewConfig:
    1. GeometricViewConfig: For xy_plane/cylinder_mantle_z projections
    2. LogicalViewConfig: For fold/slice transforms

    Parameters
    ----------
    data_source:
        Detector data source configuration. Use NeXusDetectorSource for
        loading geometry from a file, or DetectorNumberSource for fast
        file-less startup with logical views.
    view_config:
        View configuration. Can be a single config (applied to all sources)
        or a dict mapping source names to configs (for per-detector settings).
    """

    def __init__(
        self,
        *,
        data_source: DetectorDataSource,
        view_config: ViewConfig | dict[str, ViewConfig],
    ) -> None:
        self._data_source = data_source
        self._view_config = view_config

    def _get_config(self, source_name: str) -> ViewConfig:
        """Get the view config for a given source."""
        if isinstance(self._view_config, dict):
            return self._view_config[source_name]
        return self._view_config

    def make_workflow(
        self,
        source_name: str,
        params: DetectorViewParamsBase,
    ) -> StreamProcessorWorkflow | SplitWorkflow:
        """
        Factory method that creates a detector view workflow.

        Creates one workflow per spectral axis of the coordinate mode. In
        ``'both'`` mode they are returned as a :class:`SplitWorkflow` whose
        wavelength part waits for the lookup table. The ROI readbacks come from
        the first (primary) workflow only, so the output names of the two are
        disjoint.

        Parameters
        ----------
        source_name:
            Name of the detector source (e.g., 'panel_0').
        params:
            Workflow parameters containing coordinate mode, edges, and ranges.

        Returns
        -------
        :
            StreamProcessorWorkflow wrapping the Sciline-based detector view, or
            two of them in ``'both'`` mode. Every context input, the ROI request
            streams included (see :func:`bind_roi_requests`), is injected by the
            routing layer after creation.
        """
        axes = params.coordinate_mode.spectral_axes
        if SpectralAxis.wavelength in axes and isinstance(
            self._data_source, DetectorNumberSource
        ):
            raise ValueError(
                "Wavelength requires geometry for Ltotal computation; "
                "use NeXusDetectorSource instead of DetectorNumberSource"
            )
        primary, *deferred = (
            self._make_part(source_name, params, axis, roi_readbacks=axis == axes[0])
            for axis in axes
        )
        return SplitWorkflow(primary, *deferred) if deferred else primary

    def _make_part(
        self,
        source_name: str,
        params: DetectorViewParamsBase,
        axis: SpectralAxis,
        *,
        roi_readbacks: bool,
    ) -> StreamProcessorWorkflow:
        """Create the detector view workflow histogramming along ``axis``."""
        workflow = create_base_workflow(
            bins=params.edges(axis),
            event_coord=_EVENT_COORD[axis],
            histogram_slice=params.range_filter(axis),
            spectral_axis=axis,
        )

        # The lookup table arrives as context from the LUT workflow. Inserting
        # the provider is the whole of the wiring: the instrument declares which
        # stream carries its key, and the build gates the job on that stream
        # only if the targets reach the provider. Hence the unconditional insert
        # -- along TOA nothing reaches it, so the workflow neither waits for the
        # table nor needs one (ADR 0010).
        workflow.insert(detector_lookup_table)
        if axis == SpectralAxis.wavelength:
            workflow[LookupTableRelativeErrorThreshold] = {source_name: float('inf')}

        # Configure detector data source (EmptyDetector)
        self._data_source.configure_workflow(workflow, source_name)

        workflow[UsePixelWeighting] = params.pixel_weighting.enabled

        # Add projection based on config type
        config = self._get_config(source_name)
        match config:
            case GeometricViewConfig():
                add_geometric_projection(
                    workflow,
                    projection_type=config.projection_type,
                    resolution=config.resolution,
                    pixel_noise=config.pixel_noise,
                    flip_x=config.flip_x,
                )
                roi_support = True  # Geometric views always support ROI
            case LogicalViewConfig():
                # Bind source_name to the transform if provided
                if config.transform is not None:

                    def bound_transform(
                        da: sc.DataArray, transform=config.transform
                    ) -> sc.DataArray:
                        return transform(da, source_name)

                else:
                    bound_transform = None

                add_logical_projection(
                    workflow,
                    transform=bound_transform,
                    reduction_dim=config.reduction_dim,
                    reverse_dims=config.reverse_dims(source_name),
                )
                roi_support = config.roi_support

        # Target keys by the name of their field in the spec's outputs
        target_keys: dict[str, type] = {
            'cumulative': DetectorImage[Cumulative],
            'current': DetectorImage[Current],
            'counts_total': CountsTotal[Current],
            'counts_in_toa_range': CountsInRange[Current],
            'counts_total_cumulative': CountsTotal[Cumulative],
            'counts_in_toa_range_cumulative': CountsInRange[Cumulative],
        }

        if config.spectrum_view is not None:
            workflow.insert(spectrum_view)
            raw_transform = config.spectrum_view.transform
            if config.spectrum_view.params_model is not None:
                spectrum_params = params.spectrum_params  # type: ignore[attr-defined]

                def bound_spectrum_transform(
                    histogram: sc.DataArray,
                    _transform=raw_transform,
                    _params=spectrum_params,
                ) -> sc.DataArray:
                    return _transform(histogram, _params)

                workflow[SpectrumViewTransform] = bound_spectrum_transform
            else:
                workflow[SpectrumViewTransform] = raw_transform
            target_keys['spectrum_view'] = SpectrumView
        if roi_support:
            # Add ROI-related outputs only when supported
            target_keys.update(
                {
                    'roi_spectra_cumulative': ROISpectra[Cumulative],
                    'roi_spectra_current': ROISpectra[Current],
                    'roi_counts_in_range_cumulative': ROICountsInRange[Cumulative],
                    'roi_counts_in_range_current': ROICountsInRange[Current],
                }
            )
            if roi_readbacks:
                target_keys['roi_rectangle'] = ROIRectangleReadback
                target_keys['roi_polygon'] = ROIPolygonReadback
        # The time-of-arrival outputs of the spec; only its spectral fields are
        # renamed for a part along another axis.
        outputs = make_detector_view_outputs(
            roi_support=roi_support, spectrum_view=config.spectrum_view
        )
        window_outputs = [
            spectral_output_name(outputs, name, axis)
            for name in outputs.fields_with(Temporality.window)
        ]
        target_keys = {
            spectral_output_name(outputs, name, axis): key
            for name, key in target_keys.items()
        }

        # Reset the cumulative histogram when the detector moves: summing across a
        # move mixes incompatible geometries (geometric views shift screen bins;
        # wavelength views shift the per-pixel wavelength calibration). The coord is
        # stamped only for file-based sources, so this is a no-op for file-less
        # logical TOA views, which stay valid across a move. Wavelength views reset
        # on a sample move too, since it shifts Ltotal of every pixel.
        #
        # Reset it likewise when a downsampled detector's source resolution changes:
        # the target grid is unchanged, but counts remapped with a different stride
        # land in different pixels. Stamped only by DownsamplePixelIds, so this is a
        # no-op for detectors ingested at full resolution.
        cumulative, window = make_no_copy_accumulator_pair(
            reset_coords=(DETECTOR_TRANSFORM, SAMPLE_POSITION, SOURCE_RESOLUTION)
        )
        return StreamProcessorWorkflow(
            workflow,
            dynamic_keys={source_name: NeXusData[NXdetector, SampleRun]},
            target_keys=target_keys,
            window_outputs=window_outputs,
            accumulators={
                AccumulatedHistogram[Cumulative]: cumulative,
                AccumulatedHistogram[Current]: window,
            },
        )


_EVENT_COORD = {
    SpectralAxis.toa: 'event_time_offset',
    SpectralAxis.wavelength: 'wavelength',
}
"""Event coord histogrammed along each spectral axis."""


_ROI_REQUEST_KEYS = {
    'rectangle': ROIRectangleRequest,
    'polygon': ROIPolygonRequest,
}


def bind_roi_requests(workflow_factory: WorkflowFactory) -> None:
    """Bind the ROI request streams of every spec that publishes ROI readbacks.

    Called once from :meth:`~ess.livedata.config.instrument.Instrument.load_factories`.
    A spec whose outputs model carries the ROI readback fields is served by a
    detector-view graph with the ROI providers inserted, which cannot build
    without the request keys -- so the bindings follow from the outputs
    declaration and are derived here rather than restated next to each factory.
    The workflow-key import that forces this to live on the factory side, away
    from the ``specs.py`` the dashboard imports, is the only reason the two are
    declared apart at all.

    One spec-scope context binding per source and ROI geometry, naming the
    stream by :func:`~ess.livedata.config.roi_names.roi_stream_name`. The
    routing layer thereby subscribes each job to its view's requests and
    delivers them to ``set_context`` under the request key
    :func:`make_workflow` wired the ROI providers by.

    Each binding declares the empty request of its geometry as its default,
    because "nothing published" and "no ROI selected" are the same
    state. The gate therefore opens on the first tick and the job runs, rather
    than waiting for a selection that most jobs never receive. The stream is
    latched like any other context input, which together with the job-free name
    lets a selection be published before its job exists -- the latched value
    beats the default when the gate opens -- and survive a restart of it.

    The default is declared here and not in the base pipeline because
    ``StreamProcessor`` overwrites every context key when it takes the pipeline
    over; a value set on the pipeline for one would not survive.

    Two concurrent jobs of one view would therefore read one selection. The
    backend does not rule that out -- ``JobManager`` keys jobs by ``JobId``
    and never supersedes -- and multiple jobs per workflow remain supported;
    it is the dashboard that commits one generation at a time, stopping the
    previous job before starting the next.
    """
    mapper = get_roi_mapper()
    readback_keys = set(mapper.readback_keys)
    for registration in workflow_factory.registrations():
        spec = registration.spec
        if not readback_keys <= set(spec.outputs.model_fields):
            continue
        handle = workflow_factory.handle(spec.get_id())
        for source_name in spec.source_names:
            for geometry in mapper.geometries:
                handle.add_context_binding(
                    stream_name=roi_stream_name(
                        handle.workflow_id, source_name, geometry.readback_key
                    ),
                    workflow_key=_ROI_REQUEST_KEYS[geometry.geometry_type],
                    dependent_sources={source_name},
                    default=geometry.roi_class.to_concatenated_data_array({}),
                )
