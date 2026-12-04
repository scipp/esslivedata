# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Sciline workflow for monitor processing using StreamProcessor."""

from __future__ import annotations

from typing import NewType

import sciline
import scipp as sc
from ess.reduce.nexus.types import (
    EmptyMonitor,
    Filename,
    NeXusData,
    NeXusName,
    NeXusTransformation,
    RawMonitor,
    SampleRun,
)
from ess.reduce.unwrap import GenericUnwrapWorkflow
from ess.reduce.unwrap.types import LookupTableRelativeErrorThreshold, WavelengthMonitor
from scippnexus import NXmonitor

from ..config.spectral_coords import SpectralAxis, spectral_output_name
from ..config.workflow_spec import Temporality
from ..preprocessors.accumulation_mode import AccumulationMode, Cumulative, Current
from .geometry_signal import geometry_signal
from .lut_context import monitor_lookup_table
from .monitor_workflow_specs import MonitorHistogramOutputs
from .monitor_workflow_types import (
    AccumulatedMonitorHistogram,
    HistogramEdges,
    HistogramRangeHigh,
    HistogramRangeLow,
    MonitorCountsInRange,
    MonitorCountsTotal,
    MonitorHistogram,
)
from .spectral_range import select_spectral_range

MONITOR_TRANSFORM = 'monitor_transform'
"""Coord name carrying :data:`MonitorGeometry` on the accumulated histogram."""

MonitorGeometry = NewType('MonitorGeometry', sc.Variable | None)
"""Scalar geometry signal stamped onto the histogram as the ``MONITOR_TRANSFORM``
coord, used by the cumulative accumulator to reset on a monitor move.

Holds the monitor's resolved ``NeXusTransformation``. Mirrors the detector view's
``DetectorGeometry``: a 0-dim transform is the only signal that survives the
histogram's collapse over the pixel dimension, so it works for both single-point
and pixellated monitors, where a per-pixel ``position`` coord would be dropped.
``None`` when no geometry is loaded (TOA without a NeXus file): a move is then
undetectable and no coord is stamped."""


def monitor_geometry(
    transform: NeXusTransformation[NXmonitor, SampleRun],
) -> MonitorGeometry:
    """Expose the monitor's resolved placement as the geometry-change signal.

    Inserted only when a geometry file is loaded; otherwise :data:`MonitorGeometry`
    is set to ``None``. See
    :func:`~ess.livedata.workflows.geometry_signal.geometry_signal`.
    """
    return MonitorGeometry(geometry_signal(transform))


def _histogram_monitor(
    data: sc.DataArray,
    edges: sc.Variable,
    event_coord: str,
    geometry: sc.Variable | None,
) -> sc.DataArray:
    """
    Common histogram logic for monitor data.

    Parameters
    ----------
    data:
        Monitor data (binned events or histogram).
    edges:
        Bin edges for histogramming.
    event_coord:
        Name of the event coordinate to histogram by (e.g., 'event_time_offset', 'tof').
    geometry:
        Scalar geometry signal stamped as the ``MONITOR_TRANSFORM`` coord so the
        cumulative accumulator can reset on a monitor move. ``None`` stamps nothing.
        Survives the collapse over the pixel dimension, unlike a per-pixel
        ``position`` coord.
    """
    target_dim = edges.dim

    if data.is_binned:
        # Event-mode: binned events from preprocessor
        # Convert edges to match the event coordinate unit and rename dimension
        event_unit = data.bins.coords[event_coord].unit
        edges_converted = edges.to(unit=event_unit).rename_dims(
            {target_dim: event_coord}
        )
        hist = data.hist({event_coord: edges_converted}, dim=data.dims)
        # Rename dimension and coordinate back to target dimension and unit
        hist = hist.rename_dims({event_coord: target_dim})
        hist.coords[target_dim] = hist.coords.pop(event_coord).to(unit=edges.unit)
    else:
        # Histogram-mode: already histogrammed from Cumulative preprocessor
        # Rename dimension if needed
        if data.dim != target_dim:
            data = data.rename({data.dim: target_dim})
        # Convert coordinate unit to match target edges
        coord = data.coords.get(target_dim).to(unit=edges.unit, dtype=edges.dtype)
        hist = data.assign_coords({target_dim: coord}).rebin({target_dim: edges})

    if geometry is not None:
        hist.coords[MONITOR_TRANSFORM] = geometry
    return hist


def histogram_raw_monitor(
    data: RawMonitor[SampleRun, NXmonitor],
    edges: HistogramEdges,
    geometry: MonitorGeometry,
) -> MonitorHistogram:
    """Histogram or rebin monitor data by time-of-arrival."""
    return MonitorHistogram(
        _histogram_monitor(data, edges, 'event_time_offset', geometry)
    )


def histogram_wavelength_monitor(
    data: WavelengthMonitor[SampleRun, NXmonitor],
    edges: HistogramEdges,
    geometry: MonitorGeometry,
) -> MonitorHistogram:
    """Histogram or rebin monitor data by wavelength."""
    return MonitorHistogram(_histogram_monitor(data, edges, 'wavelength', geometry))


def accumulated_monitor_histogram(
    hist: MonitorHistogram,
) -> AccumulatedMonitorHistogram[AccumulationMode]:
    """Route the histogram to the accumulation-mode-specific accumulator.

    The histogram is computed once and accumulated differently based on the
    accumulation mode type parameter (cumulative vs window). Sciline
    instantiates this provider for each concrete mode.
    """
    return AccumulatedMonitorHistogram[AccumulationMode](hist)


def counts_total(
    hist: AccumulatedMonitorHistogram[AccumulationMode],
) -> MonitorCountsTotal[AccumulationMode]:
    """Total counts, for the given accumulation mode.

    Carries the spectral interval of all bins as coords, see
    :func:`~ess.livedata.workflows.spectral_range.select_spectral_range`.
    """
    return MonitorCountsTotal[AccumulationMode](select_spectral_range(hist, None).sum())


def counts_in_range(
    hist: AccumulatedMonitorHistogram[AccumulationMode],
    low: HistogramRangeLow,
    high: HistogramRangeHigh,
) -> MonitorCountsInRange[AccumulationMode]:
    """Counts within range filter, for the given accumulation mode.

    Carries the summed spectral interval as coords, see
    :func:`~ess.livedata.workflows.spectral_range.select_spectral_range`.
    """
    in_range = select_spectral_range(hist, (low, high))
    return MonitorCountsInRange[AccumulationMode](in_range.sum())


def build_monitor_workflow(
    spectral_axis: SpectralAxis = SpectralAxis.toa,
) -> sciline.Pipeline:
    """
    Build the base sciline workflow for monitor processing.

    Uses GenericUnwrapWorkflow as the base, which provides wavelength conversion
    via lookup table. The spectral axis determines which histogram provider is used:
    - toa: Uses RawMonitor (event_time_offset coordinate)
    - wavelength: Uses WavelengthMonitor (wavelength coordinate, converted via
      lookup table)

    Parameters
    ----------
    spectral_axis:
        Spectral axis to histogram along.
    """
    # GenericUnwrapWorkflow extends GenericNeXusWorkflow with unwrap providers, so it
    # can be used for both spectral axes. The axis determines which histogram
    # provider to use.
    workflow = GenericUnwrapWorkflow(run_types=[SampleRun], monitor_types=[NXmonitor])

    match spectral_axis:
        case SpectralAxis.toa:
            workflow.insert(histogram_raw_monitor)
        case SpectralAxis.wavelength:
            workflow.insert(histogram_wavelength_monitor)

    # Add downstream providers
    workflow.insert(accumulated_monitor_histogram)
    workflow.insert(counts_total)
    workflow.insert(counts_in_range)

    # No geometry by default; create_monitor_workflow inserts monitor_geometry
    # when a NeXus file is loaded, overriding this.
    workflow[MonitorGeometry] = MonitorGeometry(None)

    return workflow


def _create_minimal_empty_monitor() -> sc.DataArray:
    """
    Create a minimal EmptyMonitor for TOA when no geometry file is provided.

    This allows the workflow to run without loading monitor geometry from a file.
    The minimal structure is sufficient for TOA since no position-dependent
    calculations (like Ltotal) are needed.
    """
    # Minimal empty monitor structure - just needs to be compatible with
    # assemble_monitor_data which combines it with NeXusData
    return sc.DataArray(sc.scalar(0.0, unit='counts'))


def create_monitor_workflow(
    source_name: str,
    edges: sc.Variable,
    *,
    range_filter: tuple[sc.Variable, sc.Variable] | None = None,
    spectral_axis: SpectralAxis = SpectralAxis.toa,
    geometry_filename: str | None = None,
    reset_coord: str | None = MONITOR_TRANSFORM,
):
    """
    Factory for monitor workflow using StreamProcessor.

    The output names are those of :class:`MonitorHistogramOutputs` along
    ``spectral_axis`` (see
    :func:`~ess.livedata.config.spectral_coords.spectral_output_name`).

    Parameters
    ----------
    source_name:
        The monitor name (e.g., 'monitor_1'). Used as dynamic key for stream mapping
        and as the NeXus component name when loading geometry from file.
    edges:
        Bin edges for histogramming along ``spectral_axis``.
    range_filter:
        Optional (low, high) range for ratemeter counts.
    spectral_axis:
        Spectral axis to histogram along.
    geometry_filename:
        Path to NeXus file containing monitor geometry. Required for wavelength
        (needed for Ltotal computation). Optional for TOA.
    reset_coord:
        The cumulative histogram resets when this scalar coord changes, so a
        moving monitor restarts accumulation rather than summing across
        configurations. Defaults to :data:`MONITOR_TRANSFORM`, the monitor's
        resolved placement, stamped whenever a geometry file is loaded (along
        either spectral axis). This mirrors the detector view's reset-on-move and,
        being a 0-dim transform, survives the histogram's collapse over the pixel
        dimension -- a per-pixel ``position`` coord would be dropped, so a
        pixellated monitor's move would go undetected. When no geometry is loaded
        (TOA without a NeXus file) the coord is absent and the reset is a
        no-op, matching the fact that a move is then undetectable. Pass ``None`` to
        disable (e.g. reduction-style accumulation across positions).
    """
    from ..preprocessors.accumulators import make_no_copy_accumulator_pair
    from .stream_processor_workflow import StreamProcessorWorkflow

    if spectral_axis == SpectralAxis.wavelength and geometry_filename is None:
        raise ValueError(
            "geometry_filename is required for wavelength (needed for Ltotal)"
        )

    workflow = build_monitor_workflow(spectral_axis=spectral_axis)
    workflow[HistogramEdges] = edges

    if range_filter is not None:
        workflow[HistogramRangeLow] = range_filter[0].to(unit=edges.unit)
        workflow[HistogramRangeHigh] = range_filter[1].to(unit=edges.unit)
    else:
        workflow[HistogramRangeLow] = edges[edges.dim, 0]
        workflow[HistogramRangeHigh] = edges[edges.dim, -1]

    # Configure geometry source
    if geometry_filename is not None:
        # Load geometry from NeXus file (required for wavelength)
        workflow[Filename[SampleRun]] = geometry_filename
        workflow[NeXusName[NXmonitor]] = source_name
        # Geometry available: expose the placement so a move resets accumulation.
        workflow.insert(monitor_geometry)
    else:
        # TOA without geometry file: provide minimal EmptyMonitor directly.
        # MonitorGeometry stays None (set by build_monitor_workflow): a move is
        # undetectable without geometry, so there is nothing to reset on.
        workflow[EmptyMonitor[SampleRun, NXmonitor]] = _create_minimal_empty_monitor()

    # The lookup table arrives as context from the LUT workflow. Inserting the
    # provider is the whole of the wiring: the instrument declares which stream
    # carries its key, and the build gates the job on that stream only if the
    # targets reach the provider. Hence the unconditional insert -- along TOA
    # nothing reaches it, so the job neither waits for the table nor needs one
    # (ADR 0010).
    workflow.insert(monitor_lookup_table)
    if spectral_axis == SpectralAxis.wavelength:
        workflow[LookupTableRelativeErrorThreshold] = {source_name: float('inf')}

    # Only the histogram is accumulated; the scalar totals are derived from the
    # accumulated histogram per mode during finalize, not accumulated separately.
    cumulative, window = make_no_copy_accumulator_pair(
        reset_coords=() if reset_coord is None else (reset_coord,)
    )
    target_keys = {
        'cumulative': AccumulatedMonitorHistogram[Cumulative],
        'current': AccumulatedMonitorHistogram[Current],
        'counts_total': MonitorCountsTotal[Current],
        'counts_in_toa_range': MonitorCountsInRange[Current],
        'counts_total_cumulative': MonitorCountsTotal[Cumulative],
        'counts_in_toa_range_cumulative': MonitorCountsInRange[Cumulative],
    }
    return StreamProcessorWorkflow(
        workflow,
        # Inject preprocessor output as NeXusData; GenericNeXusWorkflow
        # providers will assemble monitor data to produce RawMonitor.
        # For wavelength, GenericUnwrapWorkflow providers convert RawMonitor to
        # WavelengthMonitor.
        dynamic_keys={source_name: NeXusData[NXmonitor, SampleRun]},
        target_keys={
            spectral_output_name(MonitorHistogramOutputs, name, spectral_axis): key
            for name, key in target_keys.items()
        },
        accumulators={
            AccumulatedMonitorHistogram[Cumulative]: cumulative,
            AccumulatedMonitorHistogram[Current]: window,
        },
        window_outputs=[
            spectral_output_name(MonitorHistogramOutputs, name, spectral_axis)
            for name in MonitorHistogramOutputs.fields_with(Temporality.window)
        ],
    )
