# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Lightweight detector view spec registration.

This module provides spec registration for detector views WITHOUT importing
heavy dependencies like ess.reduce.live.raw. It should be imported by instrument
specs modules to register detector view specifications.

Factory implementations that use ess.reduce.live.raw are in detector_data.py
and should only be imported by backend services.
"""

from __future__ import annotations

import abc
import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import pydantic
import scipp as sc

from .. import parameter_models
from ..config import models
from ..config.roi_names import DETECTOR_AREA_COORD, DETECTOR_PIXELS_COORD
from ..config.spectral_coords import (
    spectral_edges_template_coords,
    spectral_range_template_coords,
)
from ..config.workflow_spec import (
    CumulativeOutput,
    OutputView,
    WindowOutput,
    WorkflowOutputsBase,
)

CoordinateMode = Literal['toa', 'wavelength']


class CoordinateModeSettings(pydantic.BaseModel):
    """Settings for coordinate mode selection."""

    mode: CoordinateMode = pydantic.Field(
        default='toa',
        description="Coordinate system for event data: 'toa' (time-of-arrival) "
        "or 'wavelength'.",
        json_schema_extra={
            'labels': {
                'toa': 'Time of arrival (TOA)',
                'wavelength': 'Wavelength',
            }
        },
    )


class TOAOnlyCoordinateModeSettings(CoordinateModeSettings):
    """Coordinate mode settings restricted to time-of-arrival.

    For specs that cannot convert to wavelength: the instrument has no lookup
    table, or the workflow is not wired to receive one.
    """

    mode: CoordinateMode = pydantic.Field(
        default='toa',
        description="Coordinate system for event data. Only TOA (time-of-arrival) "
        "is available for this workflow.",
        json_schema_extra={'labels': {'toa': 'Time of arrival (TOA)'}},
    )

    @pydantic.field_validator('mode')
    @classmethod
    def _validate_toa_only(cls, v: CoordinateMode) -> CoordinateMode:
        if v != 'toa':
            raise ValueError(
                f"Only 'toa' mode is supported for this workflow, got '{v}'. "
                "Wavelength mode needs a lookup table and detector geometry, "
                "which this workflow has no way to obtain."
            )
        return v


class DetectorViewParamsBase(pydantic.BaseModel, abc.ABC):
    """Common interface for detector-view parameter models.

    Subclasses expose the active coordinate mode together with the edges and
    range filter for that mode, so a single factory
    (:meth:`DetectorViewFactory.make_workflow`) serves every detector-view
    spec regardless of which coordinate modes it offers.
    """

    coordinate_mode: CoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for detector view.",
        default_factory=CoordinateModeSettings,
    )

    @abc.abstractmethod
    def get_active_edges(self) -> sc.Variable:
        """Return the edges for the active coordinate mode."""

    @abc.abstractmethod
    def get_active_range(self) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range filter for the active coordinate mode, if enabled."""


class PixelWeightingFields(pydantic.BaseModel):
    """Pixel weighting of the image, for views whose image pixels need it.

    Added by :func:`make_detector_view_params` to the params of geometric
    projections and of logical views weighting by area. Other logical views have
    the same number of detector pixels behind every image pixel, so weighting would
    only divide the image by a constant.
    """

    pixel_weighting: models.PixelWeighting = pydantic.Field(
        title="Pixel Weighting",
        description=(
            "Divide each image pixel by its weight. In geometric projections "
            "(xy-plane, cylinder) the weight is the number of detector pixels that "
            "map to the image pixel, averaged over the position noise, so the image "
            "shows the mean counts per detector pixel. This number varies across "
            "the image and can be fractional at module edges; without weighting, "
            "the image shows pixel density as well as count rate. In logical views "
            "of detectors with a known pixel size the weight is the total area of "
            "the detector pixels behind the image pixel, so the image shows "
            "counts/mm². Image pixels that no detector pixel maps to, such as gaps "
            "between detector modules, have no value (NaN). ROI outputs stay "
            "summed counts. To show them per detector pixel or per unit area, use "
            "'Per Detector Pixel' or 'Per Unit Area' in the plot settings."
        ),
        default_factory=models.PixelWeighting,
    )


class TOAHistogramFields(pydantic.BaseModel):
    """TOA range filter and histogram edges, shared by every detector-view model.

    Fields only — which mode is *active* stays with the concrete params model,
    so a both-modes model cannot silently inherit TOA as the answer.
    """

    toa_range: parameter_models.TOARange = pydantic.Field(
        title="Time of Arrival Range",
        description="Time of arrival range filter.",
        default=parameter_models.TOARange(),
    )
    toa_edges: parameter_models.TOAEdges = parameter_models.toa_edges_field()


class DetectorViewParams(TOAHistogramFields, DetectorViewParamsBase):
    """Detector-view parameters offering both coordinate modes."""

    # Wavelength settings
    wavelength_range: parameter_models.WavelengthRangeFilter = pydantic.Field(
        title="Wavelength Range",
        description="Wavelength range filter for wavelength mode.",
        default=parameter_models.WavelengthRangeFilter(),
    )
    wavelength_edges: parameter_models.WavelengthEdges = pydantic.Field(
        title="Wavelength Edges",
        description="Wavelength edges for histogramming in wavelength mode.",
        default=parameter_models.WavelengthEdges(
            start=1.0,
            stop=10.0,
            num_bins=100,
            unit=parameter_models.WavelengthUnit.ANGSTROM,
        ),
    )

    def get_active_edges(self) -> sc.Variable:
        """Return the edges for the currently selected coordinate mode."""
        match self.coordinate_mode.mode:
            case 'toa':
                return self.toa_edges.get_edges()
            case 'wavelength':
                return self.wavelength_edges.get_edges()

    def get_active_range(self) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range for the currently selected coordinate mode, if enabled."""
        match self.coordinate_mode.mode:
            case 'toa':
                return self.toa_range.range if self.toa_range.enabled else None
            case 'wavelength':
                return (
                    self.wavelength_range.range
                    if self.wavelength_range.enabled
                    else None
                )


class TOAOnlyDetectorViewParams(TOAHistogramFields, DetectorViewParamsBase):
    """Detector-view parameters restricted to time-of-arrival."""

    coordinate_mode: TOAOnlyCoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for detector view. Only TOA mode "
        "is available for this workflow.",
        default_factory=TOAOnlyCoordinateModeSettings,
    )

    def get_active_edges(self) -> sc.Variable:
        """Return the TOA edges."""
        return self.toa_edges.get_edges()

    def get_active_range(self) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the TOA range if enabled."""
        return self.toa_range.range if self.toa_range.enabled else None


@dataclass(frozen=True, slots=True)
class SpectrumViewSpec:
    """Per-instrument configuration enabling a spectrum-view output.

    Parameters
    ----------
    transform:
        Callable applied to the cumulative accumulated histogram to produce
        the spectrum view. Signature is ``(histogram,) -> spectrum_view`` when
        ``params_model`` is ``None``, else ``(histogram, params) -> spectrum_view``
        where ``params`` is an instance of ``params_model``.
    output_dims:
        Spatial output dimension names, used for the initial empty template of
        the ``spectrum_view`` field. The transform preserves the spectral axis
        of the input histogram (time-of-arrival or wavelength depending on mode),
        so it is not listed here.
    output_title:
        Human-readable title for the output field.
    extra_description:
        Instrument-specific description appended as a second paragraph to the
        base description.
    params_model:
        Optional pydantic model carrying runtime parameters for the transform.
        When provided, a ``spectrum_params`` field of this type is injected into
        the generated ``DetectorViewParams`` subclass and passed to the
        transform. When ``None`` (default), the transform takes only the
        histogram and no parameter widget is shown in the UI.
    params_description:
        Description for the ``spectrum_params`` field (only used when
        ``params_model`` is set).
    """

    transform: Callable[..., sc.DataArray]
    output_dims: list[str]
    output_title: str = 'Spectrum View'
    extra_description: str = ''
    params_model: type[pydantic.BaseModel] | None = None
    params_description: str = 'Runtime parameters for the spectrum-view.'

    @property
    def output_description(self) -> str:
        base = (
            'Accumulated histogram reshaped into a per-spatial-group spectrum. '
            'The last axis is the spectral coordinate of the input histogram '
            '(time-of-arrival or wavelength, depending on the workflow mode).'
        )
        if self.extra_description:
            return f'{base}\n\n{self.extra_description}'
        return base


def _make_nd_template(ndim: int) -> sc.DataArray:
    """Create an empty template for an output summed over the spectral axis."""
    coords = spectral_range_template_coords()
    if ndim == 0:
        return sc.DataArray(sc.scalar(0, unit='counts'), coords=coords)
    dims = [f'dim_{i}' for i in range(ndim)]
    return sc.DataArray(
        sc.zeros(dims=dims, shape=[0] * ndim, unit='counts'), coords=coords
    )


def _make_2d_template() -> sc.DataArray:
    """Create an empty 2D template."""
    return _make_nd_template(2)


def _make_0d_template() -> sc.DataArray:
    """Create an empty 0D template for scalar outputs."""
    return _make_nd_template(0)


def _make_roi_coords(*, per_area: bool) -> dict[str, sc.Variable]:
    """Create the empty coords shared by all per-ROI outputs.

    The ROI size is the ``detector_area`` coord for views weighting by area, else
    the ``detector_pixels`` coord.
    """
    size_coord, unit = (
        (DETECTOR_AREA_COORD, 'mm**2')
        if per_area
        else (DETECTOR_PIXELS_COORD, 'dimensionless')
    )
    return {
        'roi': sc.array(dims=['roi'], values=[], unit=None, dtype='int32'),
        size_coord: sc.array(dims=['roi'], values=[], unit=unit, dtype='float64'),
    }


def _make_roi_scalars_template(*, per_area: bool = False) -> sc.DataArray:
    """Create an empty template for one scalar per ROI."""
    return sc.DataArray(
        sc.zeros(dims=['roi'], shape=[0], unit='counts'),
        coords={
            **_make_roi_coords(per_area=per_area),
            **spectral_range_template_coords(),
        },
    )


def _make_roi_spectra_template(*, per_area: bool = False) -> sc.DataArray:
    """Create an empty template for stacked per-ROI spectra."""
    return sc.DataArray(
        sc.zeros(dims=['roi', 'time_of_arrival'], shape=[0, 0], unit='counts'),
        coords={
            **_make_roi_coords(per_area=per_area),
            **spectral_edges_template_coords(),
        },
    )


_ROI_SIZE_NOTE = (
    ' Each ROI carries its size, so plots can show counts per detector pixel, or '
    'per unit area for detectors with a known pixel size. Image pixels without a '
    'detector pixel behind them do not count. For detectors downsampled at ingest, '
    'a detector pixel is a pixel of the downsampled image.'
)


_BASE_DETECTOR_VIEWS: tuple[OutputView, ...] = (
    OutputView(
        name='image',
        title='Image',
        fields=('cumulative', 'current'),
        description=(
            'Detector image. With "since run start" shows accumulated counts; '
            'with "latest update" or a window, shows recent counts. With pixel '
            'weighting, shows the mean counts per detector pixel (geometric '
            'projections) or counts/mm² (logical views of detectors with a known '
            'pixel size).'
        ),
        params=(
            'coordinate_mode',
            'pixel_weighting',
            'toa_edges',
            'wavelength_edges',
        ),
    ),
    OutputView(
        name='total_counts',
        title='Total',
        fields=('counts_total_cumulative', 'counts_total'),
        description='Total number of detector events.',
    ),
    OutputView(
        name='total_in_range',
        title='Total in range',
        fields=('counts_in_toa_range_cumulative', 'counts_in_toa_range'),
        description=('Number of detector events within the configured range filter.'),
        params=('coordinate_mode', 'toa_range', 'wavelength_range'),
    ),
)


class DetectorViewOutputsBase(WorkflowOutputsBase):
    """Base outputs for detector view workflows (without ROI support)."""

    output_views: ClassVar[tuple[OutputView, ...]] = _BASE_DETECTOR_VIEWS

    # Field names are kept stable as wire-format identifiers (ResultKey, da00
    # serialisation) and are referenced by ``output_views``.

    cumulative: CumulativeOutput = pydantic.Field(
        title='Image',
        description='Detector image accumulated since the start of the run.',
        default_factory=_make_2d_template,
    )
    current: WindowOutput = pydantic.Field(
        title='Image update',
        description=(
            'Detector image for the latest update interval only. '
            'Resets each update interval.'
        ),
        default_factory=_make_2d_template,
    )
    counts_total_cumulative: CumulativeOutput = pydantic.Field(
        title='Total',
        description=(
            'Total number of detector events accumulated since the start of the run.'
        ),
        default_factory=_make_0d_template,
    )
    counts_total: WindowOutput = pydantic.Field(
        title='Total (update)',
        description=(
            'Total number of detector events for the latest update interval only. '
            'Resets each update interval.'
        ),
        default_factory=_make_0d_template,
    )
    counts_in_toa_range_cumulative: CumulativeOutput = pydantic.Field(
        title='Total in range',
        description=(
            'Number of detector events within the configured range filter '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_0d_template,
    )
    counts_in_toa_range: WindowOutput = pydantic.Field(
        title='Total in range (update)',
        description=(
            'Number of detector events within the configured range filter '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=_make_0d_template,
    )


def _make_area_image_template() -> sc.DataArray:
    """Create an empty template for an area-detector image."""
    return sc.DataArray(
        sc.zeros(dims=['y', 'x'], shape=[0, 0], unit='counts', dtype='float32')
    )


class AreaDetectorViewOutputs(WorkflowOutputsBase):
    """Outputs for area-detector (camera) views.

    Camera images have no spectral axis, so unlike the images of other detector
    views they carry no spectral range coords. Pixel values are intensities rather
    than neutron events, so there are no total counts either.
    """

    output_views: ClassVar[tuple[OutputView, ...]] = (
        OutputView(
            name='image',
            title='Image',
            fields=('cumulative', 'current'),
            description=(
                'Camera image. With "since run start" shows the accumulated image; '
                'with "latest update" or a window, shows recent frames.'
            ),
        ),
    )

    cumulative: CumulativeOutput = pydantic.Field(
        title='Image',
        description='Detector image accumulated since the start of the run.',
        default_factory=_make_area_image_template,
    )
    current: WindowOutput = pydantic.Field(
        title='Image update',
        description=(
            'Detector image for the latest update interval only. '
            'Resets each update interval.'
        ),
        default_factory=_make_area_image_template,
    )


class DetectorViewOutputs(DetectorViewOutputsBase):
    """Outputs for detector view workflows with ROI support."""

    output_views: ClassVar[tuple[OutputView, ...]] = (
        *_BASE_DETECTOR_VIEWS,
        OutputView(
            name='roi_spectra',
            title='ROI spectra',
            fields=('roi_spectra_cumulative', 'roi_spectra_current'),
            description='Histogram for each active ROI region.' + _ROI_SIZE_NOTE,
            params=('coordinate_mode', 'toa_edges', 'wavelength_edges'),
        ),
        OutputView(
            name='roi_total_in_range',
            title='Σ ROI',
            fields=('roi_counts_in_range_cumulative', 'roi_counts_in_range_current'),
            description=(
                'Counts summed over each ROI and over the range filter, one value '
                'per ROI. Unlike the ROI spectra, this respects the range filter.'
                + _ROI_SIZE_NOTE
            ),
            params=('coordinate_mode', 'toa_range', 'wavelength_range'),
        ),
        OutputView(
            name='roi_rectangle',
            title='ROI Rectangles (readback)',
            fields=('roi_rectangle',),
            description='Current rectangle ROI geometries confirmed by backend.',
        ),
        OutputView(
            name='roi_polygon',
            title='ROI Polygons (readback)',
            fields=('roi_polygon',),
            description='Current polygon ROI geometries confirmed by backend.',
        ),
    )

    # Stacked ROI spectra outputs (2D: roi x time_of_arrival)
    roi_spectra_cumulative: CumulativeOutput = pydantic.Field(
        title='ROI spectra',
        description=(
            'Histogram for each active ROI region '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_roi_spectra_template,
    )
    roi_spectra_current: WindowOutput = pydantic.Field(
        title='ROI spectra update',
        description=(
            'Histogram for each active ROI region '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=_make_roi_spectra_template,
    )

    # One scalar per ROI (1D: roi)
    roi_counts_in_range_cumulative: CumulativeOutput = pydantic.Field(
        title='Σ ROI',
        description=(
            'Counts summed over each ROI and over the range filter, '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_roi_scalars_template,
    )
    roi_counts_in_range_current: WindowOutput = pydantic.Field(
        title='Σ ROI (update)',
        description=(
            'Counts summed over each ROI and over the range filter '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=_make_roi_scalars_template,
    )

    # ROI geometry readbacks
    roi_rectangle: sc.DataArray = pydantic.Field(
        title='ROI Rectangles (readback)',
        description='Current rectangle ROI geometries confirmed by backend.',
        default_factory=lambda: models.RectangleROI.to_concatenated_data_array({}),
    )
    roi_polygon: sc.DataArray = pydantic.Field(
        title='ROI Polygons (readback)',
        description='Current polygon ROI geometries confirmed by backend.',
        default_factory=lambda: models.PolygonROI.to_concatenated_data_array({}),
    )


class AreaWeightedDetectorViewOutputs(DetectorViewOutputs):
    """Outputs for logical views weighting by detector area, with ROI support.

    The per-ROI outputs carry the ``detector_area`` coord in place of
    ``detector_pixels``. The dashboard offers its per-ROI normalization by which
    of the two the templates declare.
    """

    roi_spectra_cumulative: CumulativeOutput = pydantic.Field(
        title='ROI spectra',
        description=(
            'Histogram for each active ROI region '
            'accumulated since the start of the run.'
        ),
        default_factory=functools.partial(_make_roi_spectra_template, per_area=True),
    )
    roi_spectra_current: WindowOutput = pydantic.Field(
        title='ROI spectra update',
        description=(
            'Histogram for each active ROI region '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=functools.partial(_make_roi_spectra_template, per_area=True),
    )
    roi_counts_in_range_cumulative: CumulativeOutput = pydantic.Field(
        title='Σ ROI',
        description=(
            'Counts summed over each ROI and over the range filter, '
            'accumulated since the start of the run.'
        ),
        default_factory=functools.partial(_make_roi_scalars_template, per_area=True),
    )
    roi_counts_in_range_current: WindowOutput = pydantic.Field(
        title='Σ ROI (update)',
        description=(
            'Counts summed over each ROI and over the range filter '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=functools.partial(_make_roi_scalars_template, per_area=True),
    )


def _make_spectrum_template(output_dims: list[str]) -> sc.DataArray:
    # Append a placeholder spectral dim so the template has the right ndim for
    # plotter selection. The actual dim name is determined at runtime by the transform.
    dims = [*output_dims, '<spectral_coord>']
    return sc.DataArray(sc.zeros(dims=dims, shape=[0] * len(dims), unit='counts'))


def make_detector_view_outputs(
    output_ndim: int | None = None,
    *,
    output_template: sc.DataArray | None = None,
    roi_support: bool = True,
    per_area: bool = False,
    spectrum_view: SpectrumViewSpec | None = None,
) -> type[DetectorViewOutputsBase]:
    """
    Create a DetectorViewOutputs subclass with the appropriate configuration.

    Parameters
    ----------
    output_ndim:
        Number of dimensions for spatial outputs (cumulative, current).
        The counts outputs remain 0D scalars. If None, uses 2D default.
    output_template:
        Template for the spatial outputs, in place of the generic one of
        ``output_ndim`` dims. For outputs whose dims and coords are known when
        the spec is registered; the dashboard selects plotters by them.
    roi_support:
        Whether to include the ROI outputs.
    per_area:
        Whether the view weights by detector area, so that its ROI outputs carry
        the ``detector_area`` coord in place of ``detector_pixels``.
    spectrum_view:
        Optional spectrum view configuration. When provided, the returned
        class includes an additional ``spectrum_view`` field with a template
        matching ``spectrum_view.output_dims``.

    Returns
    -------
    :
        A subclass of DetectorViewOutputsBase with appropriate configuration.
    """
    base_class: type[DetectorViewOutputsBase]
    if not roi_support:
        base_class = DetectorViewOutputsBase
    elif per_area:
        base_class = AreaWeightedDetectorViewOutputs
    else:
        base_class = DetectorViewOutputs

    if output_ndim is not None and output_template is not None:
        raise ValueError("Pass either output_ndim or output_template, not both.")
    if output_ndim is None and output_template is None and spectrum_view is None:
        return base_class

    if output_ndim is not None or output_template is not None:

        def make_template() -> sc.DataArray:
            if output_template is not None:
                return output_template.copy().assign_coords(
                    spectral_range_template_coords()
                )
            return _make_nd_template(output_ndim)

        class _WithNdim(base_class):  # type: ignore[valid-type,misc]
            cumulative: CumulativeOutput = pydantic.Field(
                title='Image (cumulative)',
                description=('Detector image accumulated since the start of the run.'),
                default_factory=make_template,
            )
            current: WindowOutput = pydantic.Field(
                title='Image (current)',
                description=(
                    'Detector image for the latest update interval only. '
                    'Resets each update interval.'
                ),
                default_factory=make_template,
            )

        base_class = _WithNdim

    if spectrum_view is not None:
        output_dims = list(spectrum_view.output_dims)

        def make_spectrum_template() -> sc.DataArray:
            return _make_spectrum_template(output_dims)

        title = spectrum_view.output_title
        description = spectrum_view.output_description
        base_views = tuple(base_class.output_views)

        class _WithSpectrum(base_class):  # type: ignore[valid-type,misc]
            output_views: ClassVar[tuple[OutputView, ...]] = (
                *base_views,
                OutputView(
                    name='spectrum_view',
                    title=title,
                    fields=('spectrum_view',),
                    description=description,
                    params=(
                        'coordinate_mode',
                        'spectrum_params',
                        'toa_edges',
                        'wavelength_edges',
                    ),
                ),
            )

            spectrum_view: sc.DataArray = pydantic.Field(
                title=title,
                description=description,
                default_factory=make_spectrum_template,
            )

        base_class = _WithSpectrum

    return base_class


def make_detector_view_params(
    spectrum_view: SpectrumViewSpec | None = None,
    *,
    base: type[DetectorViewParamsBase] = DetectorViewParams,
    pixel_weighting: bool = True,
) -> type[DetectorViewParamsBase]:
    """Return a detector-view params model, adding view-specific fields.

    With ``pixel_weighting`` the returned model adds the fields of
    :class:`PixelWeightingFields`. When ``spectrum_view.params_model`` is set, it
    adds a ``spectrum_params`` field of that model type so the runtime parameters
    can be exposed in the UI.

    Parameters
    ----------
    spectrum_view:
        Optional spectrum-view configuration contributing a params field.
    base:
        Params model to extend, selecting which coordinate modes the spec
        offers. Defaults to the both-modes :class:`DetectorViewParams`.
    pixel_weighting:
        Whether the view offers pixel weighting of its image: geometric
        projections and logical views weighting by area do, other logical views
        do not.
    """
    model = base
    if pixel_weighting:

        class DetectorViewWithPixelWeighting(PixelWeightingFields, model):  # type: ignore[valid-type,misc]
            pass

        model = DetectorViewWithPixelWeighting

    if spectrum_view is None or spectrum_view.params_model is None:
        return model

    params_model = spectrum_view.params_model
    title = spectrum_view.output_title
    description = spectrum_view.params_description

    class DetectorViewWithSpectrumParams(model):  # type: ignore[valid-type,misc]
        spectrum_params: params_model = pydantic.Field(  # type: ignore[valid-type]
            title=title,
            description=description,
            default_factory=params_model,
        )

    return DetectorViewWithSpectrumParams
