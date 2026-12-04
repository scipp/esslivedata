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
import dataclasses
import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import pydantic
import scipp as sc

from .. import parameter_models
from ..config import models
from ..config.roi_names import DETECTOR_PIXELS_COORD
from ..config.spectral_coords import (
    SpectralAxis,
    spectral_edges_template_coords,
    spectral_field_name,
    spectral_range_template_coords,
    wavelength_template,
)
from ..config.workflow_spec import (
    CumulativeOutput,
    OutputView,
    WindowOutput,
    WorkflowOutputsBase,
)

TOACumulativeOutput = Annotated[CumulativeOutput, SpectralAxis.toa]
"""A cumulative output along the time-of-arrival axis."""

TOAWindowOutput = Annotated[WindowOutput, SpectralAxis.toa]
"""A window output along the time-of-arrival axis."""

CoordinateMode = Literal['toa', 'wavelength', 'both']

_MODE_AXES: dict[CoordinateMode, tuple[SpectralAxis, ...]] = {
    'toa': (SpectralAxis.toa,),
    'wavelength': (SpectralAxis.wavelength,),
    'both': (SpectralAxis.toa, SpectralAxis.wavelength),
}


class CoordinateModeSettings(pydantic.BaseModel):
    """Settings for coordinate mode selection."""

    mode: CoordinateMode = pydantic.Field(
        default='toa',
        description="Coordinate system for event data: 'toa' (time-of-arrival), "
        "'wavelength', or 'both'. With 'both', the time-of-arrival outputs are "
        "published right away and the wavelength outputs once the wavelength "
        "lookup table has arrived.",
        json_schema_extra={
            'labels': {
                'toa': 'Time of arrival (TOA)',
                'wavelength': 'Wavelength',
                'both': 'TOA and wavelength',
            }
        },
    )

    @property
    def spectral_axes(self) -> tuple[SpectralAxis, ...]:
        """The spectral axes of the selected mode.

        The job histograms along each of them independently. The first axis gates
        the job; in ``'both'`` mode the wavelength axis waits for its lookup table
        without holding back the time-of-arrival outputs.
        """
        return _MODE_AXES[self.mode]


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
                "Wavelength needs a lookup table and detector geometry, "
                "which this workflow has no way to obtain."
            )
        return v


class DetectorViewParamsBase(pydantic.BaseModel, abc.ABC):
    """Common interface for detector-view parameter models.

    Subclasses expose the coordinate mode together with the edges and range
    filter along each spectral axis they offer, so a single factory
    (:meth:`DetectorViewFactory.make_workflow`) serves every detector-view
    spec regardless of which coordinate modes it offers.
    """

    offers_wavelength: ClassVar[bool]
    """Whether a coordinate mode with a wavelength axis can be selected. The spec's
    outputs then include the wavelength fields (see
    :func:`make_detector_view_outputs`)."""

    coordinate_mode: CoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for detector view.",
        default_factory=CoordinateModeSettings,
    )
    pixel_weighting: models.PixelWeighting = pydantic.Field(
        title="Pixel Weighting",
        description=(
            "Divide each image pixel by the number of detector pixels that map to "
            "it, so that the image shows counts per detector pixel. In geometric "
            "projections (xy-plane, cylinder) this number varies across the image "
            "and is averaged over the position noise, so it can be fractional at "
            "module edges. Without weighting, the image shows pixel density as "
            "well as count rate. Image pixels that no detector pixel maps to, such "
            "as gaps between detector modules, have no value (NaN). In logical "
            "views every image pixel has the same number of detector pixels, so "
            "weighting has no effect or divides the whole image by a constant. ROI "
            "outputs stay summed counts. To show them per detector pixel, use "
            "'Per Detector Pixel' in the plot settings."
        ),
        default_factory=models.PixelWeighting,
    )

    @abc.abstractmethod
    def edges(self, axis: SpectralAxis) -> sc.Variable:
        """Return the histogram edges along ``axis``."""

    @abc.abstractmethod
    def range_filter(
        self, axis: SpectralAxis
    ) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range filter along ``axis``, if enabled."""


class TOAHistogramFields(pydantic.BaseModel):
    """TOA range filter and histogram edges, shared by every detector-view model.

    Fields only — which axes a model offers stays with the concrete params
    model, so a model offering wavelength cannot silently inherit TOA-only
    accessors.
    """

    toa_range: parameter_models.TOARange = pydantic.Field(
        title="Time of Arrival Range",
        description="Time of arrival range filter.",
        default=parameter_models.TOARange(),
    )
    toa_edges: parameter_models.TOAEdges = pydantic.Field(
        title="Time of Arrival Edges",
        description=(
            "Time of arrival (TOA) is the time elapsed since the most recent "
            "source pulse. These edges define the histogram bins. "
            "The default range spans one pulse period of the 14 Hz ESS source "
            f"(0 to {parameter_models.ESS_PULSE_PERIOD_MS} ms); events outside "
            "the range are excluded from the histogram."
        ),
        default=parameter_models.TOAEdges(
            start=0.0,
            stop=parameter_models.ESS_PULSE_PERIOD_MS,
            num_bins=100,
            unit=parameter_models.TimeUnit.MS,
        ),
    )


class DetectorViewParams(TOAHistogramFields, DetectorViewParamsBase):
    """Detector-view parameters offering time of arrival and wavelength."""

    offers_wavelength: ClassVar[bool] = True

    # Wavelength settings
    wavelength_range: parameter_models.WavelengthRangeFilter = pydantic.Field(
        title="Wavelength Range",
        description="Wavelength range filter.",
        default=parameter_models.WavelengthRangeFilter(),
    )
    wavelength_edges: parameter_models.WavelengthEdges = pydantic.Field(
        title="Wavelength Edges",
        description="Wavelength edges for histogramming along wavelength.",
        default=parameter_models.WavelengthEdges(
            start=1.0,
            stop=10.0,
            num_bins=100,
            unit=parameter_models.WavelengthUnit.ANGSTROM,
        ),
    )

    def edges(self, axis: SpectralAxis) -> sc.Variable:
        """Return the histogram edges along ``axis``."""
        return {
            SpectralAxis.toa: self.toa_edges,
            SpectralAxis.wavelength: self.wavelength_edges,
        }[axis].get_edges()

    def range_filter(
        self, axis: SpectralAxis
    ) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range filter along ``axis``, if enabled."""
        selected = {
            SpectralAxis.toa: self.toa_range,
            SpectralAxis.wavelength: self.wavelength_range,
        }[axis]
        return selected.range if selected.enabled else None


class TOAOnlyDetectorViewParams(TOAHistogramFields, DetectorViewParamsBase):
    """Detector-view parameters restricted to time-of-arrival."""

    offers_wavelength: ClassVar[bool] = False

    coordinate_mode: TOAOnlyCoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for detector view. Only TOA mode "
        "is available for this workflow.",
        default_factory=TOAOnlyCoordinateModeSettings,
    )

    def edges(self, axis: SpectralAxis) -> sc.Variable:
        """Return the histogram edges along ``axis``, which can only be TOA."""
        return {SpectralAxis.toa: self.toa_edges}[axis].get_edges()

    def range_filter(
        self, axis: SpectralAxis
    ) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range filter along ``axis``, which can only be TOA."""
        selected = {SpectralAxis.toa: self.toa_range}[axis]
        return selected.range if selected.enabled else None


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
        of the input histogram (time-of-arrival, or wavelength for
        ``spectrum_view_wavelength``), so it is not listed here.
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
            'The last axis is the spectral coordinate of the input histogram, '
            'time-of-arrival or wavelength.'
        )
        if self.extra_description:
            return f'{base}\n\n{self.extra_description}'
        return base


def _make_nd_template(ndim: int) -> sc.DataArray:
    """Create an empty template for an output summed over the spectral axis."""
    coords = spectral_range_template_coords(SpectralAxis.toa)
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


def _make_roi_coords() -> dict[str, sc.Variable]:
    """Create the empty coords shared by all per-ROI outputs."""
    return {
        'roi': sc.array(dims=['roi'], values=[], unit=None, dtype='int32'),
        DETECTOR_PIXELS_COORD: sc.array(dims=['roi'], values=[], dtype='float64'),
    }


def _make_roi_scalars_template() -> sc.DataArray:
    """Create an empty template for one scalar per ROI."""
    return sc.DataArray(
        sc.zeros(dims=['roi'], shape=[0], unit='counts'),
        coords={
            **_make_roi_coords(),
            **spectral_range_template_coords(SpectralAxis.toa),
        },
    )


def _make_roi_spectra_template() -> sc.DataArray:
    """Create an empty template for stacked per-ROI spectra."""
    return sc.DataArray(
        sc.zeros(dims=['roi', 'time_of_arrival'], shape=[0, 0], unit='counts'),
        coords={
            **_make_roi_coords(),
            **spectral_edges_template_coords(SpectralAxis.toa),
        },
    )


_DETECTOR_PIXELS_NOTE = (
    ' Each ROI carries its number of detector pixels, so plots can show counts '
    'per detector pixel. Image pixels without a detector pixel behind them do not '
    'count. For detectors downsampled at ingest, a detector pixel is a pixel of the '
    'downsampled image.'
)


_BASE_DETECTOR_VIEWS: tuple[OutputView, ...] = (
    OutputView(
        name='image',
        title='Image',
        fields=('cumulative', 'current'),
        description=(
            'Detector image. With "since run start" shows accumulated counts; '
            'with "latest update" or a window, shows recent counts. With pixel '
            'weighting, counts are per detector pixel.'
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
    """Base outputs for detector view workflows (without ROI support).

    The spectral fields are along time of arrival. :func:`make_detector_view_outputs`
    adds their wavelength twins for a spec offering wavelength.
    """

    output_views: ClassVar[tuple[OutputView, ...]] = _BASE_DETECTOR_VIEWS

    # Field names are kept stable as wire-format identifiers (ResultKey, da00
    # serialisation) and are referenced by ``output_views``.

    cumulative: TOACumulativeOutput = pydantic.Field(
        title='Image',
        description='Detector image accumulated since the start of the run.',
        default_factory=_make_2d_template,
    )
    current: TOAWindowOutput = pydantic.Field(
        title='Image update',
        description=(
            'Detector image for the latest update interval only. '
            'Resets each update interval.'
        ),
        default_factory=_make_2d_template,
    )
    counts_total_cumulative: TOACumulativeOutput = pydantic.Field(
        title='Total',
        description=(
            'Total number of detector events accumulated since the start of the run.'
        ),
        default_factory=_make_0d_template,
    )
    counts_total: TOAWindowOutput = pydantic.Field(
        title='Total (update)',
        description=(
            'Total number of detector events for the latest update interval only. '
            'Resets each update interval.'
        ),
        default_factory=_make_0d_template,
    )
    counts_in_toa_range_cumulative: TOACumulativeOutput = pydantic.Field(
        title='Total in range',
        description=(
            'Number of detector events within the configured range filter '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_0d_template,
    )
    counts_in_toa_range: TOAWindowOutput = pydantic.Field(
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
            description='Histogram for each active ROI region.' + _DETECTOR_PIXELS_NOTE,
            params=('coordinate_mode', 'toa_edges', 'wavelength_edges'),
        ),
        OutputView(
            name='roi_total_in_range',
            title='Σ ROI',
            fields=('roi_counts_in_range_cumulative', 'roi_counts_in_range_current'),
            description=(
                'Counts summed over each ROI and over the range filter, one value '
                'per ROI. Unlike the ROI spectra, this respects the range filter.'
                + _DETECTOR_PIXELS_NOTE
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
    roi_spectra_cumulative: TOACumulativeOutput = pydantic.Field(
        title='ROI spectra',
        description=(
            'Histogram for each active ROI region '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_roi_spectra_template,
    )
    roi_spectra_current: TOAWindowOutput = pydantic.Field(
        title='ROI spectra update',
        description=(
            'Histogram for each active ROI region '
            'for the latest update interval only. Resets each update interval.'
        ),
        default_factory=_make_roi_spectra_template,
    )

    # One scalar per ROI (1D: roi)
    roi_counts_in_range_cumulative: TOACumulativeOutput = pydantic.Field(
        title='Σ ROI',
        description=(
            'Counts summed over each ROI and over the range filter, '
            'accumulated since the start of the run.'
        ),
        default_factory=_make_roi_scalars_template,
    )
    roi_counts_in_range_current: TOAWindowOutput = pydantic.Field(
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


def with_wavelength_twins[T: WorkflowOutputsBase](outputs: type[T]) -> type[T]:
    """Return a subclass of ``outputs`` with a wavelength twin of each TOA field.

    The twin of a field annotated :attr:`SpectralAxis.toa` is named by
    :func:`~ess.livedata.config.spectral_coords.spectral_field_name`. It has the
    field's temporality, title and description, and the field's template moved to
    the wavelength axis. Each view lists the twins of its fields after them, so a
    plot can switch between the axes.

    Parameters
    ----------
    outputs:
        Outputs model whose spectral fields are along time of arrival.
    """
    twins = {
        name: spectral_field_name(name, SpectralAxis.wavelength)
        for name in outputs.model_fields
        if outputs.spectral_axis(name) == SpectralAxis.toa
    }
    fields = {}
    for name, twin in twins.items():
        info = outputs.model_fields[name]
        fields[twin] = (
            Annotated[sc.DataArray, outputs.temporality(name), SpectralAxis.wavelength],
            pydantic.Field(
                title=f'{info.title} (wavelength)',
                description=info.description,
                default_factory=functools.partial(_twin_template, info.default_factory),
            ),
        )
    model = pydantic.create_model(outputs.__name__, __base__=outputs, **fields)
    model.output_views = tuple(
        dataclasses.replace(
            view,
            fields=(*view.fields, *(twins[f] for f in view.fields if f in twins)),
        )
        for view in outputs.output_views
    )
    return model


def _twin_template(toa_factory: Callable[[], sc.DataArray]) -> sc.DataArray:
    return wavelength_template(toa_factory())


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
    spectrum_view: SpectrumViewSpec | None = None,
    wavelength: bool = False,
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
    spectrum_view:
        Optional spectrum view configuration. When provided, the returned
        class includes an additional ``spectrum_view`` field with a template
        matching ``spectrum_view.output_dims``.
    wavelength:
        Whether to include the wavelength twin of each time-of-arrival output
        (see :func:`with_wavelength_twins`). Pass
        :attr:`DetectorViewParamsBase.offers_wavelength` of the spec's params.

    Returns
    -------
    :
        A subclass of DetectorViewOutputsBase with appropriate configuration.
    """
    base_class: type[DetectorViewOutputsBase] = (
        DetectorViewOutputs if roi_support else DetectorViewOutputsBase
    )

    if output_ndim is not None and output_template is not None:
        raise ValueError("Pass either output_ndim or output_template, not both.")

    if output_ndim is not None or output_template is not None:

        def make_template() -> sc.DataArray:
            if output_template is not None:
                return output_template.copy().assign_coords(
                    spectral_range_template_coords(SpectralAxis.toa)
                )
            return _make_nd_template(output_ndim)

        class _WithNdim(base_class):  # type: ignore[valid-type,misc]
            cumulative: TOACumulativeOutput = pydantic.Field(
                title='Image (cumulative)',
                description=('Detector image accumulated since the start of the run.'),
                default_factory=make_template,
            )
            current: TOAWindowOutput = pydantic.Field(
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

            spectrum_view: TOACumulativeOutput = pydantic.Field(
                title=title,
                description=description,
                default_factory=make_spectrum_template,
            )

        base_class = _WithSpectrum

    return with_wavelength_twins(base_class) if wavelength else base_class


def make_detector_view_params(
    spectrum_view: SpectrumViewSpec | None = None,
    *,
    base: type[DetectorViewParamsBase] = DetectorViewParams,
) -> type[DetectorViewParamsBase]:
    """Return a detector-view params model, adding spectrum-specific fields.

    When ``spectrum_view.params_model`` is set, the returned model adds a
    ``spectrum_params`` field of that model type so the runtime parameters can
    be exposed in the UI. Workflows without spectrum-view (or whose spectrum
    transform needs no runtime parameters) get ``base`` unchanged.

    Parameters
    ----------
    spectrum_view:
        Optional spectrum-view configuration contributing a params field.
    base:
        Params model to extend, selecting which coordinate modes the spec
        offers. Defaults to the both-modes :class:`DetectorViewParams`.
    """
    if spectrum_view is None or spectrum_view.params_model is None:
        return base

    params_model = spectrum_view.params_model
    title = spectrum_view.output_title
    description = spectrum_view.params_description

    class DetectorViewWithSpectrumParams(base):  # type: ignore[valid-type,misc]
        spectrum_params: params_model = pydantic.Field(  # type: ignore[valid-type]
            title=title,
            description=description,
            default_factory=params_model,
        )

    return DetectorViewWithSpectrumParams
