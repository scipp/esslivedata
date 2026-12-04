# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Lightweight monitor workflow spec registration (no heavy dependencies)."""

from __future__ import annotations

import abc
from typing import ClassVar

import pydantic
import scipp as sc

from .. import parameter_models
from ..config.device_contract import MONITOR_DEVICES
from ..config.instrument import Instrument
from ..config.spectral_coords import (
    SpectralAxis,
    spectral_edges_template_coords,
    spectral_range_template_coords,
)
from ..config.workflow_spec import (
    MONITORS,
    AuxSources,
    OutputView,
    WorkflowOutputsBase,
)
from .detector_view_specs import (
    CoordinateModeSettings,
    TOACumulativeOutput,
    TOAOnlyCoordinateModeSettings,
    TOAWindowOutput,
    with_wavelength_twins,
)
from .workflow_factory import SpecHandle, SplitWorkflow, Workflow, WorkflowFactoryFn

_TOA_EDGES_DESCRIPTION = (
    "Time of arrival (TOA) is the time elapsed since the most recent source "
    "pulse. These edges define the TOA histogram bins. The default "
    f"range spans one pulse period of the 14 Hz ESS source "
    f"(0 to {parameter_models.ESS_PULSE_PERIOD_MS} ms); events outside the "
    "range are excluded from the histogram."
)


class MonitorDataParamsBase(pydantic.BaseModel, abc.ABC):
    """Common interface for monitor histogram parameter models.

    Subclasses expose the edges and range filter along each spectral axis they
    offer, narrowing :attr:`coordinate_mode` to the modes they support. This
    lets a single workflow factory (:func:`make_monitor_workflow_factory`)
    serve every monitor spec regardless of which coordinate modes it offers.
    """

    offers_wavelength: ClassVar[bool]
    """Whether a coordinate mode with a wavelength axis can be selected. The spec's
    outputs then include the wavelength fields."""

    coordinate_mode: CoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for monitor data.",
        default_factory=CoordinateModeSettings,
    )

    @abc.abstractmethod
    def edges(self, axis: SpectralAxis) -> sc.Variable:
        """Return the histogram edges along ``axis``."""

    @abc.abstractmethod
    def range_filter(
        self, axis: SpectralAxis
    ) -> tuple[sc.Variable, sc.Variable] | None:
        """Return the range filter along ``axis``, if enabled."""


class _MonitorTOAFields(pydantic.BaseModel):
    """TOA histogram edges and range filter, shared by both monitor models.

    Fields only — which axes a model offers stays with the concrete params
    model, so a model offering wavelength cannot silently inherit TOA-only
    accessors.
    """

    toa_edges: parameter_models.TOAEdges = pydantic.Field(
        title="Time of Arrival Edges",
        description=_TOA_EDGES_DESCRIPTION,
        default=parameter_models.TOAEdges(
            start=0.0,
            stop=parameter_models.ESS_PULSE_PERIOD_MS,
            num_bins=100,
            unit=parameter_models.TimeUnit.MS,
        ),
    )
    toa_range: parameter_models.TOARange = pydantic.Field(
        title="Time of Arrival Range",
        description="Time of arrival range filter.",
        default=parameter_models.TOARange(),
    )


class TOAOnlyMonitorDataParams(_MonitorTOAFields, MonitorDataParamsBase):
    """
    Monitor data parameters restricted to TOA mode only.

    Use this where wavelength mode cannot work: it needs each monitor's flight
    path, taken from the instrument's geometry file.
    """

    offers_wavelength: ClassVar[bool] = False

    coordinate_mode: TOAOnlyCoordinateModeSettings = pydantic.Field(
        title="Coordinate Mode",
        description="Select coordinate system for monitor data. "
        "Only TOA mode is available for this instrument.",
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


class MonitorDataParams(_MonitorTOAFields, MonitorDataParamsBase):
    """Parameters for monitor histogram workflow offering TOA and wavelength."""

    offers_wavelength: ClassVar[bool] = True

    # Wavelength settings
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
    wavelength_range: parameter_models.WavelengthRangeFilter = pydantic.Field(
        title="Wavelength Range",
        description="Wavelength range filter.",
        default=parameter_models.WavelengthRangeFilter(),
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


def _make_scalar_template() -> sc.DataArray:
    """Create an empty template for a total summed over the spectral axis."""
    return sc.DataArray(
        sc.scalar(0, unit='counts'),
        coords=spectral_range_template_coords(SpectralAxis.toa),
    )


class MonitorHistogramOutputs(WorkflowOutputsBase):
    """Outputs for the monitor histogram workflow, along time of arrival.

    A spec whose params offer wavelength publishes the outputs of
    :data:`MonitorHistogramWavelengthOutputs` instead.
    """

    output_views: ClassVar[tuple[OutputView, ...]] = (
        OutputView(
            name='histogram',
            title='Histogram',
            fields=('cumulative', 'current'),
            description=(
                'Monitor histogram. With "since run start" shows accumulated '
                'counts; with "latest update" or a window, shows recent counts.'
            ),
            params=('coordinate_mode', 'toa_edges', 'wavelength_edges'),
        ),
        OutputView(
            name='total_counts',
            title='Total',
            fields=('counts_total_cumulative', 'counts_total'),
            description=(
                'Total number of monitor events. With "since run start" shows '
                'the accumulated total; with "latest update" or a window, shows '
                'recent counts.'
            ),
        ),
        OutputView(
            name='total_in_range',
            title='Total in range',
            fields=('counts_in_toa_range_cumulative', 'counts_in_toa_range'),
            description=(
                'Number of monitor events within the configured range filter. '
                'With "since run start" shows the accumulated total; with '
                '"latest update" or a window, shows recent counts.'
            ),
            params=('coordinate_mode', 'toa_range', 'wavelength_range'),
        ),
    )

    # Field names are kept stable as wire-format identifiers (ResultKey,
    # da00 serialisation) and are referenced by ``output_views`` above.

    cumulative: TOACumulativeOutput = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['time_of_arrival'], shape=[0], unit='counts'),
            coords=spectral_edges_template_coords(SpectralAxis.toa),
        ),
        title='Histogram',
        description=(
            'Monitor histogram accumulated since the start of the run. Along '
            'wavelength, accumulation restarts if the monitor moves; along time '
            'of arrival, a move is not detected and counts accumulate across it.'
        ),
    )
    current: TOAWindowOutput = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['time_of_arrival'], shape=[0], unit='counts'),
            coords=spectral_edges_template_coords(SpectralAxis.toa),
        ),
        title='Histogram update',
        description=(
            'Monitor histogram for the latest update interval only. '
            'Resets each update interval.'
        ),
    )
    counts_total: TOAWindowOutput = pydantic.Field(
        default_factory=_make_scalar_template,
        title='Total',
        description=(
            'Total number of monitor events for the latest update interval only. '
            'Resets each update interval.'
        ),
    )
    counts_in_toa_range: TOAWindowOutput = pydantic.Field(
        default_factory=_make_scalar_template,
        title='Total in range',
        description=(
            'Number of monitor events within the configured range filter '
            'for the latest update interval only. Resets each update interval.'
        ),
    )
    counts_total_cumulative: TOACumulativeOutput = pydantic.Field(
        default_factory=_make_scalar_template,
        title='Total',
        description='Total number of monitor events accumulated since the start '
        'of the run.',
    )
    counts_in_toa_range_cumulative: TOACumulativeOutput = pydantic.Field(
        default_factory=_make_scalar_template,
        title='Total in range',
        description='Number of monitor events within the configured range filter '
        'accumulated since the start of the run.',
    )


MonitorHistogramWavelengthOutputs = with_wavelength_twins(MonitorHistogramOutputs)
"""Outputs for the monitor histogram workflow, along both spectral axes."""


def register_monitor_workflow_specs(
    instrument: Instrument,
    source_names: list[str],
    params: type[MonitorDataParamsBase] = MonitorDataParams,
    aux_sources: AuxSources | None = None,
    extra_description: str | None = None,
) -> SpecHandle | None:
    """
    Register monitor workflow specs (lightweight, no heavy dependencies).

    Parameters
    ----------
    instrument
        The instrument to register the workflow specs for.
    source_names
        List of monitor names (source names) for which to register the workflow.
        If empty, returns None without registering.
    params
        Parameter model class for the workflow, a MonitorDataParamsBase
        subclass. Defaults to MonitorDataParams. Instruments whose monitors
        cannot offer wavelength mode provide TOAOnlyMonitorDataParams. The
        outputs include the wavelength fields if the params offer wavelength.
    aux_sources
        Optional auxiliary source specification for position or other dynamic data
        streams. Instruments with movable monitors can provide an AuxSources spec
        that maps logical names to f144 position streams.
    extra_description
        Optional text appended to the standard workflow description. Use this to
        document instrument-specific caveats (e.g. that a generic placeholder is
        in use until the real monitor configuration is known).

    Returns
    -------
    SpecHandle for later factory attachment, or None if no monitors.
    """
    if not source_names:
        return None

    description = (
        "Histogrammed and time-integrated beam monitor. The monitor "
        "is histogrammed or rebinned into specified time-of-arrival (TOA) bins"
    )
    if params.offers_wavelength:
        description += (
            ", into wavelength bins, or both. Wavelength needs the wavelength "
            "lookup table; with both, the TOA outputs do not wait for it."
        )
    else:
        description += "."
    if extra_description:
        description = f"{description}<br><br>{extra_description}"

    return instrument.register_spec(
        group=MONITORS,
        name='monitor_histogram',
        version=1,
        title="Beam monitor",
        description=description,
        source_names=source_names,
        aux_sources=aux_sources,
        params=params,
        outputs=(
            MonitorHistogramWavelengthOutputs
            if params.offers_wavelength
            else MonitorHistogramOutputs
        ),
        # Every instrument's cumulative monitor total and histogram are NICOS
        # derived devices.
        device_outputs=MONITOR_DEVICES,
    )


def make_monitor_workflow_factory(instrument: Instrument) -> WorkflowFactoryFn:
    """
    Return the shared monitor workflow factory for ``instrument``.

    The factory wraps :func:`create_monitor_workflow`, unpacking the params. It
    serves any spec whose params subclass :class:`MonitorDataParamsBase`,
    including the TOA-only restricted variant. It creates one workflow per
    spectral axis of the coordinate mode, and in ``'both'`` mode returns them as a
    :class:`SplitWorkflow` whose wavelength part waits for the lookup table. The
    wavelength workflow gets the instrument's geometry file, which the monitor
    needs for ``Ltotal``; the TOA workflow loads no file. Wavelength is refused
    for a monitor the lookup table does not cover.

    The returned function is defined here so its params type hint can be
    resolved by the workflow factory registration system.
    """

    def factory(
        source_name: str, params: MonitorDataParamsBase
    ) -> Workflow | SplitWorkflow:
        from .monitor_workflow import create_monitor_workflow

        axes = params.coordinate_mode.spectral_axes
        if (
            SpectralAxis.wavelength in axes
            and source_name not in instrument.lut_components
        ):
            # The monitor table has no block for it, so the job would open its gate
            # and then fail at every recompute; fail here instead.
            raise ValueError(
                f"Monitor {source_name!r} has no streamed lookup table, so it cannot "
                "be used in wavelength mode. Either the instrument publishes no "
                "table, or the monitor's flight-path range cannot be derived from "
                "the geometry artifact (undeclared motion axis)."
            )
        primary, *deferred = (
            create_monitor_workflow(
                source_name=source_name,
                edges=params.edges(axis),
                range_filter=params.range_filter(axis),
                spectral_axis=axis,
                geometry_filename=(
                    instrument.nexus_file if axis == SpectralAxis.wavelength else None
                ),
            )
            for axis in axes
        )
        return SplitWorkflow(primary, *deferred) if deferred else primary

    return factory
