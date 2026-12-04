# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Param models for configuring plotters via widgets."""

from __future__ import annotations

import abc
import enum
from enum import StrEnum
from typing import Literal

import pydantic
import scipp as sc

from ..config.roi_names import DETECTOR_PIXELS_COORD
from ..config.spectral_coords import (
    SPECTRAL_RANGE_LOW_COORD,
    SpectralAxis,
    spectral_edge_dim,
)
from ..config.workflow_spec import Windowing


class TimeWindowMode(enum.StrEnum):
    """Enumeration of extraction modes.

    - ``since_start``: latest cumulative value (subscribes to the
      ``since_start`` stream of the selected output view).
    - ``window``: the most recent per-update value, optionally with prior
      updates aggregated over an additional lookback window.
    """

    since_start = 'since_start'
    window = 'window'


class WindowAggregation(StrEnum):
    """Enumeration of aggregation methods for window mode."""

    auto = 'auto'
    nansum = 'nansum'
    nanmean = 'nanmean'
    sum = 'sum'
    mean = 'mean'


class PlotScale(enum.StrEnum):
    """Enumeration of plot scales."""

    linear = 'linear'
    log = 'log'


class ColorLimits(StrEnum):
    """How the color limits of an image are chosen."""

    data = 'data'
    percentile = 'percentile'
    manual = 'manual'


class Line1dRenderMode(StrEnum):
    """Enumeration of rendering modes for 1D plots."""

    line = 'line'
    points = 'points'
    histogram = 'histogram'


class ErrorDisplay(StrEnum):
    """Enumeration of error display modes for 1D plots."""

    bars = 'bars'
    band = 'band'
    none = 'none'


class Line1dParams(pydantic.BaseModel):
    """Parameters for 1D line rendering."""

    mode: Line1dRenderMode = pydantic.Field(
        default=Line1dRenderMode.line,
        description=(
            "Rendering mode: 'line' for smooth curves, 'points' for discrete "
            "markers, or 'histogram' for step plot."
        ),
        title="Line Mode",
    )
    errors: ErrorDisplay = pydantic.Field(
        default=ErrorDisplay.bars,
        description=(
            "Error display mode: 'bars' for error whiskers, 'band' for filled "
            "band, or 'none' to suppress errors."
        ),
        title="Error Display",
    )


class LegendPosition(enum.StrEnum):
    """Enumeration of legend placements relative to the plot frame.

    Member names are the HoloViews ``legend_position`` values, apart from
    ``hidden``, which drops the legend instead of placing it; the human-readable
    member values are what the config widget offers. Placements outside the frame
    keep the legend clear of the data at the cost of shrinking the frame.
    """

    top_right = 'Inside, top right'
    top_left = 'Inside, top left'
    bottom_right = 'Inside, bottom right'
    bottom_left = 'Inside, bottom left'
    right = 'Beside, right of plot'
    bottom = 'Beside, below plot'
    hidden = 'Hidden'


class LegendParams(pydantic.BaseModel):
    """Parameters for legend placement."""

    position: LegendPosition = pydantic.Field(
        default=LegendPosition.top_right,
        description=(
            "Where to draw the legend of an overlay. Placing it beside the plot "
            "keeps it off the data, at the cost of a smaller plot area; hiding "
            "it frees the space entirely, leaving the curves unlabelled."
        ),
        title="Position",
    )


class CombineMode(enum.StrEnum):
    """Enumeration of combine modes for multiple datasets."""

    overlay = 'overlay'
    layout = 'layout'


class PlotAspectType(enum.StrEnum):
    """Enumeration of aspect types."""

    square = 'Square'
    equal = 'Equal'
    aspect = 'Fixed plot aspect ratio'
    data_aspect = 'Fixed data aspect ratio'
    free = 'Free'


class PlotAspect(pydantic.BaseModel):
    aspect_type: PlotAspectType = pydantic.Field(
        default=PlotAspectType.free,
        description="Aspect type for the plot.",
        title="Aspect Type",
    )
    ratio: float = pydantic.Field(
        default=1.0,
        description="Aspect ratio (width/height) for 'Fixed plot/data aspect ratio'.",
        title="Aspect Ratio",
        ge=0.1,
        le=10.0,
    )


class TickParams(pydantic.BaseModel):
    """Parameters for axis tick configuration."""

    custom_xticks: bool = pydantic.Field(
        default=False,
        description="Enable custom x-axis tick count instead of automatic.",
        title="Custom X Ticks",
    )
    xticks: int = pydantic.Field(
        default=5,
        description="Number of ticks on x-axis (when custom ticks enabled).",
        title="X Ticks",
        ge=2,
        le=20,
    )
    custom_yticks: bool = pydantic.Field(
        default=False,
        description="Enable custom y-axis tick count instead of automatic.",
        title="Custom Y Ticks",
    )
    yticks: int = pydantic.Field(
        default=5,
        description="Number of ticks on y-axis (when custom ticks enabled).",
        title="Y Ticks",
        ge=2,
        le=20,
    )


class PlotScaleParams(pydantic.BaseModel):
    x_scale: PlotScale = pydantic.Field(
        default=PlotScale.linear, description="Scale for x-axis", title="X Axis Scale"
    )
    y_scale: PlotScale = pydantic.Field(
        default=PlotScale.linear, description="Scale for y-axis", title="Y Axis Scale"
    )


class PlotScaleParams2d(PlotScaleParams):
    color_scale: PlotScale = pydantic.Field(
        default=PlotScale.log,
        description="Scale for color axis",
        title="Color Axis Scale",
    )
    color_limits: ColorLimits = pydantic.Field(
        default=ColorLimits.data,
        description=(
            "'data' autoscales the color range to the data minimum and maximum. "
            "'percentile' autoscales the upper limit to the Color Percentile of the "
            "data instead of the maximum, so a few bright pixels do not compress "
            "the color range; brighter pixels take the top color. 'manual' uses "
            "fixed Color Min and Color Max and removes the color autoscale "
            "toolbar button for this plot."
        ),
        title="Color Limits",
    )
    color_percentile: float = pydantic.Field(
        default=99.5,
        description=(
            "Percentile of the data used as the upper color limit (used only "
            "with 'percentile' color limits)."
        ),
        title="Color Percentile",
        ge=50.0,
        le=100.0,
    )
    color_min: float = pydantic.Field(
        default=0.0,
        description="Lower color limit (used only with 'manual' color limits).",
        title="Color Min",
    )
    color_max: float = pydantic.Field(
        default=1.0,
        description="Upper color limit (used only with 'manual' color limits).",
        title="Color Max",
    )

    @pydantic.model_validator(mode='after')
    def _check_manual_limits(self) -> PlotScaleParams2d:
        if self.color_limits != ColorLimits.manual:
            return self
        if self.color_max <= self.color_min:
            raise ValueError("Color Max must be greater than Color Min.")
        if self.color_scale == PlotScale.log and self.color_min <= 0.0:
            raise ValueError("Color Min must be positive for a log color scale.")
        return self


class LayoutParams(pydantic.BaseModel):
    """Parameters for layout configuration."""

    combine_mode: CombineMode = pydantic.Field(
        default=CombineMode.overlay,
        description="How to combine multiple datasets: overlay or layout.",
        title="Combine Mode",
    )
    layout_columns: int = pydantic.Field(
        default=2,
        description="Number of columns to use when combining plots in layout mode.",
        title="Layout Columns",
        ge=1,
        le=5,
    )


class TimeWindowParams(pydantic.BaseModel):
    """Parameters for time-windowing and aggregation."""

    mode: TimeWindowMode = pydantic.Field(
        default=TimeWindowMode.window,
        description=(
            "Extraction mode: 'since_start' for the cumulative value since the "
            "run started, 'window' for the most recent update plus optional "
            "lookback over prior updates."
        ),
        title="Mode",
    )
    window_duration_seconds: float = pydantic.Field(
        default=0.0,
        description=(
            "Additional history to aggregate alongside the latest update "
            "(seconds). 0 means only the latest update."
        ),
        title="Window Duration (s)",
        ge=0.0,
        le=60.0,
    )
    aggregation: WindowAggregation = pydantic.Field(
        default=WindowAggregation.auto,
        description=(
            "Aggregation method for window mode. 'auto' uses 'nansum' for "
            "counts (unit='counts') and 'nanmean' otherwise."
        ),
        title="Aggregation",
    )

    def aggregates_updates(self) -> bool:
        """Whether these params combine several updates into one value.

        ``since_start`` and a zero duration both reduce to taking the most
        recent value of the subscribed stream; only window mode with a nonzero
        duration sums or averages across updates.
        """
        return self.mode is TimeWindowMode.window and self.window_duration_seconds > 0


SpectralAxisSelection = Literal['auto', 'toa', 'wavelength']
"""A plot's spectral-axis selection: a :class:`SpectralAxis`, or ``'auto'``."""


class SpectralAxisParams(pydantic.BaseModel):
    """Which spectral axis the plotted output is resolved on."""

    axis: SpectralAxisSelection = pydantic.Field(
        default='auto',
        description=(
            "Auto shows Time of arrival (TOA) if the job publishes it and "
            "Wavelength otherwise, and follows a restart of the job in another "
            "coordinate mode. The other options pin the axis."
        ),
        title="Axis",
        json_schema_extra={
            'labels': {
                'auto': 'Auto',
                'toa': 'Time of arrival (TOA)',
                'wavelength': 'Wavelength',
            }
        },
    )


class SpectralAxisMixin(pydantic.BaseModel):
    """Mixin adding a spectral-axis selector to plot parameters.

    The selected axis picks the backing field of every data source of the plot,
    together with the window mode (see ``WorkflowSpec.field_for``). Sources that
    do not depend on a spectral axis ignore it. ``'auto'`` is resolved per data
    source by the ``PlotOrchestrator``, against the coordinate mode of the jobs
    of its sources.
    """

    spectral_axis: SpectralAxisParams = pydantic.Field(
        default_factory=SpectralAxisParams,
        description=(
            "Show the output along time of arrival or along wavelength. A job "
            "publishes time-of-arrival outputs in coordinate mode 'Time of "
            "arrival (TOA)' or 'TOA and wavelength', and wavelength outputs in "
            "'Wavelength' or 'TOA and wavelength'."
        ),
        title="Spectral Axis",
    )

    @classmethod
    def hidden_spectral_axis_fields(
        cls, options: frozenset[SpectralAxis]
    ) -> frozenset[str]:
        """Return this class's fields whose control the view cannot back.

        Parameters
        ----------
        options:
            Spectral axes the view has a real backing field for.

        Returns
        -------
        :
            The selector unless the view offers a choice. A hidden selector keeps
            its default, which resolves to the view's only axis, or is ignored
            by a view that does not depend on one.
        """
        return frozenset() if len(options) > 1 else frozenset({'spectral_axis'})


class PlotParamsBase(SpectralAxisMixin):
    """Base class for plot parameters."""

    layout: LayoutParams = pydantic.Field(
        default_factory=LayoutParams,
        description="Layout options for combining multiple datasets.",
    )
    plot_aspect: PlotAspect = pydantic.Field(
        default_factory=PlotAspect,
        description="Aspect ratio options for the plot.",
    )


class PlotDisplayParams1d(PlotParamsBase):
    """Display parameters for 1D plots without windowing.

    Used by correlation histograms and other derived 1D plots that don't
    need window configuration (they process full timeseries data).
    """

    plot_scale: PlotScaleParams = pydantic.Field(
        default_factory=PlotScaleParams,
        description="Scaling options for the plot axes.",
    )
    ticks: TickParams = pydantic.Field(
        default_factory=TickParams,
        description="Tick configuration for plot axes.",
    )
    line: Line1dParams = pydantic.Field(
        default_factory=Line1dParams,
        description="1D line rendering options.",
    )
    legend: LegendParams = pydantic.Field(
        default_factory=LegendParams,
        description=(
            "Legend options. The legend lists one entry per overlaid curve; it "
            "is absent when a plot shows a single curve or uses layout mode."
        ),
    )


class PlotDisplayParams2d(PlotParamsBase):
    """Display parameters for 2D plots without windowing.

    Used by 2D correlation histograms and other derived 2D plots that don't
    need window configuration.
    """

    plot_scale: PlotScaleParams2d = pydantic.Field(
        default_factory=PlotScaleParams2d,
        description="Scaling options for the plot and color axes.",
    )
    ticks: TickParams = pydantic.Field(
        default_factory=TickParams,
        description="Tick configuration for plot axes.",
    )


class RateNormalizationParams(pydantic.BaseModel):
    """Parameters for normalizing counts to rate (counts per second)."""

    per_second: bool = pydantic.Field(
        default=False,
        description="Display as rate (counts per second) by dividing by the "
        "time duration between start_time and end_time.",
        title="Counts Per Second",
    )


class DetectorPixelNormalizationParams(pydantic.BaseModel):
    """Parameters for normalizing per-ROI values to one detector pixel."""

    per_detector_pixel: bool = pydantic.Field(
        default=False,
        description="Divide each ROI's values by the number of detector pixels "
        "inside the ROI, so that ROIs of different size can be compared. A detector "
        "pixel is one detector element, not an image pixel. Combined with 'Counts "
        "Per Second', this gives counts per second per detector pixel.",
        title="Per Detector Pixel",
    )


class SpectralUnitNormalizationParams(pydantic.BaseModel):
    """Parameters for normalizing counts to one unit of the spectral axis."""

    per_spectral_unit: bool = pydantic.Field(
        default=False,
        description="Divide counts by the width of the time-of-arrival or "
        "wavelength interval they were summed over: by each bin's width for "
        "spectra, by the width of the range filter (or of all bins without one) "
        "for images and totals. The "
        "result is in counts per unit of the histogram edges, e.g. counts/µs or "
        "counts/Å, so plots with different binning or range filters can be "
        "compared. The range filter selects whole bins, so the width is that of "
        "the bins it overlaps.",
        title="Per Unit TOA / Wavelength",
    )


class ImageNormalizationParams(
    SpectralUnitNormalizationParams, RateNormalizationParams
):
    """Parameters for normalizing to rate and to one unit of the spectral axis."""


class NormalizationParams(
    SpectralUnitNormalizationParams,
    DetectorPixelNormalizationParams,
    RateNormalizationParams,
):
    """Parameters for normalizing to rate, one detector pixel, and spectral unit."""


class WindowModeMixin(pydantic.BaseModel, abc.ABC):
    """Mixin for params selecting which windowing their data is drawn from.

    Plotters expose the choice differently -- full window controls for the
    general plots, a single cumulative toggle for the timeseries plotter -- but
    consumers downstream need only the resulting ``Windowing``, so that is what
    the interface offers.

    Because the control differs, so does what a view must back for it to mean
    anything, and so does the field that carries it. Each implementation
    therefore names its own fields to hide (see
    ``plotting_controller.hidden_window_fields``).
    """

    @abc.abstractmethod
    def windowing(self) -> Windowing:
        """Return the windowing the primary data role subscribes to."""

    @classmethod
    @abc.abstractmethod
    def hidden_fields(cls, options: frozenset[Windowing]) -> frozenset[str]:
        """Return this class's fields whose control the view cannot back.

        Parameters
        ----------
        options:
            Windowing options the view has a real backing field for.

        Returns
        -------
        :
            Names of fields to omit from the config UI. Hidden fields keep their
            default, which resolves to the view's only field either way.
        """


class TimeWindowMixin(WindowModeMixin):
    """Mixin adding a time-windowing/aggregation section to plot parameters."""

    time_window: TimeWindowParams = pydantic.Field(
        default_factory=TimeWindowParams,
        description=(
            "The live reduction emits a new result roughly once per second "
            "(longer for heavy workflows or under heavy load). The window "
            "duration sets how much recent history the dashboard aggregates "
            "for display; it does not affect what or how often the reduction "
            "emits."
            "<br><br>"
            "The window duration is a target, not a guarantee: the aggregation "
            "time range always covers at least one cadence interval, and will "
            "differ from the requested duration when it does not align with "
            "the reduction's current cadence. To compare values across "
            "different cadences or window durations, enable 'Counts Per Second' "
            "in the 'Normalization' tab."
        ),
        title="Time Window",
    )

    def windowing(self) -> Windowing:
        return (
            'since_start'
            if self.time_window.mode is TimeWindowMode.since_start
            else 'per_update'
        )

    @classmethod
    def hidden_fields(cls, options: frozenset[Windowing]) -> frozenset[str]:
        """Hide the whole group unless the view has something to window over.

        The duration control aggregates a span of the per-update field and stays
        meaningful on a view with no cumulative flavor; selecting ``since_start``
        there is rejected at config time instead, which keeps the duration
        control available (see ``plotting_controller.since_start_available``).
        """
        return frozenset() if 'per_update' in options else frozenset({'time_window'})


class RateMixin(pydantic.BaseModel):
    """Mixin adding a rate-normalization section to plot parameters."""

    normalization: RateNormalizationParams = pydantic.Field(
        default_factory=RateNormalizationParams,
        title="Normalization",
    )


class DetectorPixelMixin(pydantic.BaseModel):
    """Mixin adding a per-detector-pixel normalization section to plot parameters."""

    normalization: DetectorPixelNormalizationParams = pydantic.Field(
        default_factory=DetectorPixelNormalizationParams,
        title="Normalization",
    )

    @classmethod
    def hidden_pixel_fields(cls, template: sc.DataArray | None) -> frozenset[str]:
        """Return this class's fields whose control the output cannot back.

        The option divides by the ``detector_pixels`` coord, so it is offered only
        when the output template declares that coord. Unlike
        :meth:`WindowModeMixin.hidden_fields` this is strict for outputs without a
        template: an option that fails on every update is worse than one that is
        absent.

        Parameters
        ----------
        template:
            Template of the selected output, None if it has none.

        Returns
        -------
        :
            Dotted paths of the sub-fields to omit from the config UI.
        """
        if template is not None and DETECTOR_PIXELS_COORD in template.coords:
            return frozenset()
        return frozenset({'normalization.per_detector_pixel'})


class SpectralUnitMixin(pydantic.BaseModel):
    """Mixin adding a per-spectral-unit normalization section to plot parameters."""

    normalization: SpectralUnitNormalizationParams = pydantic.Field(
        default_factory=SpectralUnitNormalizationParams,
        title="Normalization",
    )

    @classmethod
    def hidden_spectral_fields(cls, template: sc.DataArray | None) -> frozenset[str]:
        """Return this class's fields whose control the output cannot back.

        The option divides counts by the spectral range coords of outputs summed
        over the spectral axis, or by the bin widths of spectra. It is offered only
        when the output template is in counts and declares those coords or bin
        edges along a spectral dim. Like
        :meth:`DetectorPixelMixin.hidden_pixel_fields`, this is strict for outputs
        without a template.

        Parameters
        ----------
        template:
            Template of the selected output, None if it has none.

        Returns
        -------
        :
            Dotted paths of the sub-fields to omit from the config UI.
        """
        if (
            template is not None
            and template.unit == 'counts'
            and (
                SPECTRAL_RANGE_LOW_COORD in template.coords
                or spectral_edge_dim(template) is not None
            )
        ):
            return frozenset()
        return frozenset({'normalization.per_spectral_unit'})


class ImageNormalizationMixin(SpectralUnitMixin, RateMixin):
    """Mixin adding rate and per-spectral-unit normalization in one section."""

    normalization: ImageNormalizationParams = pydantic.Field(
        default_factory=ImageNormalizationParams,
        title="Normalization",
    )


class NormalizationMixin(SpectralUnitMixin, DetectorPixelMixin, RateMixin):
    """Mixin adding rate, per-detector-pixel and per-spectral-unit normalization."""

    normalization: NormalizationParams = pydantic.Field(
        default_factory=NormalizationParams,
        title="Normalization",
    )


class TimeseriesDownsamplingParams(pydantic.BaseModel):
    """Parameters controlling timeseries downsampling and update throttling."""

    fine_period_seconds: float = pydantic.Field(
        default=1.0,
        description=(
            "Sample period for the Recent Window, and minimum interval between "
            "plot updates. Larger values reduce points and update frequency."
        ),
        title="Fine Period (s)",
        gt=0.0,
    )
    recent_seconds: float = pydantic.Field(
        default=3600.0,
        description=(
            "Length of the trailing window kept at <em>Fine Period</em> "
            "resolution. Older data falls into the <em>Coarse Period</em> band "
            "(or is dropped if Coarse Period is 0)."
        ),
        title="Recent Window (s)",
        ge=0.0,
    )
    coarse_period_seconds: float = pydantic.Field(
        default=300.0,
        description=(
            "Coarser sample period for data older than the Recent Window. "
            "Set to 0 to drop older data entirely."
        ),
        title="Coarse Period (s)",
        ge=0.0,
    )


class TimeseriesScaleParams(pydantic.BaseModel):
    """Axis scaling for the timeseries plotter.

    The x-axis is always an absolute datetime axis, on which log scale is
    meaningless (it would depend on the arbitrary epoch zero), so only the
    y-axis scale is offered.
    """

    y_scale: PlotScale = pydantic.Field(
        default=PlotScale.linear, description="Scale for y-axis", title="Y Axis Scale"
    )


class TimeseriesAccumulationParams(pydantic.BaseModel):
    """Which flavor of an output view the timeseries history follows."""

    cumulative: bool = pydantic.Field(
        default=False,
        description=(
            "Plot the total accumulated since the run started, instead of the "
            "value of each individual update."
        ),
        title="Cumulative",
    )


class PlotParamsTimeseries(WindowModeMixin, PlotDisplayParams1d):
    """Parameters for the timeseries plotter (downsampling + display)."""

    accumulation: TimeseriesAccumulationParams = pydantic.Field(
        default_factory=TimeseriesAccumulationParams,
        description=(
            "Which flavor of the output this plot follows over time: the value "
            "of each update as it arrives, or the total accumulated since the "
            "run started."
            "<br><br>"
            "The window duration and aggregation offered by the other plotters "
            "have no counterpart here: this plot shows every sample the buffer "
            "holds, thinned only by <em>Downsampling</em>."
        ),
        title="Accumulation",
    )
    plot_scale: TimeseriesScaleParams = pydantic.Field(
        default_factory=TimeseriesScaleParams,
        description="Scaling options for the plot axes.",
    )
    downsampling: TimeseriesDownsamplingParams = pydantic.Field(
        default_factory=TimeseriesDownsamplingParams,
        description=(
            "Controls how much detail this plot shows over the lifetime of the "
            "run. Performance depends on the total number of points displayed: "
            "too many and the plot - and the rest of the dashboard - becomes "
            "sluggish."
            "<br><br>"
            "The plot keeps a trailing <em>Recent</em> window at <em>Fine "
            "Period</em> resolution, plus a coarser band at <em>Coarse "
            "Period</em> that extends the rest of the run's history (set "
            "<em>Coarse Period</em> to 0 to drop older data instead)."
            "<br><br>"
            "Aim to keep the total under a few thousand points for smooth plots. "
            "Some examples for a 1 Hz source: the defaults (1 s / 1 h / 5 min) "
            "stay near 4 000 points regardless of run length; raising <em>Recent "
            "Window</em> to 12 h at 1 s <em>Fine Period</em> adds about 43 000 "
            "points - likely too many; for week-long runs, a <em>Coarse "
            "Period</em> of 1 h keeps the count below 4 000."
        ),
    )

    def windowing(self) -> Windowing:
        return 'since_start' if self.accumulation.cumulative else 'per_update'

    @classmethod
    def hidden_fields(cls, options: frozenset[Windowing]) -> frozenset[str]:
        """Hide the toggle unless the view backs both flavors.

        The toggle offers nothing but the choice between them, so on a view
        backing only one, one of its two states either lies about the data shown
        or is rejected at config time.
        """
        if {'per_update', 'since_start'} <= options:
            return frozenset()
        return frozenset({'accumulation'})


class PlotParams1d(NormalizationMixin, TimeWindowMixin, PlotDisplayParams1d):
    """Common parameters for 1D plots with windowing support."""


class PlotParamsTimeseriesOverlay(DetectorPixelMixin, PlotParamsTimeseries):
    """Parameters for timeseries plots with one curve per entry."""


class PlotParams2d(ImageNormalizationMixin, TimeWindowMixin, PlotDisplayParams2d):
    """Common parameters for 2D plots with windowing support."""


class PlotParams3d(RateMixin, TimeWindowMixin, PlotDisplayParams2d):
    """Parameters for 3D slicer plots (renders a 2D slice)."""


class BarOrientation(pydantic.BaseModel):
    """Orientation options for bar plots."""

    horizontal: bool = pydantic.Field(
        default=False,
        description="If True, bars are horizontal; if False, bars are vertical.",
        title="Horizontal Bars",
    )


class PlotParamsBars(NormalizationMixin, TimeWindowMixin, PlotParamsBase):
    """Parameters for bar plots of 0D scalar data or 1D data, one bar per entry."""

    orientation: BarOrientation = pydantic.Field(
        default_factory=BarOrientation,
        description="Bar orientation options.",
    )


class TableNotation(StrEnum):
    """Number notation for table value columns."""

    auto = 'auto'
    scientific = 'scientific'
    decimal = 'decimal'
    compact = 'compact'


class TableFormatParams(pydantic.BaseModel):
    """Number formatting for table value columns."""

    notation: TableNotation = pydantic.Field(
        default=TableNotation.auto,
        description=(
            "Number notation for value columns: 'auto' uses scientific notation "
            "for very large or very small magnitudes and fixed-point otherwise, "
            "'scientific' always uses scientific notation, 'decimal' always uses "
            "fixed-point, 'compact' abbreviates magnitudes with k/m/b/t suffixes "
            "(e.g. 140k, 1.4m)."
        ),
        title="Notation",
    )
    precision: int = pydantic.Field(
        default=3,
        description=(
            "Digits after the decimal point (mantissa digits in scientific and "
            "compact notation). Negative values round the magnitude to powers of "
            "ten (e.g. -3 rounds to thousands, showing 140000); this only applies "
            "to 'decimal' notation and is treated as 0 otherwise."
        ),
        title="Precision",
        ge=-9,
        le=10,
    )


class PlotParamsTable(NormalizationMixin, TimeWindowMixin, PlotParamsBase):
    """Parameters for tabular display of 0D scalar data or 1D data."""

    format: TableFormatParams = pydantic.Field(
        default_factory=TableFormatParams,
        description="Number formatting for table value columns.",
    )
