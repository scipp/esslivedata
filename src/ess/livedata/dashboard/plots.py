# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""This file contains utilities for creating plots in the dashboard."""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import holoviews as hv
import numpy as np

# holoviews imports pandas lazily during rendering (e.g. the masked-type check
# in its isfinite). If that first import races another thread's pandas import,
# the render fails on a partially initialized module (#1192). Import eagerly,
# before any render thread exists.
import pandas  # noqa: F401
import scipp as sc
from bokeh.palettes import Viridis256
from holoviews.core.util import range_pad
from holoviews.plotting.util import get_axis_padding

from ess.livedata.config.roi_names import DETECTOR_AREA_COORD, DETECTOR_PIXELS_COORD
from ess.livedata.config.spectral_coords import (
    SPECTRAL_DIMS,
    SPECTRAL_RANGE_HIGH_COORD,
    SPECTRAL_RANGE_LOW_COORD,
    spectral_edge_dim,
)
from ess.livedata.config.workflow_spec import DataKey
from ess.livedata.core.timestamp import Timestamp

from .data_roles import PRIMARY
from .extractors import is_event_count
from .facility_time import facility_time_hook, format_facility_time
from .frame_aspect import make_frame_aspect_opts
from .image_hover import index_axis_hover_spec, make_hover_hook
from .plot_params import (
    ColorLimits,
    CombineMode,
    LayoutParams,
    LegendPosition,
    PlotAspect,
    PlotDisplayParams1d,
    PlotDisplayParams2d,
    PlotParams1d,
    PlotParams2d,
    PlotParamsBars,
    PlotParamsTimeseries,
    PlotParamsTimeseriesOverlay,
    PlotScale,
    PlotScaleParams,
    PlotScaleParams2d,
    TickParams,
    TimeseriesDownsamplingParams,
)
from .range_hook import Axis, RangeTargets
from .scipp_to_holoviews import HvConverter1d, to_holoviews
from .timeseries_downsample import downsample_timeseries


def _latest_time_ns(primary: dict[DataKey, sc.DataArray]) -> int | None:
    """Latest time-coord value across the primary dict, as int64 nanoseconds.

    Caller is the timeseries plotter, so each DataArray has a non-empty
    datetime64 ``time`` coord (guaranteed by FullHistoryExtractor).
    """
    if not primary:
        return None
    return max(
        int(np.datetime64(da.coords['time'].values[-1], 'ns').astype('int64'))
        for da in primary.values()
    )


# Used only to widen a degenerate range (see ensure_span); the per-axis
# padding fraction itself comes from HoloViews (see _hv_axis_padding).
_DEGENERATE_PAD = 0.05
_DEGENERATE_PAD_MIN = 0.5
_DEGENERATE_LOG_FACTOR = 1.1
_DEGENERATE_PAD_NS = 1e9  # one second, for epoch-nanosecond axes
_DEGENERATE_ULPS = 4


def _hv_axis_padding(element_type: type) -> tuple[float, float, float]:
    """Per-axis ``(xpad, ypad, zpad)`` padding HoloViews applies for an element.

    Sourced from the element's registered Bokeh plot class so autoscale ranges
    frame the data exactly as HoloViews would: images pad nothing, curves pad
    only y, histograms and scatter pad both axes. The values are fractions of
    the data span, matching how :func:`range_pad` interprets them.
    """
    plot_cls = hv.Store.registry['bokeh'][element_type]
    return get_axis_padding(plot_cls.param.padding.default)


def is_degenerate_span(lo: float, hi: float) -> bool:
    """Whether ``(lo, hi)`` is too narrow for float64 to resolve.

    Measured in units of the float64 spacing at the range's own magnitude, so
    one test serves data axes and epoch-nanosecond datetime axes alike: a
    float64 step is ~1e-16 next to a temperature in kelvin but a few hundred
    nanoseconds next to a 2020s epoch, which is precisely the resolution below
    which each range stops carrying information. A few ULP of slack admits
    ranges that are nominally non-empty yet still unrenderable, such as the
    one-ULP upper bound ``scipp.hist`` derives from a constant coord.
    """
    return hi - lo <= _DEGENERATE_ULPS * np.spacing(max(abs(lo), abs(hi)))


def ensure_span(
    lo: float, hi: float, *, log: bool, datetime: bool = False
) -> tuple[float, float]:
    """Widen a degenerate range so Bokeh has something to render.

    ``range_pad`` derives padding from the span, so it leaves a single-valued
    range (constant image, single point or bin) untouched; HoloViews handles
    this separately via ``default_span``. Bump multiplicatively on log axes to
    keep the lower bound positive, additively on linear axes.

    The additive offset is a fraction of the magnitude, which presumes the axis
    is measured from its zero. A datetime axis is measured from the epoch, where
    5% of the magnitude is decades, so widen it by a fixed interval instead.
    """
    if not is_degenerate_span(lo, hi):
        return lo, hi
    if log:
        return lo / _DEGENERATE_LOG_FACTOR, hi * _DEGENERATE_LOG_FACTOR
    if datetime:
        offset = _DEGENERATE_PAD_NS
    else:
        offset = max(abs(lo) * _DEGENERATE_PAD, _DEGENERATE_PAD_MIN)
    return lo - offset, hi + offset


def _pad_range(
    lo: float, hi: float, *, pad: float, log: bool, datetime: bool = False
) -> tuple[float, float]:
    """Pad ``(lo, hi)`` by fraction ``pad`` using HoloViews' range padding.

    ``pad`` is the per-axis fraction HoloViews assigns to the element type (see
    :func:`_hv_axis_padding`); :func:`range_pad` applies it in data space, or in
    log space when ``log=True``. ``pad=0`` (e.g. every image axis) is a no-op
    beyond the degenerate-range guard.
    """
    lo, hi = ensure_span(lo, hi, log=log, datetime=datetime)
    return range_pad(lo, hi, pad, log)


def _bounds_for_log(
    bounds: tuple[float, float], *, log: bool
) -> tuple[float, float] | None:
    """Validate explicit ``(lo, hi)`` bounds for an axis.

    Returns ``None`` if any bound is non-finite, or if ``log=True`` and the
    lower bound is non-positive — log axes require strictly positive bounds.
    """
    lo, hi = bounds
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    if log and lo <= 0.0:
        return None
    return lo, hi


def _finite_min_max(
    values: np.ndarray, *, log: bool = False
) -> tuple[float, float] | None:
    """Return finite (min, max) of ``values``, or ``None`` if none qualify.

    Parameters
    ----------
    values:
        Input array.
    log:
        If True, also drop non-positive values. ``LogColorMapper`` and
        Bokeh's log axes reject non-positive bounds, so any padding derived
        from a non-positive ``lo`` would break rendering.
    """
    if values.size == 0:
        return None
    mask = np.isfinite(values)
    if log:
        mask &= values > 0
    finite = values[mask]
    if finite.size == 0:
        return None
    if np.issubdtype(finite.dtype, np.datetime64):
        # Range targets are bare floats. For a datetime axis the agreed unit is
        # epoch nanoseconds -- the unit ``range_hook`` reconstructs a datetime64
        # against. Normalize here so that contract holds regardless of the
        # source coord's datetime unit (and so ``float()`` does not choke on a
        # non-ns datetime64 scalar, which converts to ``datetime.datetime``).
        finite = finite.astype('datetime64[ns]').astype('int64')
    return float(finite.min()), float(finite.max())


# Values above which _color_range takes the percentile of a random sample. The
# percentile of a 4096x4096 image would otherwise cost ~200 ms per update.
_PERCENTILE_SAMPLE_SIZE = 1_000_000


def _color_range(
    values: np.ndarray, scale_opts: PlotScaleParams2d
) -> tuple[float, float] | None:
    """Return the color autoscale range of ``values``, or ``None`` if there is none.

    The range spans the finite values (positive values on a log color scale). With
    ``ColorLimits.percentile`` the upper limit is the ``color_percentile`` of those
    values instead of their maximum, unless that does not exceed the minimum, as in
    a mostly empty image.
    """
    log = scale_opts.color_scale == PlotScale.log
    extent = _finite_min_max(values, log=log)
    if extent is None or scale_opts.color_limits != ColorLimits.percentile:
        return extent
    sample = values.ravel()
    if sample.size > _PERCENTILE_SAMPLE_SIZE:
        # Fixed seed: identical data gives an identical range on every update.
        rng = np.random.default_rng(0)
        sample = sample[rng.integers(0, sample.size, _PERCENTILE_SAMPLE_SIZE)]
    mask = np.isfinite(sample)
    if log:
        mask &= sample > 0
    hi = float(np.percentile(sample[mask], scale_opts.color_percentile))
    lo = extent[0]
    return (lo, hi) if hi > lo else extent


def _as_float(values: np.ndarray) -> np.ndarray:
    """``values`` as floats, datetimes as epoch nanoseconds and NaT as NaN.

    The units of the range targets (see :func:`_finite_min_max`).
    """
    if not np.issubdtype(values.dtype, np.datetime64):
        return values.astype('float64', copy=False)
    result = values.astype('datetime64[ns]').astype('int64').astype('float64')
    result[np.isnat(values)] = np.nan
    return result


@dataclass(frozen=True, eq=False)
class _DrawnYExtents:
    """The y-extent of each drawn value of 1-D data, with the x-span it covers.

    Lets the y target be fitted to the values within a visible x-window rather
    than to all data (#1333). A value is within the window if its x-span
    overlaps it. The x-span is the bin for a histogram and the point for points.
    On a line it reaches to the neighbouring points: a segment crossing the
    window's edge is drawn up to the edge, and the y-range must cover it. The
    y-extent of a value includes its error whiskers when errors are shown, since
    they extend the rendered y-range to ``value ± stddev`` (see
    ``HvConverter1d.error_bars`` / ``spread``). Values that cannot be drawn --
    non-finite, or non-positive on a log axis -- are left out.

    Bounds are floats in the units of the range targets: epoch nanoseconds on a
    datetime axis.
    """

    x_lo: np.ndarray
    x_hi: np.ndarray
    y_lo: np.ndarray
    y_hi: np.ndarray
    pad: float
    """Fraction of the span HoloViews pads the y-axis by (see :func:`_pad_range`)."""
    log: bool

    @classmethod
    def from_data(
        cls,
        data: sc.DataArray,
        dim: str,
        mode: str,
        *,
        show_errors: bool,
        pad: float,
        log: bool,
    ) -> _DrawnYExtents:
        """Extents of ``data`` as drawn along ``dim`` in ``mode``.

        ``dim`` has bin edges in histogram mode and points otherwise (see
        :func:`_resolve_line1d_mode`). Lines of an overlay that share one x
        coord are merged into one extent per x-span: only their union is ever
        fitted.
        """
        values = data.values
        candidates = [values]
        if show_errors and data.variances is not None:
            std = np.sqrt(data.variances)
            candidates += [values - std, values + std]
        y = np.stack(candidates)
        valid = np.isfinite(y)
        if log:
            valid &= y > 0
        coord = data.coords[dim]
        # The candidate axis, and the data dims the x coord does not depend on.
        merged = (0, *(i + 1 for i, d in enumerate(data.dims) if d not in coord.dims))
        y_lo = np.where(valid, y, np.inf).min(axis=merged)
        y_hi = np.where(valid, y, -np.inf).max(axis=merged)
        # A value's own position, and the neighbours a line reaches to.
        if mode == 'histogram':
            own, reach = [coord[dim, :-1], coord[dim, 1:]], []
        elif mode == 'line':
            before = sc.concat([coord[dim, :1], coord[dim, :-1]], dim)
            after = sc.concat([coord[dim, 1:], coord[dim, -1:]], dim)
            own, reach = [coord], [before, after]
        else:
            own, reach = [coord], []
        sizes = {d: size for d, size in data.sizes.items() if d in coord.dims}
        x = [_as_float(sc.broadcast(b, sizes=sizes).values) for b in own + reach]
        # A value at a non-finite position is not drawn; a non-finite neighbour
        # only ends the line there (fmin/fmax ignore it).
        drawn = np.isfinite(y_lo) & np.logical_and.reduce(
            [np.isfinite(v) for v in x[: len(own)]]
        )
        x_lo, x_hi = np.fmin.reduce(x), np.fmax.reduce(x)
        return cls(
            x_lo=x_lo[drawn],
            x_hi=x_hi[drawn],
            y_lo=y_lo[drawn],
            y_hi=y_hi[drawn],
            pad=pad,
            log=log,
        )

    def target(
        self, x_window: tuple[float, float] | None = None
    ) -> tuple[float, float] | None:
        """Padded y-range of the values overlapping ``x_window``, or of all values.

        Returns ``None`` when no value lies in the window.
        """
        y_lo, y_hi = self.y_lo, self.y_hi
        if x_window is not None:
            lo, hi = x_window
            visible = (self.x_hi >= lo) & (self.x_lo <= hi)
            y_lo, y_hi = y_lo[visible], y_hi[visible]
        if y_lo.size == 0:
            return None
        return _pad_range(
            float(y_lo.min()), float(y_hi.max()), pad=self.pad, log=self.log
        )


def _fit_y_to_window(
    targets: RangeTargets,
    y_extents: _DrawnYExtents | None,
    x_window: tuple[float, float] | None,
) -> RangeTargets:
    """``targets`` with ``y`` fitted to the values within ``x_window``.

    Unchanged without a window or without extents to fit; without ``y`` when no
    value lies in the window.
    """
    if x_window is None or y_extents is None:
        return targets
    fitted = {axis: target for axis, target in targets.items() if axis != 'y'}
    if (y := y_extents.target(x_window)) is not None:
        fitted['y'] = y
    return fitted


_READABLE_UNITS = {
    sc.Unit('counts/mm**2'): 'counts/mm²',
    sc.Unit('counts/mm**2/s'): 'counts/mm²/s',
}


def _unit_label(unit: sc.Unit) -> str:
    """Label of ``unit``, readable for the units of images weighted by area.

    scipp prints counts/mm²/s in SI base form, as ``Mcounts*m^-2*s^-1``.
    """
    return _READABLE_UNITS.get(unit, str(unit))


def _normalize_to_rate(da: sc.DataArray) -> sc.DataArray:
    """Normalize data to rate (per second) using start_time/end_time coords.

    Only applies to event counts (see :func:`is_event_count`). Returns the input
    unchanged for other units, if the required time coordinates are missing, or
    if the duration is not positive.
    """
    if not is_event_count(da.unit):
        return da
    if 'start_time' not in da.coords or 'end_time' not in da.coords:
        return da
    duration_s = (da.coords['end_time'] - da.coords['start_time']).to(
        unit='s', dtype='float64'
    )
    if duration_s.value <= 0:
        return da
    return da / duration_s


def _normalize_per_roi_size(da: sc.DataArray, *, per_area: bool) -> sc.DataArray:
    """Divide data by the size of the ROI each value was summed over.

    The divisor is the ``detector_pixels`` coord, or with ``per_area`` the
    ``detector_area`` coord in mm², broadcast along its dims (the ``roi`` dim of
    per-ROI outputs). An ROI without detector pixels has no counts either, so its
    values become 0/0 = NaN.

    The divisor is the magnitude of the size, so the unit stays ``counts`` and
    rate normalization still applies. The plotter shows ``pixel`` or ``mm²`` in
    the value label instead.

    Raises if the coord is missing. The config UI offers each option only for
    outputs whose template declares its coord, so a missing coord means the data
    does not match its spec; plotting the data unnormalized under a per-ROI-size
    setting would mislabel it.
    """
    option, coord, unit = (
        ('Per Unit Area', DETECTOR_AREA_COORD, 'mm**2')
        if per_area
        else ('Per Detector Pixel', DETECTOR_PIXELS_COORD, 'dimensionless')
    )
    size = da.coords.get(coord)
    if size is None:
        raise ValueError(
            f"'{option}' needs a {coord!r} coord, which this output does not have."
        )
    return da / (size.to(unit=unit) / sc.scalar(1.0, unit=unit))


def _normalize_per_spectral_unit(da: sc.DataArray) -> sc.DataArray:
    """Divide counts by the width of the spectral interval each value was summed over.

    Spectra are divided by the width of each bin along their spectral dim. Outputs
    summed over the spectral axis carry the summed interval as the spectral range
    coords. Bin edges take precedence, since range coords on data that still has
    its spectral bins describe the whole selection, not each bin.

    The divisor is the magnitude of the width, so the unit stays ``counts`` and
    rate normalization still applies. The plotter shows the unit of the width in the
    value label instead (see :func:`_spectral_unit`), because scipp would print, e.g.,
    counts/ms as kcounts/s and counts/Å/s in base units.

    Raises if the data has neither bin edges along a spectral dim nor the range
    coords. The config UI offers the option only for outputs whose template declares
    either, so this means the data does not match its spec.
    """
    if (dim := spectral_edge_dim(da)) is not None:
        edges = da.coords[dim]
        width = edges[dim, 1:] - edges[dim, :-1]
    elif SPECTRAL_RANGE_LOW_COORD in da.coords:
        width = (
            da.coords[SPECTRAL_RANGE_HIGH_COORD] - da.coords[SPECTRAL_RANGE_LOW_COORD]
        )
    else:
        raise ValueError(
            "'Per Unit TOA / Wavelength' needs bin edges along one of "
            f"{SPECTRAL_DIMS} or spectral range coords, which this output does not "
            "have."
        )
    return da / (width / sc.scalar(1.0, unit=width.unit))


def _spectral_unit(da: sc.DataArray) -> sc.Unit | None:
    """Unit of the spectral widths :func:`_normalize_per_spectral_unit` divided by.

    Taken from the coord rather than the widths, so that it can also be read from
    data whose bin edges were replaced by midpoints for drawing.
    """
    if (dim := next((d for d in da.dims if d in SPECTRAL_DIMS), None)) is not None:
        return da.coords[dim].unit
    return da.coords[SPECTRAL_RANGE_LOW_COORD].unit


#: HoloViews resolves a colormap given by name through matplotlib on every render,
#: in every session: about 1 ms per image plot per frame. It uses a list as is.
#: Resolving any name also imports colorcet, on the IOLoop of the first session
#: to render: ~70 ms, or ~2.8 s with matplotlib < 3.11.2 (matplotlib#32172).
#: Colormapped elements must therefore get a list, including those that would
#: otherwise fall back to HoloViews' default colormap.
_VIRIDIS = list(Viridis256)


def _identity(x: str) -> str:
    return x


def _typed_opts(element_types: Iterable[type], **options: Any) -> list[hv.Options]:
    """Build per-element-type ``Options`` for declaring style once on a DynamicMap.

    ``responsive`` and most plot options are invalid on ``Layout``, so styling
    hoisted onto a DynamicMap must be keyed to concrete leaf element types rather
    than applied generically.
    """
    return [getattr(hv.opts, t.__name__)(**options) for t in element_types]


def legend_overlay_opts(position: LegendPosition | None) -> dict[str, Any]:
    """HoloViews overlay opts realizing a legend placement.

    Empty for a layer that draws no legend, so that a cell fusing several layers
    takes its legend from whichever of them does.
    """
    if position is None:
        return {}
    if position is LegendPosition.hidden:
        return {'show_legend': False}
    return {'legend_position': position.name}


@dataclass(frozen=True)
class TitleResolver:
    """Resolves raw source and output names to human-readable display titles.

    Parameters
    ----------
    source:
        Maps raw source names to display titles.
    output:
        Maps raw output names to display titles.
    dim:
        Maps coord/dim names to display titles for plot axis labels.
    include_output_in_label:
        Whether to include the output name in legend labels. When all layers
        in a cell share the same output, the output is already on the Y-axis
        and repeating it in the legend is redundant.
    """

    source: Callable[[str], str] = _identity
    output: Callable[[str], str] = _identity
    dim: Callable[[str], str] = _identity
    include_output_in_label: bool = True

    def get_legend_label(self, source_name: str, output_name: str) -> str:
        """Build the legend label for a data layer."""
        source = self.source(source_name)
        if self.include_output_in_label:
            return f'{source}/{self.output(output_name)}'
        return source

    def get_axis_label(self, output_name: str) -> str:
        """Resolve an output name to a display title for axis labels."""
        return self.output(output_name)


class PresenterBase:
    """
    Base class for presenters with dirty flag tracking.

    Tracks whether new data has been computed since the last time this
    presenter consumed an update. This enables efficient polling-based
    update detection in multi-session scenarios.

    Parameters
    ----------
    plotter:
        The plotter that creates and manages this presenter's state.
    owner:
        Optional "logical owner" for identity checks. Used when a plotter
        delegates presenter creation to an inner renderer but wants to be
        recognized as the owner for lifecycle management (e.g., detecting
        plotter replacement). Defaults to plotter if not specified.
    """

    def __init__(self, plotter: Plotter, *, owner: Plotter | None = None) -> None:
        self._plotter = plotter
        self._owner = owner
        self._dirty: bool = False

    def is_owned_by(self, plotter: Plotter) -> bool:
        """Check if this presenter is owned by the given plotter."""
        owner = self._owner if self._owner is not None else self._plotter
        return owner is plotter

    def _mark_dirty(self) -> None:
        """Mark this presenter as having a pending update."""
        self._dirty = True

    def has_pending_update(self) -> bool:
        """Check if there is a pending update to present."""
        return self._dirty

    def consume_update(self) -> Any:
        """
        Consume the pending update and return the cached state.

        Clears the dirty flag and returns the plotter's cached state.
        """
        self._dirty = False
        return self._plotter.get_cached_state()

    def present(self, pipe: hv.streams.Pipe) -> hv.DynamicMap | hv.Element:
        """Create a DynamicMap or Element for this session from a data pipe."""
        raise NotImplementedError("Subclasses must implement present()")


class DefaultPresenter(PresenterBase):
    """
    Default presenter for standard plotters.

    Pipe receives pre-computed HoloViews elements from PlotDataService.
    DynamicMap just passes through the data - no computation per-session.

    Plotters requiring interactive controls (kdims) must override
    create_presenter() to return a custom presenter.
    """

    def present(self, pipe: hv.streams.Pipe) -> hv.DynamicMap:
        """Create a DynamicMap that passes through pre-computed elements.

        The elements arrive already styled from :meth:`Plotter.compute`. Styling
        must not be applied here: ``DynamicMap.opts`` is not a one-off, it wraps
        the map (in place, unless ``clone=True``) in a ``Dynamic`` operation that
        re-applies the options to every frame, in every session, on the shared
        IOLoop.
        """

        def passthrough(data):
            return data

        return hv.DynamicMap(passthrough, streams=[pipe], cache_size=1)


class StaticPresenter(PresenterBase):
    """
    Presenter for static plots. Returns the element directly.

    Static plots (rectangles, lines, etc.) don't need DynamicMaps since their
    content doesn't change. The pipe.data contains the pre-computed hv.Element
    which is returned as-is.
    """

    def present(self, pipe: hv.streams.Pipe) -> hv.Element:
        """Return the static element from the pipe data."""
        return pipe.data


@dataclass(frozen=True)
class TimeBounds:
    """Data-time bounds backing the freshness/lag indicator.

    ``min_end`` is the end time of the oldest data, giving worst-case staleness.
    ``min_start`` and ``max_end`` bound the full data range and are present only
    when start times exist on the data. ``created_at`` is the wall-clock instant
    these bounds were computed, anchoring the two distinct freshness measures:
    data age (``now`` minus the data's end time, the headline indicator) and
    pipeline lag (frozen at compute time, the per-layer diagnostic detail).
    """

    min_end: Timestamp
    created_at: Timestamp
    min_start: Timestamp | None = None
    max_end: Timestamp | None = None

    def age_seconds(self, now: Timestamp | None = None) -> float:
        """Wall-clock age of the oldest displayed data (``now`` minus its end).

        Recomputed against a shared ``now`` so ages are comparable across plots
        and grow while a stream is stalled -- the headline freshness indicator.
        """
        now = Timestamp.now() if now is None else now
        return (now - self.min_end).to_seconds()

    def lag_seconds(self) -> float:
        """Pipeline latency: oldest data's end time to when it was plotted.

        Frozen at compute time -- the reduction's processing delay, anchored to
        each plot's own render moment and so not comparable across plots.
        """
        return (self.created_at - self.min_end).to_seconds()


def _compute_time_bounds(data: dict[str, sc.DataArray]) -> TimeBounds | None:
    """
    Extract time bounds from start_time/end_time coordinates.

    Returns the earliest start_time, the earliest end_time (oldest data, for
    worst-case lag), and the latest end_time across all DataArrays. Returns None
    if no end_time coordinate is found.
    """
    min_start: Timestamp | None = None
    min_end: Timestamp | None = None
    max_end: Timestamp | None = None

    for da in data.values():
        if 'start_time' in da.coords:
            start = Timestamp.from_scipp(da.coords['start_time'])
            min_start = start if min_start is None else min(min_start, start)
        if 'end_time' in da.coords:
            end = Timestamp.from_scipp(da.coords['end_time'])
            min_end = end if min_end is None else min(min_end, end)
            max_end = end if max_end is None else max(max_end, end)

    if min_end is None:
        return None
    return TimeBounds(
        min_end=min_end,
        created_at=Timestamp.now(),
        min_start=min_start,
        max_end=max_end,
    )


def merge_time_bounds(bounds: Iterable[TimeBounds | None]) -> TimeBounds | None:
    """Combine bounds across layers: earliest start, oldest end, latest end.

    ``min_end`` is the oldest across layers, so the cell's age reflects its most
    stale layer (worst case). ``created_at`` takes the earliest to match.
    """
    present = [b for b in bounds if b is not None]
    if not present:
        return None
    starts = [b.min_start for b in present if b.min_start is not None]
    ends = [b.max_end for b in present if b.max_end is not None]
    return TimeBounds(
        min_end=min(b.min_end for b in present),
        created_at=min(b.created_at for b in present),
        min_start=min(starts) if starts else None,
        max_end=max(ends) if ends else None,
    )


def format_time_info(bounds: TimeBounds) -> str:
    """Format time bounds as a range + lag string, e.g. "12:34:56 (Lag: 2.3s)".

    ``Lag`` is the frozen pipeline latency, not wall-clock staleness.
    """
    lag_s = bounds.lag_seconds()
    if bounds.min_start is not None and bounds.max_end is not None:
        start_str = format_facility_time(bounds.min_start)
        end_str = format_facility_time(bounds.max_end)
        return f'{start_str} - {end_str} (Lag: {lag_s:.1f}s)'
    return f'{format_facility_time(bounds.min_end)} (Lag: {lag_s:.1f}s)'


def _is_element_opt(opt: hv.Options) -> bool:
    """Whether ``opt`` targets an Element rather than a container."""
    element = getattr(hv, opt.key.split('.')[0], None)
    return isinstance(element, type) and issubclass(element, hv.Element)


def layout_shape(frame: Any) -> tuple[type, ...] | None:
    """Types of a layout frame's items in order, or None for any other frame.

    A DynamicMap returning ``hv.Layout`` is split into one sub-map per item of
    the first frame it renders. Every later frame must have the same number of
    items of each type; HoloViews logs any other frame as an error instead of
    raising, and the plot stops updating for good (#1301). Frames with a
    different shape therefore need a new DynamicMap, not a pipe send.
    """
    if not isinstance(frame, hv.Layout):
        return None
    return tuple(type(item) for item in frame)


class Plotter:
    """
    Base class for plots that support autoscaling.

    Tracks presenters via WeakSet and marks them dirty when state changes.
    This enables efficient polling-based update detection.
    """

    AUTOSCALE_AXES: ClassVar[frozenset[Axis]] = frozenset()
    """Per-axis autoscale capability. Override per subclass."""

    FITS_Y_TO_VISIBLE_X: ClassVar[bool] = False
    """Whether the ``y`` target can be fitted to the data within an x-window.

    True for 1-D plotters, whose y-axis shows values over the x-axis (see
    :meth:`iter_range_targets`). Static, as the autoscale controller decides at
    its first render, before any data, whether to follow the x-range.
    """

    IS_ANNOTATION: ClassVar[bool] = False
    """Whether this layer is drawn in another layer's coordinate space.

    ROI overlays are annotations: they are composed on top of the layer that
    determines the figure's bounds, so they never need bounds of their own. See
    :attr:`applies_ranges`.
    """

    _autoscale_axes_override: frozenset[Axis] | None = None

    @property
    def autoscale_axes(self) -> frozenset[Axis]:
        """Axes for which this instance exposes autoscale controls.

        Defaults to :attr:`AUTOSCALE_AXES`. An instance narrows it when a
        static config fixes an axis (e.g. manual color limits remove ``'c'``),
        so the cell's autoscale controller skips both the toolbar toggle and
        the per-render range write for that axis.
        """
        if self._autoscale_axes_override is not None:
            return self._autoscale_axes_override
        return self.AUTOSCALE_AXES

    @property
    def is_overlayable(self) -> bool:
        """Whether this plotter's element can share a figure with sibling layers.

        Layout-mode plotters produce an ``hv.Layout``, which cannot be fused via
        ``hv.Overlay``. Cells use this to forbid such layers (and tables, see
        :class:`TablePlotter`) from sharing a cell with other layers.
        """
        return self.layout_params.combine_mode != CombineMode.layout

    @property
    def legend_position(self) -> LegendPosition | None:
        """Where this layer wants its legend, or None if it draws none.

        The cell needs this because a multi-layer cell collates the layers into
        an outer ``hv.Overlay`` that owns the legend, discarding the inner
        overlays' legend opts (see ``widgets/cell.py``).
        """
        return self._legend_position

    def __init__(
        self,
        *,
        aspect_params: PlotAspect | None = None,
        layout_params: LayoutParams | None = None,
        legend_position: LegendPosition | None = None,
        normalize_per_detector_pixel: bool = False,
        normalize_per_unit_area: bool = False,
        normalize_per_spectral_unit: bool = False,
        normalize_to_rate: bool = False,
    ):
        """
        Initialize the plotter.

        Parameters
        ----------
        layout_params:
            Layout parameters for combining multiple datasets. If None, uses defaults.
        legend_position:
            Where the legend is drawn relative to the plot frame. None for
            plotters that draw no legend, which leaves the choice to whichever
            layer of the cell does draw one.
        normalize_per_detector_pixel:
            If True, divide data by its ``detector_pixels`` coord before plotting,
            ahead of any rate normalization.
        normalize_per_unit_area:
            If True, divide data by its ``detector_area`` coord before plotting,
            ahead of any rate normalization.
        normalize_per_spectral_unit:
            If True, divide counts by the width of the time-of-arrival or
            wavelength interval each value was summed over before plotting.
        normalize_to_rate:
            If True, normalize counts data to rate (counts/s) using
            start_time/end_time coordinates before plotting.
        """
        self._normalize_per_detector_pixel = normalize_per_detector_pixel
        self._normalize_per_unit_area = normalize_per_unit_area
        self._normalize_per_spectral_unit = normalize_per_spectral_unit
        self._normalize_to_rate = normalize_to_rate
        self._legend_position = legend_position
        self._cached_state: Any | None = None
        self._time_bounds: TimeBounds | None = None
        # Range targets, and the y-extents to fit them to an x-window (1-D
        # plotters only), set by _publish_range_targets.
        self._range_targets: tuple[
            dict[DataKey, RangeTargets], dict[DataKey, _DrawnYExtents]
        ] = ({}, {})
        # Filled by plot() during compute(), then published.
        self._pending_range_targets: dict[DataKey, RangeTargets] = {}
        self._pending_y_extents: dict[DataKey, _DrawnYExtents] = {}
        self._presenters: weakref.WeakSet[PresenterBase] = weakref.WeakSet()
        self.layout_params = layout_params or LayoutParams()
        aspect_params = aspect_params or PlotAspect()

        # All non-free aspect types are enforced by sizing opts plus a JS hook
        # (see frame_aspect.py) that adjusts the Bokeh figure dimensions.
        # HoloViews' own aspect/data_aspect opts are not set — they conflict
        # with responsive mode in Panel containers (upstream bug). The opts are
        # declared per leaf element type so they land on every figure the
        # plotter produces, whether the datasets are overlaid (one shared
        # figure, leaf sizing opts propagate to the OverlayPlot) or laid out
        # (one figure per sub-plot). Each layer carries its own aspect; on a
        # shared figure the first layer's hook attaches its callback (the
        # figure is tagged), later ones are no-ops.
        self._sizing_opts: dict[str, Any] = make_frame_aspect_opts(aspect_params)

    @staticmethod
    def _make_tick_opts(tick_params: TickParams | None) -> dict[str, Any]:
        """
        Create tick options from TickParams.

        Parameters
        ----------
        tick_params:
            Tick configuration parameters.

        Returns
        -------
        :
            Dictionary of tick options for HoloViews plots.
        """
        if tick_params is None:
            return {}
        opts: dict[str, Any] = {}
        if tick_params.custom_xticks:
            opts['xticks'] = tick_params.xticks
        if tick_params.custom_yticks:
            opts['yticks'] = tick_params.yticks
        return opts

    @staticmethod
    def _make_2d_base_opts(
        scale_opts: PlotScaleParams2d, tick_params: TickParams | None = None
    ) -> dict[str, Any]:
        """
        Create base options for 2D image plots.

        Parameters
        ----------
        scale_opts:
            Scaling options for axes and color.
        tick_params:
            Tick configuration parameters.

        Returns
        -------
        :
            Dictionary of base options for HoloViews image plots.
        """
        opts: dict[str, Any] = {
            'colorbar': True,
            'cmap': _VIRIDIS,
            'logx': scale_opts.x_scale == PlotScale.log,
            'logy': scale_opts.y_scale == PlotScale.log,
            'logz': scale_opts.color_scale == PlotScale.log,
        }
        if scale_opts.color_limits == ColorLimits.manual:
            opts['clim'] = (scale_opts.color_min, scale_opts.color_max)
        if tick_params is not None:
            if tick_params.custom_xticks:
                opts['xticks'] = tick_params.xticks
            if tick_params.custom_yticks:
                opts['yticks'] = tick_params.yticks
        return opts

    @staticmethod
    def _convert_bin_edges_to_midpoints(
        data: sc.DataArray, dim: str | None = None
    ) -> sc.DataArray:
        """
        Convert bin-edge coordinates to midpoints for curve plotting.

        Histograms with many narrow bins don't display well - the black outlines
        dominate. Converting to midpoint coordinates yields a Curve instead.

        Parameters
        ----------
        data:
            DataArray that may have bin-edge coordinates.
        dim:
            Dimension to convert. If None, uses the single dimension of 1D data.

        Returns
        -------
        :
            DataArray with midpoint coordinates if edges were present.
        """
        if dim is None:
            dim = data.dim
        if dim in data.coords and data.coords.is_edges(dim):
            return data.assign_coords({dim: sc.midpoints(data.coords[dim])})
        return data

    @staticmethod
    def _prepare_2d_image_data(data: sc.DataArray, use_log_scale: bool) -> sc.DataArray:
        """
        Convert to float64 and mask non-positive values for log scale.

        With logz=True we need to exclude zero values: The value bounds
        calculation should properly adjust the color limits. Since zeros can never
        be included we want to adjust to the lowest positive value.

        Masking values for display belongs here rather than in HoloViews. Its
        `nodata` plot option is inert -- ``reduction`` unregisters the compositor
        implementing it, and that registry is global, so it cannot be turned back
        on for a single plot. A frame masked here is computed once and shared by
        every session, instead of being re-derived per session on every render.

        Parameters
        ----------
        data:
            Input data array.
        use_log_scale:
            Whether to apply log scale masking.

        Returns
        -------
        :
            Prepared data array with appropriate dtype and masking.
        """
        plot_data = data.to(dtype='float64')
        if use_log_scale:
            plot_data = plot_data.assign(
                sc.where(
                    plot_data.data <= sc.scalar(0.0, unit=plot_data.unit),
                    sc.scalar(np.nan, unit=plot_data.unit, dtype=plot_data.dtype),
                    plot_data.data,
                )
            )
        return plot_data

    @staticmethod
    def _get_log_scale_clim(data: sc.DataArray) -> tuple[float, float] | None:
        """
        Return fallback clim for log scale when HoloViews cannot pick bounds.

        HoloViews' LogColorMapper fails when color_mapper.low is None (which
        happens when all data is NaN). This provides explicit bounds to avoid
        the "TypeError: '>' not supported between instances of 'NoneType' and 'int'"
        error in _draw_colorbar. Scipp's nanmin/nanmax return +inf/-inf rather
        than NaN for all-NaN input, so the all-NaN case surfaces as vmax < vmin.

        Uniform data (``vmax == vmin``) is a second degenerate case. HoloViews
        does handle it, but via an *additive* fallback (value +/- 1) that yields
        a non-positive lower bound for small constants (e.g. 0.5 -> -0.5), which
        is invalid on a log scale. A multiplicative bracket around the constant
        stays positive. Log-scale masking has already replaced non-positive
        values with NaN, so a non-NaN constant is guaranteed positive.

        Parameters
        ----------
        data:
            Data array (after log scale masking, may contain NaN).

        Returns
        -------
        :
            Tuple of (low, high) bounds, or None if HoloViews can pick sensible
            bounds itself (data has a range of valid positive values).
        """
        vmin = float(data.data.nanmin().value)
        vmax = float(data.data.nanmax().value)
        if vmax < vmin:
            # All NaN: LogColorMapper cannot handle None bounds.
            return (1.0, 10.0)
        if vmax == vmin:
            # Uniform positive data: bracket the constant value.
            return (vmin * 0.9, vmax * 1.1)
        return None

    def compute(
        self,
        data: dict[str, dict[DataKey, sc.DataArray]],
        *,
        title_resolver: TitleResolver | None = None,
        **kwargs,
    ) -> None:
        """
        Compute plot elements from input data and cache the result.

        This is Stage 1 of the two-stage plotter architecture. It transforms
        input data into HoloViews elements, caches the result, and marks all
        registered presenters as dirty.

        Parameters
        ----------
        data:
            Role-grouped data. Standard plotters consume the ``primary`` role.
        title_resolver:
            Resolves source/output names to display titles. If None, raw names
            are used.
        **kwargs:
            Additional keyword arguments passed to plot().
        """
        data = data.get(PRIMARY, {})

        self._pending_range_targets = {}
        self._pending_y_extents = {}
        resolver = title_resolver or TitleResolver()
        try:
            result = self._build_result(self._normalize(data), resolver, **kwargs)
        except Exception as e:
            self._pending_range_targets = {}
            self._pending_y_extents = {}
            result = self._error_placeholder(f"Error: {e}")

        # Outside the try so a render failure still stamps the bounds of the
        # data that was received.
        self._refresh_time_bounds(data)
        self._publish_range_targets(
            self._pending_range_targets, self._pending_y_extents
        )
        self._set_cached_state(result.opts(*self._frame_opts))

    def _refresh_time_bounds(self, data: dict[DataKey, sc.DataArray]) -> None:
        """Set :attr:`time_bounds` from the primary-role data of a frame.

        Time bounds drive the cell titlebar's freshness indicator; they are kept
        off the plot title to avoid minting an OptionTree entry per tick. A
        subclass that skips :meth:`compute` for some data must still call this
        with it, or the cell's freshness indicator ages while data arrives.
        """
        self._time_bounds = _compute_time_bounds(data)

    def _value_unit(self, da: sc.DataArray) -> str | None:
        """Unit label of the plotted values of normalized data ``da``.

        scipp has no unit for a detector pixel, and prints counts per spectral unit
        in a hard-to-read form, so these normalizations show only in this label:
        ``pixel``, ``mm²`` and the spectral unit go after the numerator, e.g.
        counts/pixel, counts/µs or counts/pixel/Å/s.
        """
        if da.unit is None:
            return None
        divisors = []
        if self._normalize_per_detector_pixel:
            divisors.append('pixel')
        if self._normalize_per_unit_area:
            divisors.append('mm²')
        if self._normalize_per_spectral_unit:
            divisors.append(str(_spectral_unit(da)))
        numerator, slash, denominator = _unit_label(da.unit).partition('/')
        return '/'.join([numerator, *divisors]) + slash + denominator

    def _normalize(
        self, data: dict[DataKey, sc.DataArray]
    ) -> dict[DataKey, sc.DataArray]:
        """Apply the configured normalizations.

        Per detector pixel, per unit area and per spectral unit divide by
        magnitudes and keep the unit ``counts``, which rate normalization requires.
        """
        if self._normalize_per_detector_pixel:
            data = {
                key: _normalize_per_roi_size(da, per_area=False)
                for key, da in data.items()
            }
        if self._normalize_per_unit_area:
            data = {
                key: _normalize_per_roi_size(da, per_area=True)
                for key, da in data.items()
            }
        if self._normalize_per_spectral_unit:
            data = {key: _normalize_per_spectral_unit(da) for key, da in data.items()}
        if self._normalize_to_rate:
            data = {key: _normalize_to_rate(da) for key, da in data.items()}
        return data

    def _build_result(
        self,
        data: dict[DataKey, sc.DataArray],
        resolver: TitleResolver,
        **kwargs,
    ) -> hv.Element:
        """Map each dataset through :meth:`plot` and combine into one element.

        Override to fold all datasets into a single element instead (e.g. a
        table), where per-dataset overlay/layout composition does not apply.

        Parameters
        ----------
        data:
            Primary-role data, already normalized if configured.
        resolver:
            Resolves source/output names to display titles.
        **kwargs:
            Additional keyword arguments passed to :meth:`plot`.

        Returns
        -------
        :
            A single HoloViews element (Overlay or Layout) for the cached state.
        """
        plots: list[hv.Element] = []
        for plot_index, (data_key, da) in enumerate(data.items()):
            label = resolver.get_legend_label(
                data_key.source_name, data_key.output_name
            )
            output_display_name = resolver.get_axis_label(data_key.output_name)
            source_display_name = resolver.source(data_key.source_name)
            plot_element = self.plot(
                da,
                data_key,
                label=label,
                source_display_name=source_display_name,
                output_display_name=output_display_name,
                dim_label=resolver.dim,
                plot_index=plot_index,
                **kwargs,
            )
            plots.append(plot_element)

        if len(plots) == 0:
            # Carries the sizing opts, aspect hook included: the hook attaches to
            # the figure the first frame creates, and the browser wires up only
            # the callbacks that figure arrives with. A cell built before its data
            # arrives would otherwise never letterbox (#1297).
            plots = [
                hv.Text(0.5, 0.5, 'No data').opts(
                    text_align='center',
                    text_baseline='middle',
                    **self._sizing_opts,
                )
            ]

        return self._combine(plots)

    def _error_placeholder(self, message: str) -> hv.Element:
        """Stand-in frame for a failed render.

        Must share the container type of the plotter's data frames: the
        session's DynamicMap holds one type per plotter, and a mismatched
        frame wedges it permanently (#1193). Plotters whose
        :meth:`_build_result` emits a different frame type override this to
        match. It also carries the sizing opts, for the reason the no-data
        placeholder in :meth:`_build_result` does.
        """
        return self._combine(
            [
                hv.Text(0.5, 0.5, message).opts(
                    text_align='center',
                    text_baseline='middle',
                    **self._sizing_opts,
                )
            ]
        )

    def _combine(self, plots: list[hv.Element]) -> hv.Overlay | hv.Layout:
        """Combine elements into the container type every frame must share."""
        if self.layout_params.combine_mode == 'overlay':
            return hv.Overlay(plots)
        # Always a Layout in layout mode, even for a single dataset, so that
        # "produces a Layout" is a config-time property (mode only, not the
        # runtime source count). Cells use this to forbid non-overlayable
        # layers from sharing a cell.
        return hv.Layout(plots).cols(self.layout_params.layout_columns)

    def create_presenter(self, *, owner: Plotter | None = None) -> PresenterBase:
        """
        Create a presenter for this plotter.

        Stage 2 of the two-stage architecture. Returns a fresh presenter
        instance that can be used to create session-bound DynamicMaps.
        The presenter is registered with this plotter and will be marked
        dirty when compute() produces new state.

        Override this method in subclasses that need custom presenters
        (e.g., ROI plotters with edit streams).

        Parameters
        ----------
        owner:
            Optional "logical owner" for identity checks. Used when a plotter
            delegates presenter creation to an inner renderer. Defaults to self.

        Returns
        -------
        :
            A presenter instance for this plotter.
        """
        presenter = DefaultPresenter(self, owner=owner)
        self._presenters.add(presenter)
        return presenter

    def _set_cached_state(self, state: Any) -> None:
        """Store computed state and mark all presenters dirty."""
        self._cached_state = state
        self.mark_presenters_dirty()

    def mark_presenters_dirty(self) -> None:
        """Mark all registered presenters as having pending updates."""
        # Convert to list to avoid RuntimeError if WeakSet is modified during iteration
        # (e.g., by garbage collector removing dead references)
        for presenter in list(self._presenters):
            presenter._mark_dirty()

    def get_cached_state(self) -> Any | None:
        """Get the last computed state, or None if not yet computed."""
        return self._cached_state

    @property
    def time_bounds(self) -> TimeBounds | None:
        """Time bounds of the most recently computed data, or None if absent.

        The freshness pill must describe exactly the extract currently
        displayed, so its bounds are derived from the payload ``update()``
        consumed rather than by a parallel subscriber — which could observe an
        update the plot does not yet show, and would need a duplicate of the
        subscription's extractor configuration to see the same bounds. The
        plotter caches them for the same reason it caches the render: it is
        the one shared point the per-session titlebar polls can pull from.
        """
        return self._time_bounds

    def has_cached_state(self) -> bool:
        """Check if state has been computed."""
        return self._cached_state is not None

    def layout_shape(self) -> tuple[type, ...] | None:
        """:func:`layout_shape` of the cached state."""
        return layout_shape(self.get_cached_state())

    def _publish_range_targets(
        self,
        targets: dict[DataKey, RangeTargets],
        y_extents: dict[DataKey, _DrawnYExtents] | None = None,
    ) -> None:
        """Make ``targets`` and ``y_extents`` the ones the autoscale reads.

        One assignment, never mutated afterwards: ``compute()`` runs on the
        ingestion thread while the cell's autoscale controller reads the targets
        on the IOLoop, and a half-published state would read as a change in the
        data extent.
        """
        self._range_targets = (targets, y_extents or {})

    def get_range_targets(
        self, data_key: DataKey, *, x_window: tuple[float, float] | None = None
    ) -> RangeTargets | None:
        """Per-axis ``(lo, hi)`` targets computed at the last ``compute()``.

        Returns ``None`` when no targets have been computed for ``data_key``
        (e.g. for plotters whose ``AUTOSCALE_AXES`` is empty, or before the
        first ``compute()`` call). See :meth:`iter_range_targets` for
        ``x_window``.
        """
        targets, y_extents = self._range_targets
        if (key_targets := targets.get(data_key)) is None:
            return None
        return _fit_y_to_window(key_targets, y_extents.get(data_key), x_window)

    def iter_range_targets(
        self, *, x_window: tuple[float, float] | None = None
    ) -> Iterator[tuple[DataKey, RangeTargets]]:
        """Iterate ``(data_key, targets)`` pairs computed at the last ``compute()``.

        Empty when no ``compute()`` has happened yet or when the plotter's
        ``AUTOSCALE_AXES`` is empty.

        With ``x_window`` and :attr:`FITS_Y_TO_VISIBLE_X`, the ``y`` target is
        fitted to the values within the window, and left out when none is.
        """
        targets, y_extents = self._range_targets
        for key, key_targets in targets.items():
            yield key, _fit_y_to_window(key_targets, y_extents.get(key), x_window)

    def style_opts(self) -> list[hv.Options]:
        """Static HoloViews opts, declared once and applied to each computed frame.

        Declaring them here keeps the per-tick build free of styling decisions:
        :meth:`compute` applies this list to the finished frame in a single call,
        so options are never re-assembled per element. Applying them once per
        frame on the shared compute path also keeps them off the per-session
        render path, where HoloViews would re-apply them per frame per session
        (see :meth:`DefaultPresenter.present`). Subclasses extend this with opts
        for their leaf element types; the base provides the container-level opts.

        The frame and its opts are shared by every session, so they must not hold
        Bokeh model instances: Bokeh lets a model belong to only one document, and
        the second session to render the frame would fail. Create such models
        inside a hook body, which runs for each session's plot.

        Called once per plotter (see :attr:`_frame_opts`), so the result must
        depend only on state set in the constructor.
        """
        # title='' stops Bokeh promoting a single overlaid element's label to the
        # plot title when there is no legend to carry it.
        return [
            hv.opts.Overlay(
                shared_axes=True,
                title='',
                **legend_overlay_opts(self._legend_position),
            ),
            hv.opts.Layout(shared_axes=False),
        ]

    @property
    def applies_ranges(self) -> bool:
        """Whether HoloViews must compute this layer's axis bounds from its data.

        False lets :attr:`_frame_opts` hand HoloViews ``apply_ranges=False``,
        which skips computing bounds, deriving extents and writing the Bokeh
        ranges on every frame -- a third of a 1D layer's repaint. That work is
        per element, so it is not a fixed cost per layer: it grows both with the
        elements a layer draws (a multi-source selection overlays one per
        source) and with the number of layers sharing the cell's figure, whose
        range updates are fused (see ``widgets/cell.py``). It is safe in two
        cases, and this property is the single place that decides:

        - the cell's :class:`~.cell_autoscale.CellAutoscaleController` writes
          both numeric axes itself on every render, i.e. ``AUTOSCALE_AXES``
          covers x and y (see :attr:`autoscale_axes` for the per-instance
          narrowing) *and* the layer renders into one figure whose handles the
          controller can reach -- a layout-mode plotter draws one figure per
          element, which is also what makes it non-overlayable, and
          ``RangeHandles`` writes through a single figure's ``x_range`` /
          ``y_range``, so nothing would set the bounds;
        - the layer is an annotation drawn in another layer's coordinate space
          and so never determines the bounds (:attr:`IS_ANNOTATION`), which is
          what HoloViews does for its own annotation plotters.

        A plotter owning a figure whose axes nobody writes -- ``BarsPlotter``,
        ``TablePlotter``, ``SlicerPlotter`` (which autoscales only the color
        axis) -- keeps HoloViews' computation, so the default is the safe one:
        a new plotter misses the saving rather than rendering on empty bounds.
        """
        writes_both_axes = {'x', 'y'} <= self.autoscale_axes and self.is_overlayable
        return not (self.IS_ANNOTATION or writes_both_axes)

    @functools.cached_property
    def _frame_opts(self) -> list[hv.Options]:
        """:meth:`style_opts`, plus the range opt-out where it applies.

        Built once per plotter, since :meth:`style_opts` depends only on the
        constructor arguments. Rebuilding them on every compute would cost about
        a fifth of an image layer's compute.

        The opt-out goes on the leaf element opts only. Ranges are a property of
        the elements, so opting the container out measures the same as not doing
        it, and ``LayoutPlot`` has no ``apply_ranges`` parameter at all -- adding
        it there raises.
        """
        opts = self.style_opts()
        if self.applies_ranges:
            return opts
        return [
            opt(apply_ranges=False) if _is_element_opt(opt) else opt for opt in opts
        ]

    def plot(
        self, data: sc.DataArray, data_key: DataKey, *, label: str = '', **kwargs
    ) -> Any:
        """Create a plot from the given data.

        Override this method for plotters that use the default compute() flow.
        Plotters that override compute() entirely don't need to implement this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement plot() or override compute()"
        )


_LINE1D_BASE_METHOD: dict[str, str] = {
    'line': 'curve',
    'points': 'scatter',
    'histogram': 'histogram',
}
_LINE1D_ERROR_METHOD: dict[str, str] = {
    'bars': 'error_bars',
    'band': 'spread',
}
# HoloViews element each mode renders as, for sourcing axis padding.
_LINE1D_ELEMENT: dict[str, type] = {
    'line': hv.Curve,
    'points': hv.Scatter,
    'histogram': hv.Histogram,
}
_LINE1D_HISTOGRAM_FALLBACK = 'line'
# Every leaf element type a 1-D line plot may render (base modes plus error
# displays), for declaring style opts once on the DynamicMap.
_LINE1D_LEAF_ELEMENTS: tuple[type, ...] = (
    hv.Curve,
    hv.Scatter,
    hv.Histogram,
    hv.ErrorBars,
    hv.Spread,
)
# Element types that get a hover tool. Error elements (ErrorBars, Spread) are
# deliberately excluded: Bokeh cannot attach a HoverTool to the Whisker glyph
# (it raises during rendering), and the whisker/band values merely duplicate the
# line they annotate.
_HOVER_ELEMENTS_1D: tuple[type, ...] = (hv.Curve, hv.Scatter, hv.Histogram)
_HOVER_ELEMENTS_2D: tuple[type, ...] = (hv.Image, hv.QuadMesh)


def _color_endcaps_like_whisker(plot: Any, element: hv.Element) -> None:
    """Hook giving the ``ErrorBars`` endcaps the color of the Whisker body.

    HoloViews maps ``color`` to the Whisker body line only; its endcaps are
    separate ``TeeHead`` models whose ``line_color`` otherwise stays black.
    ``TeeHead`` instances cannot be passed as ``upper_head``/``lower_head`` opts
    (see :meth:`Plotter.style_opts`), so the hook edits the heads of the Whisker
    built for the rendering session.
    """
    whisker = plot.handles['glyph']
    whisker.upper_head.line_color = whisker.line_color
    whisker.lower_head.line_color = whisker.line_color


def _line1d_style_opts(
    base_opts: dict[str, Any], sizing_opts: dict[str, Any]
) -> list[hv.Options]:
    """Leaf-element opts of the 1-D line plotters.

    HoloViews merges opts for the same element type key by key, and ``hooks`` is
    a single key holding a list. The ``ErrorBars`` entry therefore repeats the
    sizing hooks next to the endcap hook, and must come after the generic leaf
    entry, whose ``hooks`` would otherwise replace it. ``Spread`` (a subclass of
    ``ErrorBars``) is styled under its own name and draws a band without
    endcaps, so the endcap hook does not reach it.

    The timeseries plotters draw these elements on a datetime x-axis, which
    :func:`facility_time_hook` labels in the facility timezone.
    """
    hooks = [*sizing_opts.get('hooks', ()), facility_time_hook]
    return [
        *_typed_opts(
            _LINE1D_LEAF_ELEMENTS, **base_opts, **{**sizing_opts, 'hooks': hooks}
        ),
        hv.opts.ErrorBars(hooks=[*hooks, _color_endcaps_like_whisker]),
        *_typed_opts(_HOVER_ELEMENTS_1D, tools=['hover']),
    ]


#: Largest number of entries drawn per source, one curve, bar or row each.
#: Measured with 100-1000 points per curve, one update of N curves takes 0.3-0.6 s
#: to compute and 0.5-1.6 s to build in Bokeh for N=50, and 0.8-2.2 s and 1.3-3.7 s
#: for N=100. 100 curves thus exceed the 1 s update period and freeze the
#: dashboard. HoloViews also fails outright at 1000 bars (recursion limit).
MAX_ENTRIES = 50


def check_entry_limit(dim: str, size: int) -> None:
    """Raise if ``size`` entries along ``dim`` exceed :data:`MAX_ENTRIES`."""
    if size > MAX_ENTRIES:
        raise ValueError(
            f"{size} entries along '{dim}'; at most {MAX_ENTRIES} can be drawn."
        )


def entry_coord_values(da: sc.DataArray, dim: str) -> np.ndarray:
    """Values labeling the entries of ``da`` along ``dim``, one per entry.

    These are the values of the coord of ``dim``, its midpoints if it holds bin
    edges, or the indices ``0..n-1`` if there is no such coord.
    """
    if dim not in da.coords:
        return np.arange(da.sizes[dim])
    coord = da.coords[dim]
    if da.coords.is_edges(dim, dim):
        if da.sizes[dim] == 0:
            # sc.midpoints requires at least two edges.
            return coord.values[:0]
        coord = sc.midpoints(coord, dim=dim)
    return coord.values


def _entry_colors(coord_values: np.ndarray, colors: Sequence[str]) -> list[str]:
    """Color per entry: by integer coord value, else by position.

    Integer coords (e.g. ROI indices) give each entry a stable color even when
    the set of entries changes between updates. For non-integer coords (e.g.
    distances in metres) ``int()`` would collapse nearby values onto the same
    color, so the position is used instead.
    """
    by_value = np.issubdtype(coord_values.dtype, np.integer)
    return [
        colors[(int(v) if by_value else i) % len(colors)]
        for i, v in enumerate(coord_values)
    ]


def _with_index_edges(data: sc.DataArray, dim: str) -> sc.DataArray:
    """Give ``dim`` bin edges centred on the indices ``0..n-1`` if it has no coord.

    Edges make histogram mode available and give the autoscaler an x-extent.
    The other modes reduce them to midpoints, i.e., to the indices themselves.
    """
    if dim in data.coords:
        return data
    return data.assign_coords({dim: sc.arange(dim, -0.5, data.sizes[dim], unit=None)})


def _resolve_line1d_mode(
    mode: str, data: sc.DataArray, dim: str | None = None
) -> tuple[str, sc.DataArray]:
    """Return (actual_mode, data) with bin edges converted to midpoints if needed.

    When mode is 'histogram' but the data has no bin-edge coordinate on ``dim``,
    falls back to 'line'. When mode is not 'histogram', bin edges are always
    converted to midpoints.
    """
    if dim is None:
        dim = data.dim
    has_edges = dim in data.coords and data.coords.is_edges(dim)
    if mode == 'histogram' and has_edges:
        return 'histogram', data
    actual_mode = mode if mode != 'histogram' else _LINE1D_HISTOGRAM_FALLBACK
    if has_edges:
        data = data.assign_coords({dim: sc.midpoints(data.coords[dim])})
    return actual_mode, data


def _line1d_range_targets(
    data: sc.DataArray,
    plot_data: sc.DataArray,
    mode: str,
    *,
    logx: bool,
    logy: bool,
    errors: str,
) -> tuple[RangeTargets, _DrawnYExtents]:
    """Range targets and :class:`_DrawnYExtents` of 1-D line data along its last dim.

    ``data`` carries the bin edges given by :func:`_with_index_edges`, which set
    the x target; ``plot_data`` is ``data`` as drawn in ``mode`` (see
    :func:`_resolve_line1d_mode`), which sets the y-extents.
    """
    xpad, ypad, _ = _hv_axis_padding(_LINE1D_ELEMENT[mode])
    dim = data.dims[-1]
    targets: RangeTargets = {}
    coord = data.coords[dim]
    coord_extent = _finite_min_max(coord.values, log=logx)
    if coord_extent is not None:
        targets['x'] = _pad_range(
            *coord_extent,
            pad=xpad,
            log=logx,
            datetime=coord.dtype == sc.DType.datetime64,
        )
    y_extents = _DrawnYExtents.from_data(
        plot_data, dim, mode, show_errors=errors != 'none', pad=ypad, log=logy
    )
    if (y_target := y_extents.target()) is not None:
        targets['y'] = y_target
    return targets, y_extents


class LinePlotter(Plotter):
    """Plotter for 1D plots from scipp DataArrays.

    Supports line, scatter, and histogram rendering modes with optional
    error display (bars, band, or none).
    """

    AUTOSCALE_AXES: ClassVar[frozenset[Axis]] = frozenset({'x', 'y'})
    FITS_Y_TO_VISIBLE_X: ClassVar[bool] = True

    def __init__(
        self,
        scale_opts: PlotScaleParams,
        tick_params: TickParams | None = None,
        *,
        mode: str = 'line',
        errors: str = 'bars',
        downsampling: TimeseriesDownsamplingParams | None = None,
        **kwargs: Any,
    ):
        """
        Initialize the line plotter.

        Parameters
        ----------
        scale_opts:
            Scaling options for axes.
        tick_params:
            Tick configuration parameters.
        mode:
            Rendering mode: 'line', 'points', or 'histogram'.
        errors:
            Error display mode: 'bars', 'band', or 'none'.
        downsampling:
            Time-based downsampling and update throttling of a timeseries, or
            None to draw every update in full.
        **kwargs:
            Additional keyword arguments passed to the base class.
        """
        super().__init__(**kwargs)
        self._mode = mode
        self._errors = errors
        self._logx = scale_opts.x_scale == PlotScale.log
        self._logy = scale_opts.y_scale == PlotScale.log
        self._colors = hv.Cycle.default_cycles["default_colors"]
        self._base_opts: dict[str, Any] = {
            'logx': self._logx,
            'logy': self._logy,
            **self._make_tick_opts(tick_params),
        }
        self._downsampling = downsampling
        self._last_compute_data_time_ns: int | None = None

    @classmethod
    def from_display_params(
        cls,
        params: PlotDisplayParams1d,
        *,
        normalize_to_rate: bool = False,
        **kwargs: Any,
    ) -> Self:
        """Create LinePlotter from display parameters.

        ``kwargs`` are passed on to the constructor.
        """
        return cls(
            layout_params=params.layout,
            legend_position=params.legend.position,
            aspect_params=params.plot_aspect,
            scale_opts=params.plot_scale,
            tick_params=params.ticks,
            mode=params.line.mode,
            errors=params.line.errors,
            normalize_to_rate=normalize_to_rate,
            **kwargs,
        )

    @classmethod
    def from_params(cls, params: PlotParams1d, **kwargs: Any) -> Self:
        """Create LinePlotter from PlotParams1d; ``kwargs`` go to the constructor."""
        return cls.from_display_params(
            params,
            normalize_per_detector_pixel=params.normalization.per_detector_pixel,
            normalize_per_unit_area=params.normalization.per_unit_area,
            normalize_per_spectral_unit=params.normalization.per_spectral_unit,
            normalize_to_rate=params.normalization.per_second,
            **kwargs,
        )

    @classmethod
    def from_timeseries_params(
        cls, params: PlotParamsTimeseries, **kwargs: Any
    ) -> Self:
        """Create LinePlotter for the timeseries plotter, with downsampling on.

        The x-axis is always datetime, so only the y-axis scale is configurable
        (see ``TimeseriesScaleParams``); x is fixed to linear.

        Downsampling and update throttling live at the plotter rather than at
        the extractor: the subscription still pulls the full-history, and
        per-plot config can change without re-subscribing.

        ``kwargs`` are passed on to the constructor.
        """
        return cls(
            layout_params=params.layout,
            legend_position=params.legend.position,
            aspect_params=params.plot_aspect,
            scale_opts=PlotScaleParams(y_scale=params.plot_scale.y_scale),
            tick_params=params.ticks,
            mode=params.line.mode,
            errors=params.line.errors,
            downsampling=params.downsampling,
            **kwargs,
        )

    def compute(
        self,
        data: dict[str, dict[DataKey, sc.DataArray]],
        *,
        title_resolver: TitleResolver | None = None,
        **kwargs,
    ) -> None:
        """Compute plot state, with timeseries throttling and downsampling.

        For non-timeseries instances (``_downsampling is None``) this just
        delegates to ``Plotter.compute``.

        For timeseries instances the call short-circuits when the new data's
        latest timestamp is less than ``fine_period_seconds`` past the timestamp
        seen at the last compute that actually ran. Returning early skips
        ``_set_cached_state``, which leaves presenters non-dirty and prevents
        the downstream ``pipe.send`` / Bokeh patch / WebSocket flush /
        browser repaint. When the call does proceed, every primary DataArray
        is reduced via ``downsample_timeseries`` before delegating to the
        standard plot path.
        """
        if self._downsampling is None:
            super().compute(data, title_resolver=title_resolver, **kwargs)
            return
        primary = data.get(PRIMARY, {})
        latest_ns = _latest_time_ns(primary)
        if self._should_skip_for_throttle(latest_ns):
            return
        downsampled = {
            key: downsample_timeseries(
                da,
                fine_period_seconds=self._downsampling.fine_period_seconds,
                recent_seconds=self._downsampling.recent_seconds,
                coarse_period_seconds=self._downsampling.coarse_period_seconds,
            )
            for key, da in primary.items()
        }
        data_for_super = {**data, PRIMARY: downsampled}
        super().compute(data_for_super, title_resolver=title_resolver, **kwargs)
        if latest_ns is not None:
            self._last_compute_data_time_ns = latest_ns

    def _should_skip_for_throttle(self, latest_ns: int | None) -> bool:
        if (
            latest_ns is None
            or self._last_compute_data_time_ns is None
            or self._downsampling is None
        ):
            return False
        period_ns = int(self._downsampling.fine_period_seconds * 1e9)
        return (latest_ns - self._last_compute_data_time_ns) < period_ns

    def plot(
        self,
        data: sc.DataArray,
        data_key: DataKey,
        *,
        label: str = '',
        output_display_name: str = '',
        dim_label: Callable[[str], str] | None = None,
        plot_index: int = 0,
        **kwargs,
    ) -> hv.Element | hv.Overlay:
        """Create a 1D plot from a scipp DataArray."""
        data = _with_index_edges(data, data.dim)
        mode, da = _resolve_line1d_mode(self._mode, data)
        targets, self._pending_y_extents[data_key] = _line1d_range_targets(
            data, da, mode, logx=self._logx, logy=self._logy, errors=self._errors
        )
        if targets:
            self._pending_range_targets[data_key] = targets
        converter = HvConverter1d(
            da,
            value_label=output_display_name,
            dim_label=dim_label,
            unit=self._value_unit(da),
        )
        base_method = getattr(converter, _LINE1D_BASE_METHOD[mode])
        base = base_method(label=label)

        if da.variances is not None and self._errors != 'none':
            # An error element must be colored explicitly to match its line; this
            # picks a distinct cycle color per source but forfeits HoloViews'
            # cross-overlay auto-cycling. Error-free lines keep no explicit color
            # so auto-cycling still distinguishes sources across independently
            # overlaid layers.
            color = self._colors[plot_index % len(self._colors)]
            base = base.opts(color=color)
            if mode == 'histogram':
                # Error elements need midpoint coords (N values, not N+1 edges)
                converter = HvConverter1d(
                    da.assign_coords({da.dim: sc.midpoints(da.coords[da.dim])}),
                    value_label=output_display_name,
                    dim_label=dim_label,
                    unit=self._value_unit(da),
                )
            error_method = getattr(converter, _LINE1D_ERROR_METHOD[self._errors])
            error = error_method(label=label).opts(color=color)
            return base * error

        return base

    def style_opts(self) -> list[hv.Options]:
        return [
            *_line1d_style_opts(self._base_opts, self._sizing_opts),
            *super().style_opts(),
        ]


class ImagePlotter(Plotter):
    """Plotter for 2D images from scipp DataArrays."""

    AUTOSCALE_AXES: ClassVar[frozenset[Axis]] = frozenset({'x', 'y', 'c'})

    def __init__(
        self,
        scale_opts: PlotScaleParams2d,
        tick_params: TickParams | None = None,
        **kwargs,
    ):
        """
        Initialize the image plotter.

        Parameters
        ----------
        scale_opts:
            Scaling options for axes and color.
        tick_params:
            Tick configuration parameters.
        **kwargs:
            Additional keyword arguments passed to the base class.
        """
        super().__init__(**kwargs)
        self._scale_opts = scale_opts
        self._base_opts = self._make_2d_base_opts(scale_opts, tick_params)
        if scale_opts.color_limits == ColorLimits.manual:
            self._autoscale_axes_override = self.AUTOSCALE_AXES - {'c'}

    @classmethod
    def from_display_params(cls, params: PlotDisplayParams2d, **kwargs: Any) -> Self:
        """Create ImagePlotter from display parameters.

        ``kwargs`` are passed on to the constructor.
        """
        return cls(
            layout_params=params.layout,
            aspect_params=params.plot_aspect,
            scale_opts=params.plot_scale,
            tick_params=params.ticks,
            **kwargs,
        )

    @classmethod
    def from_params(cls, params: PlotParams2d) -> Self:
        """Create ImagePlotter from PlotParams2d."""
        return cls.from_display_params(
            params,
            normalize_per_spectral_unit=params.normalization.per_spectral_unit,
            normalize_to_rate=params.normalization.per_second,
        )

    def _compute_image_range_targets(
        self,
        element: hv.Element,
        plot_data: sc.DataArray,
        use_log_scale: bool,
    ) -> RangeTargets:
        """Per-axis ``(lo, hi)`` targets for the rendered 2-D image element.

        ``x``/``y`` extents are read from ``element.range`` so they match the
        bounds HoloViews actually renders -- half-pixel extension for
        midpoint coords, exact edge values for bin edges -- without
        duplicating that logic here. ``c`` extent is derived from the data
        because HoloViews does not expose a NaN-filtered or log-filtered
        value range.
        """
        xpad, ypad, cpad = _hv_axis_padding(hv.Image)
        targets: RangeTargets = {}
        if plot_data.ndim == 2:
            logx = self._scale_opts.x_scale == PlotScale.log
            logy = self._scale_opts.y_scale == PlotScale.log
            if x_extent := _bounds_for_log(element.range(0), log=logx):
                targets['x'] = _pad_range(*x_extent, pad=xpad, log=logx)
            if y_extent := _bounds_for_log(element.range(1), log=logy):
                targets['y'] = _pad_range(*y_extent, pad=ypad, log=logy)
        extent = _color_range(plot_data.values, self._scale_opts)
        if extent is not None:
            targets['c'] = _pad_range(*extent, pad=cpad, log=use_log_scale)
        return targets

    def plot(
        self,
        data: sc.DataArray,
        data_key: DataKey,
        *,
        label: str = '',
        output_display_name: str = '',
        dim_label: Callable[[str], str] | None = None,
        **kwargs,
    ) -> hv.Image:
        """Create a 2D plot from a scipp DataArray."""
        # Prepare data with appropriate dtype and log scale masking
        use_log_scale = self._scale_opts.color_scale == PlotScale.log
        plot_data = self._prepare_2d_image_data(data, use_log_scale)
        if output_display_name:
            plot_data.name = output_display_name

        # We are using the masked data here since Holoviews (at least with the Bokeh
        # backend) show values below the color limits with the same color as the lowest
        # value in the colormap, which is not what we want for, e.g., zeros on a log
        # scale plot. The nan values will be shown as transparent.
        histogram = to_holoviews(
            plot_data, label=label, dim_label=dim_label, unit=self._value_unit(data)
        )

        targets = self._compute_image_range_targets(histogram, plot_data, use_log_scale)
        if targets:
            self._pending_range_targets[data_key] = targets

        # base_opts are declared once in style_opts(); only the data-dependent clim
        # guard (log scale with all-NaN data) must be set per element here.
        if use_log_scale and (clim := self._get_log_scale_clim(plot_data)) is not None:
            histogram = histogram.opts(clim=clim)
        # ``hooks`` is a single option, and style opts are applied after plot():
        # the sizing hooks would replace each element's hover hook, so plot()
        # declares them next to it instead.
        hooks = list(self._sizing_opts.get('hooks', ()))
        if (spec := index_axis_hover_spec(histogram, plot_data)) is not None:
            hooks.append(make_hover_hook(*spec))
        return histogram.opts(hooks=hooks) if hooks else histogram

    def _image_opts(self) -> dict[str, Any]:
        """Opts that :meth:`style_opts` declares on every Image/QuadMesh element."""
        return {
            k: v
            for k, v in {**self._base_opts, **self._sizing_opts}.items()
            if k != 'hooks'
        }

    def style_opts(self) -> list[hv.Options]:
        return [
            *_typed_opts(_HOVER_ELEMENTS_2D, **self._image_opts(), tools=['hover']),
            *super().style_opts(),
        ]


class BarsPlotter(Plotter):
    """Plotter for bar charts of 0D scalar data or 1D data, one bar per entry.

    1D data gives one bar per entry along its dimension, grouped by source and
    colored like the curves of :class:`Overlay1DPlotter`. Entries are labeled by
    their coord value, or by the bin midpoint for a bin-edge coord. All datasets
    of a layer must have the same rank: 0D and 1D bars cannot share a
    categorical axis.
    """

    AUTOSCALE_AXES: ClassVar[frozenset[Axis]] = frozenset()

    def __init__(
        self,
        *,
        horizontal: bool = False,
        **kwargs: Any,
    ):
        """
        Initialize the bars plotter.

        Parameters
        ----------
        horizontal:
            If True, bars are horizontal; if False, bars are vertical.
        **kwargs:
            Additional keyword arguments passed to the base class.
        """
        super().__init__(**kwargs)
        self._horizontal = horizontal
        self._colors = hv.Cycle.default_cycles["default_colors"]
        self._bars_opts: dict[str, Any] = {
            'invert_axes': horizontal,
            'show_legend': False,
            # Pan/zoom/reset are meaningless for a categorical bar chart and the
            # hidden toolbar makes reset unreachable; drop them and keep only an
            # always-active hover so values can be read off each bar.
            'default_tools': [],
            'tools': ['hover'],
            'toolbar': None,
            'yrotation' if horizontal else 'xrotation': 45 if horizontal else 25,
        }

    @classmethod
    def from_params(cls, params: PlotParamsBars):
        """Create BarsPlotter from PlotParamsBars."""
        return cls(
            horizontal=params.orientation.horizontal,
            layout_params=params.layout,
            aspect_params=params.plot_aspect,
            normalize_per_detector_pixel=params.normalization.per_detector_pixel,
            normalize_per_unit_area=params.normalization.per_unit_area,
            normalize_per_spectral_unit=params.normalization.per_spectral_unit,
            normalize_to_rate=params.normalization.per_second,
        )

    def _build_result(
        self,
        data: dict[DataKey, sc.DataArray],
        resolver: TitleResolver,
        **kwargs,
    ) -> hv.Element:
        """Draw overlaid 0D sources as one element, anything else per source.

        One element per source makes each source a subplot of the overlay, with
        its own glyph renderer, hover tool and range computation on every frame in
        every session. Overlaid 0D sources therefore share one element. 1D sources
        keep one element each: for a single element HoloViews draws every source
        with every entry, adding empty slots for entries a source does not have.
        A layout draws one figure per source, so it keeps one element per source.
        """
        # Bokeh validates the axis factors of 0D bars (source) and 1D bars
        # (source, entry) together and fails when rendering, so mixed ranks are
        # rejected here, where the failure becomes an error frame.
        ranks = sorted({da.ndim for da in data.values()})
        if len(ranks) > 1:
            raise ValueError(
                f"Cannot draw {' and '.join(f'{r}D' for r in ranks)} data as bars "
                "in one plot."
            )
        if ranks == [0] and self.layout_params.combine_mode == 'overlay':
            return self._combine([self._scalar_bars(data, resolver)])
        return super()._build_result(data, resolver, **kwargs)

    def _scalar_bars(
        self, data: dict[DataKey, sc.DataArray], resolver: TitleResolver
    ) -> hv.Bars:
        """One bar per source of 0D ``data``, colored by source index."""
        first_key, first = next(iter(data.items()))
        vdim = self._vdim(
            first, first_key, resolver.get_axis_label(first_key.output_name)
        )
        columns = (
            [resolver.source(key.source_name) or key.source_name for key in data],
            [float(da.value) for da in data.values()],
            [self._colors[i % len(self._colors)] for i in range(len(data))],
        )
        return self._colored_bars(columns, ['source'], vdim)

    def _vdim(
        self, data: sc.DataArray, data_key: DataKey, output_display_name: str
    ) -> hv.Dimension:
        """Value dimension of bars drawn from ``data``, named after the output."""
        return hv.Dimension(
            data_key.output_name or 'values',
            label=output_display_name or data_key.output_name or 'values',
            unit=self._value_unit(data),
        )

    @staticmethod
    def _colored_bars(
        columns: tuple[Sequence[Any], ...], kdims: list[str], vdim: hv.Dimension
    ) -> hv.Bars:
        """Bars from ``columns`` (kdims..., value, color), colored per bar.

        These opts are set per element rather than in :meth:`style_opts`: 0D bars
        in a layout have no color column, and the tooltips name this element's
        dims but leave out the color column.
        """
        return hv.Bars(columns, kdims=kdims, vdims=[vdim, 'color']).opts(
            color='color', hover_tooltips=[*kdims, vdim.name]
        )

    def plot(
        self,
        data: sc.DataArray,
        data_key: DataKey,
        *,
        label: str = '',
        source_display_name: str = '',
        output_display_name: str = '',
        **kwargs,
    ) -> hv.Bars:
        """Create a bar chart from a 0D or 1D scipp DataArray."""
        if data.ndim > 1:
            raise ValueError(f"Expected 0D or 1D data, got {data.ndim}D")

        bar_label = source_display_name or data_key.source_name
        vdim = self._vdim(data, data_key, output_display_name)
        if data.ndim == 0:
            return hv.Bars(
                [(bar_label, float(data.value))],
                kdims=['source'],
                vdims=[vdim],
                label=label,
            )

        (dim,) = data.dims
        check_entry_limit(dim, data.sizes[dim])
        coord = entry_coord_values(data, dim)
        if coord.size == 0:
            # The first frame fixes the axis type, and a categorical axis needs
            # a category.
            entries, values, colors = [f'no {dim}'], [np.nan], self._colors[:1]
        else:
            entries = [f'{dim}={v}' for v in coord]
            values, colors = data.values, _entry_colors(coord, self._colors)
        return self._colored_bars(
            ([bar_label] * len(entries), entries, values, colors), ['source', dim], vdim
        )

    def style_opts(self) -> list[hv.Options]:
        return [
            hv.opts.Bars(**self._bars_opts, **self._sizing_opts),
            *super().style_opts(),
        ]


class Overlay1DPlotter(LinePlotter):
    """
    Plotter that slices 2D data along the first dimension and overlays as 1D curves.

    Takes 2D data with dims [entry_dim, plot_dim] and creates an overlay of 1D curves,
    one for each entry along the first dimension. Useful for visualizing multiple
    spectra (e.g., ROI spectra) from a single 2D array. Created with
    :meth:`from_timeseries_params`, it takes the history of 1D data instead, with
    dims [time, entry_dim] in any order, and draws one timeseries per entry.

    Colors are assigned by coordinate value when coordinates are integer-like,
    providing stable color identity across updates. For non-integer coordinates
    colors are assigned by position, since rounding values to an integer color
    index would collapse closely-spaced coordinates onto the same color.

    Supports the same line style options (mode, errors) and timeseries
    downsampling as LinePlotter. Data with more than :data:`MAX_ENTRIES` entries
    is rejected rather than drawn.
    """

    def __init__(
        self,
        scale_opts: PlotScaleParams,
        tick_params: TickParams | None = None,
        *,
        time_as_x: bool = False,
        **kwargs: Any,
    ):
        """
        Initialize the overlay plotter.

        Parameters
        ----------
        scale_opts:
            Scaling options for axes.
        tick_params:
            Tick configuration parameters.
        time_as_x:
            If True, the data is a history with a ``time`` dim, which becomes the
            x-axis of one curve per entry along the other dim.
        **kwargs:
            Additional keyword arguments passed to :class:`LinePlotter`.
        """
        super().__init__(scale_opts, tick_params, **kwargs)
        self._time_as_x = time_as_x

    @classmethod
    def from_timeseries_params(cls, params: PlotParamsTimeseriesOverlay) -> Self:
        """Create Overlay1DPlotter for the history of 1D data, one curve per entry."""
        return super().from_timeseries_params(
            params,
            time_as_x=True,
            normalize_per_detector_pixel=params.normalization.per_detector_pixel,
            normalize_per_unit_area=params.normalization.per_unit_area,
        )

    def plot(
        self,
        data: sc.DataArray,
        data_key: DataKey,
        *,
        label: str = '',
        output_display_name: str = '',
        dim_label: Callable[[str], str] | None = None,
        **kwargs,
    ) -> hv.Overlay | hv.Element:
        """
        Create overlaid elements from a 2D DataArray.

        Slices along the first dimension and creates an element for each slice.
        """
        del kwargs, label  # Unused
        if data.ndim != 2:
            raise ValueError(f"Expected 2D data, got {data.ndim}D")
        if self._time_as_x:
            (entry_dim,) = (dim for dim in data.dims if dim != 'time')
            data = data.transpose([entry_dim, 'time'])

        slice_dim, plot_dim = data.dims
        slice_size = data.sizes[slice_dim]
        check_entry_limit(slice_dim, slice_size)

        if slice_size == 0:
            # The first frame fixes the axis type, so the empty frame must carry
            # the type of the x values that follow (e.g. datetime for a history).
            x = data.coords[plot_dim].values[:0] if plot_dim in data.coords else []
            return hv.Curve((x, []))

        data = _with_index_edges(data, plot_dim)
        actual_mode, plot_data = _resolve_line1d_mode(self._mode, data, dim=plot_dim)
        targets, self._pending_y_extents[data_key] = _line1d_range_targets(
            data,
            plot_data,
            actual_mode,
            logx=self._logx,
            logy=self._logy,
            errors=self._errors,
        )
        if targets:
            self._pending_range_targets[data_key] = targets

        coord_values = entry_coord_values(data, slice_dim)
        slice_colors = _entry_colors(coord_values, self._colors)

        data = plot_data
        use_histogram = actual_mode == 'histogram'

        # A single slice needs no label: a lone labelled element renders its
        # label as the plot title, whereas labels only earn their keep as legend
        # entries distinguishing multiple overlaid slices. Without a legend, the
        # value label names the entry, or the plot would not say which it shows.
        label_slices = slice_size > 1
        value_label = output_display_name
        if not label_slices:
            entry = f"{slice_dim}={coord_values[0]}"
            value_label = f"{value_label}, {entry}" if value_label else entry

        elements: list[hv.Element] = []
        for i in range(slice_size):
            slice_data = data[slice_dim, i]
            if value_label:
                slice_data.name = value_label
            coord_val = coord_values[i]
            # Per-slice ``color`` stays on the elements; the rest is static in
            # style_opts().
            color = slice_colors[i]
            curve_label = f"{slice_dim}={coord_val}" if label_slices else ''
            converter = HvConverter1d(
                slice_data,
                value_label=value_label,
                dim_label=dim_label,
                unit=self._value_unit(slice_data),
            )
            base_method = getattr(converter, _LINE1D_BASE_METHOD[actual_mode])
            base = base_method(label=curve_label).opts(color=color)

            if slice_data.variances is not None and self._errors != 'none':
                if use_histogram:
                    # Error elements need midpoint coords (N values, not N+1 edges)
                    mid = slice_data.assign_coords(
                        {
                            slice_data.dim: sc.midpoints(
                                slice_data.coords[slice_data.dim]
                            )
                        }
                    )
                    converter = HvConverter1d(
                        mid,
                        value_label=value_label,
                        dim_label=dim_label,
                        unit=self._value_unit(mid),
                    )
                error_method = getattr(converter, _LINE1D_ERROR_METHOD[self._errors])
                error_el = error_method(label=curve_label).opts(color=color)
                elements.append(base)
                elements.append(error_el)
            else:
                elements.append(base)

        if len(elements) == 1:
            return elements[0]
        return hv.Overlay(elements)
