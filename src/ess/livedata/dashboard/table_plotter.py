# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Plotter rendering 0D scalar data or 1D data as a table."""

from __future__ import annotations

from typing import Any, ClassVar

import holoviews as hv
import numpy as np
import param
import scipp as sc
from bokeh.models import NumberFormatter, ScientificFormatter
from holoviews.plotting.bokeh.tabular import TablePlot

from ess.livedata.config.workflow_spec import DataKey

from .plot_params import PlotParamsTable, TableNotation
from .plots import Plotter, TitleResolver, check_entry_limit, entry_coord_values
from .range_hook import Axis

# Bokeh renders the table in 12px Helvetica/Arial. Seven pixels per character is
# a deliberate overestimate of the average advance width there, so columns are
# never so tight that Bokeh truncates a cell to an ellipsis.
_CHAR_PX = 7
_CELL_PADDING_PX = 12


class _FormattedTablePlot(TablePlot):
    """HoloViews bokeh ``Table`` plot with custom column formatters and widths.

    HoloViews hardcodes the numeric column formatter and rebuilds every column on
    each streaming update (``update_frame``) without re-running ``hooks``, so a
    post-render hook is reverted on the first data update. Overriding column
    construction makes formatter and width persist across updates.

    Widths are set here because Bokeh cannot derive them: its content-fitting
    modes (``autosize_mode`` ``fit_columns``/``fit_viewport``) raise in the
    bundled SlickGrid as soon as a column holds strings, and the default
    ``force_fit`` ignores content entirely -- it stretches every column to the
    same share of the widget, leaving short values stranded in half-empty cells.
    """

    style_opts: ClassVar = [*TablePlot.style_opts, 'autosize_mode']

    value_formatter = param.Callable(
        default=None,
        doc="Factory returning a fresh Bokeh formatter for each value column.",
    )

    value_chars = param.Callable(
        default=None,
        doc="Maps a value column's data to the character budget of its widest cell.",
    )

    def _get_columns(self, element, data):
        columns = super()._get_columns(element, data)
        if self.value_formatter is None:
            return columns
        for column in columns:
            values = np.asarray(data[column.field])
            # Only numeric value columns get the formatter; string columns (source
            # index, per-row unit) keep HoloViews' default StringFormatter.
            if values.dtype.kind in 'iuf':
                column.formatter = self.value_formatter()
                chars = self.value_chars(values)
            else:
                chars = max((len(str(value)) for value in values), default=0)
            column.width = _CELL_PADDING_PX + _CHAR_PX * max(chars, len(column.title))
        return columns


hv.Store.register({hv.Table: _FormattedTablePlot}, 'bokeh')


class TablePlotter(Plotter):
    """Plotter rendering 0D scalar data or 1D data as a table.

    Each source name becomes a row, with a single value column. 1D data gives one
    row per entry along its dimension, labeled by its coord value (the bin
    midpoint for a bin-edge coord). Unlike most
    plotters this composes all datasets into a single ``hv.Table`` rather than
    overlaying per-dataset elements: HoloViews tables cannot be meaningfully
    overlaid (an overlay renders as separate stacked widgets).
    """

    AUTOSCALE_AXES: ClassVar[frozenset[Axis]] = frozenset()

    @property
    def is_overlayable(self) -> bool:
        """Tables render as DataTable widgets that cannot be overlaid."""
        return False

    def __init__(
        self,
        *,
        notation: TableNotation = TableNotation.auto,
        precision: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._notation = notation
        self._precision = precision

    @classmethod
    def from_params(cls, params: PlotParamsTable):
        """Create TablePlotter from PlotParamsTable."""
        return cls(
            aspect_params=params.plot_aspect,
            normalize_per_detector_pixel=params.normalization.per_detector_pixel,
            normalize_per_unit_area=params.normalization.per_unit_area,
            normalize_per_spectral_unit=params.normalization.per_spectral_unit,
            normalize_to_rate=params.normalization.per_second,
            notation=params.format.notation,
            precision=params.format.precision,
        )

    def _error_placeholder(self, message: str) -> hv.Element:
        """Bare Text, matching this plotter's uncombined no-data placeholder."""
        return hv.Text(0.5, 0.5, message).opts(
            text_align='center', text_baseline='middle', **self._sizing_opts
        )

    def _build_result(
        self,
        data: dict[DataKey, sc.DataArray],
        resolver: TitleResolver,
        **kwargs,
    ) -> hv.Element:
        """Build a table: one row per source, sharing a value column.

        1D data gives one row per entry along its dimension instead, with a
        column of the dim's coord values; all datasets must have the same dims.
        All datasets reaching a single layer carry the same ``output_name`` (the
        layer's primary view), so the table has a single value column. Rows may
        nonetheless carry different units (e.g. device data forwarded by the
        ``timeseries`` service: a motor angle and a temperature share an output
        but not a unit). With a single shared unit it goes in the value-column
        header; with mixed units a dedicated ``Unit`` column is added instead.
        """
        if len(data) == 0:
            return hv.Text(0.5, 0.5, 'No data').opts(
                text_align='center', text_baseline='middle', **self._sizing_opts
            )

        all_dims = {da.dims for da in data.values()}
        if len(all_dims) > 1:
            raise ValueError(f"Expected the same dims for all sources, got {all_dims}")
        (dims,) = all_dims
        if len(dims) > 1:
            raise ValueError(f"Expected 0D or 1D data, got {len(dims)}D")
        dim = dims[0] if dims else None

        rows: list[str] = []
        entries: list[str] = []
        values: list[float] = []
        units: list[str] = []
        output_name = 'values'
        label: str | None = None
        for data_key, da in data.items():
            output_name = data_key.output_name or 'values'
            label = resolver.get_axis_label(data_key.output_name) or output_name
            if dim is None:
                da_entries, da_values = [''], [float(da.value)]
            else:
                check_entry_limit(dim, da.sizes[dim])
                coord = entry_coord_values(da, dim)
                if coord.size == 0:
                    # Keeps the source visible while it has no entries.
                    da_entries, da_values = [f'no {dim}'], [np.nan]
                else:
                    # Strings, so the value formatter leaves the labels alone.
                    da_entries, da_values = [str(v) for v in coord], list(da.values)
            rows += [resolver.source(data_key.source_name)] * len(da_entries)
            entries += da_entries
            values += da_values
            units += [self._value_unit(da) or ''] * len(da_entries)
        if self._notation is TableNotation.decimal and self._precision < 0:
            # Negative precision rounds the magnitude (e.g. -3 -> thousands);
            # numbro format strings cannot express this, so round the values.
            values = list(np.round(values, self._precision))

        kdims = [hv.Dimension('source', label='Source')]
        columns: dict[str, list] = {'source': rows}
        if dim is not None:
            kdims.append(hv.Dimension(dim, label=resolver.dim(dim)))
            columns[dim] = entries
        if len(set(units)) > 1:
            value_dim = hv.Dimension(output_name, label=label)
            unit_dim = hv.Dimension('unit', label='Unit')
            return hv.Table(
                {**columns, value_dim.name: values, unit_dim.name: units},
                kdims=kdims,
                vdims=[value_dim, unit_dim],
            )

        unit = next(iter(units)) or None
        value_dim = hv.Dimension(output_name, label=label, unit=unit)
        return hv.Table(
            {**columns, value_dim.name: values},
            kdims=kdims,
            vdims=[value_dim],
        )

    def _value_formatter(self):
        """Bokeh column formatter for value columns, per configured notation.

        Right-aligned so consistent precision lines up the decimal point (Bokeh
        ``DataTable`` has no decimal-separator alignment). NaN values render as
        ``-`` (the formatter default). Negative precision is a
        magnitude-rounding hint for decimal notation only (applied to the data,
        see :meth:`_build_result`); here it floors to zero decimal places.
        """
        decimals = max(self._precision, 0)
        fixed_fmt = '0.' + '0' * decimals if decimals else '0'
        if self._notation is TableNotation.decimal:
            return NumberFormatter(format=fixed_fmt, text_align='right')
        if self._notation is TableNotation.compact:
            # numbro 'a' abbreviates with lowercase k/m/b/t suffixes.
            return NumberFormatter(format=fixed_fmt + 'a', text_align='right')
        if self._notation is TableNotation.scientific:
            # Empty fixed-point window (limits equal) forces scientific notation
            # for every magnitude.
            return ScientificFormatter(
                precision=decimals,
                power_limit_low=0,
                power_limit_high=0,
                text_align='right',
            )
        # auto: ScientificFormatter's default power limits show decimal within
        # 1e-3..1e5 and switch to scientific for magnitudes outside that window.
        return ScientificFormatter(precision=decimals, text_align='right')

    def _value_chars(self, values: np.ndarray) -> int:
        """Character budget of the widest value the configured notation produces.

        The Bokeh formatters run in the browser, so the rendered strings are not
        available here; the budget mirrors :meth:`_value_formatter` instead.
        Scientific and auto notation cap the mantissa at one digit plus a
        four-character exponent (``e+05``), and compact notation abbreviates to
        at most four digits, so only decimal notation depends on the data -- its
        width steps when values cross an order of magnitude.
        """
        decimals = max(self._precision, 0)
        # Decimals are preceded by the decimal point.
        fraction = decimals + 1 if decimals else 0
        sign = 1 if np.any(values < 0) else 0
        if self._notation is TableNotation.decimal:
            finite = values[np.isfinite(values)]
            largest = float(np.abs(finite).max()) if finite.size else 0.0
            digits = 1 + int(np.log10(largest)) if largest >= 1 else 1
        elif self._notation is TableNotation.compact:
            digits = 4
        else:
            digits = 5
        return sign + digits + fraction

    def style_opts(self) -> list[hv.Options]:
        # HoloViews' Table plot exposes only fixed width/height (no responsive
        # sizing); container sizing is left to the enclosing Panel pane.
        # ``autosize_mode='none'`` makes Bokeh honour the column widths computed
        # in _FormattedTablePlot instead of stretching columns to fill the
        # widget. The formatter and width callables are plot options of that
        # class; they must persist across streaming updates, which a post-render
        # hook cannot.
        return [
            hv.opts.Table(
                index_position=None,
                autosize_mode='none',
                value_formatter=self._value_formatter,
                value_chars=self._value_chars,
            ),
            *super().style_opts(),
        ]
