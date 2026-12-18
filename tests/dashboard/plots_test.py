# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import warnings
from collections.abc import Sequence

import holoviews as hv
import numpy as np
import pydantic
import pytest
import scipp as sc
from bokeh.document import Document
from bokeh.models import (
    ColorMapper,
    CustomJSHover,
    CustomJSTickFormatter,
    DatetimeAxis,
    FactorRange,
    GlyphRenderer,
    HoverTool,
    Plot,
    Whisker,
)
from bokeh.palettes import Viridis256
from holoviews.plotting.bokeh import BokehRenderer

from ess.livedata.config.workflow_spec import DataKey, WorkflowId
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.dashboard import plots
from ess.livedata.dashboard.data_roles import PRIMARY
from ess.livedata.dashboard.extractors import WindowAggregatingExtractor
from ess.livedata.dashboard.plot_params import (
    ColorLimits,
    ErrorDisplay,
    LegendParams,
    LegendPosition,
    Line1dParams,
    Line1dRenderMode,
    PlotAspect,
    PlotAspectType,
    PlotParams1d,
    PlotParams2d,
    PlotParams3d,
    PlotParamsBars,
    PlotParamsTable,
    PlotParamsTimeseriesOverlay,
    PlotScale,
    PlotScaleParams2d,
    WindowAggregation,
)
from ess.livedata.dashboard.slicer_plotter import (
    SlicerPlotter,
    SlicerPresenter,
    SlicerState,
)
from ess.livedata.dashboard.table_plotter import TablePlotter
from ess.livedata.dashboard.temporal_buffers import TemporalBuffer

hv.extension('bokeh')


def _assert_error_bar_endcaps_colored(fig: Plot, colors: set[str]) -> None:
    """Assert the figure's Whiskers use ``colors`` and their endcaps match them.

    Endcaps are separate ``TeeHead`` models that default to black, so coloring
    the Whisker body alone leaves them mismatched.
    """
    whiskers = fig.select(Whisker)
    assert whiskers, "expected a Whisker glyph for ErrorBars"
    assert {w.line_color for w in whiskers} == colors
    for w in whiskers:
        assert w.upper_head.line_color == w.line_color
        assert w.lower_head.line_color == w.line_color


@pytest.fixture
def coordinates_2d():
    """Create test coordinates for 2D data."""
    x = sc.arange('x', 10, dtype='float64')
    y = sc.arange('y', 8, dtype='float64')
    return {'x': x, 'y': y}


def make_data_key(source_name: str, output_name: str = 'test_result') -> DataKey:
    """Create a DataKey for a named source of the shared test workflow."""
    workflow_id = WorkflowId(
        instrument='test_instrument',
        name='test_workflow',
        version=1,
    )
    return DataKey(
        workflow_id=workflow_id, source_name=source_name, output_name=output_name
    )


_FIRST_CYCLE_COLOR = hv.Cycle.default_cycles['default_colors'][0]


@pytest.fixture
def data_1d_with_variances() -> sc.DataArray:
    return sc.DataArray(
        sc.array(
            dims=['x'],
            values=[1.0, 2.0, 3.0],
            variances=[0.1, 0.2, 0.3],
            unit='counts',
        ),
        coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
    )


@pytest.fixture
def data_key():
    """Create a test DataKey."""
    return make_data_key('test_source')


@pytest.fixture(params=['linear', 'log'])
def color_scale(request):
    """Parametrize color scale for testing."""
    return PlotScale(request.param)


@pytest.fixture
def image_plotter(color_scale):
    """Create an ImagePlotter instance with parametrized color scale."""
    params = PlotParams2d()
    params.plot_scale.color_scale = color_scale
    return plots.ImagePlotter.from_params(params)


@pytest.fixture
def zero_data(coordinates_2d):
    """Create test data with all zeros."""
    return sc.DataArray(
        sc.zeros(dims=['y', 'x'], shape=[8, 10], unit='counts'), coords=coordinates_2d
    )


@pytest.fixture
def constant_nonzero_data(coordinates_2d):
    """Create test data with constant non-zero values."""
    return sc.DataArray(
        sc.full(dims=['y', 'x'], shape=[8, 10], value=42.0, unit='counts'),
        coords=coordinates_2d,
    )


@pytest.fixture
def negative_data(coordinates_2d):
    """Create test data with negative values."""
    return sc.DataArray(
        sc.full(dims=['y', 'x'], shape=[8, 10], value=-5.0, unit='counts'),
        coords=coordinates_2d,
    )


def render_to_bokeh(hv_element):
    """Helper function to render HoloViews element to Bokeh plot."""
    renderer = BokehRenderer.instance()
    bokeh_plot = renderer.get_plot(hv_element)
    assert bokeh_plot is not None
    assert hasattr(bokeh_plot, 'state')
    return bokeh_plot


def present_figure(plotter, data_dict):
    """Render a plotter through the full compute -> present -> bokeh path.

    Styling is applied on the presenter's DynamicMap rather than per element, so
    observable style (responsive sizing, axis inversion) must be checked on the
    rendered figure, not on the element returned by ``plot()``.
    """
    plotter.compute({'primary': data_dict})
    presenter = plotter.create_presenter()
    pipe = hv.streams.Pipe(data=plotter.get_cached_state())
    return render_to_bokeh(presenter.present(pipe)).state


def single_layer(plotter) -> hv.Element:
    """The one element of a plotter's cached single-layer Overlay."""
    (layer,) = plotter.get_cached_state()
    return layer


def present_figure_with_cell_hooks(plotter, data_dict):
    """Render a plotter the way a grid cell does: present, then attach hooks.

    ``CellWidget`` attaches its own hooks (SaveTool filename, hover suspend,
    autoscale) with a further ``.opts()`` call on whatever the presenter
    returned, so every presenter's output must survive that.
    """
    plotter.compute({'primary': data_dict})
    presenter = plotter.create_presenter()
    pipe = hv.streams.Pipe(data=plotter.get_cached_state())
    composed = presenter.present(pipe).opts(hooks=[lambda plot, element: None])
    return render_to_bokeh(composed).state


class TestTitleResolver:
    def test_get_legend_label_includes_output_by_default(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver()
        assert resolver.get_legend_label('src', 'out') == 'src/out'

    def test_get_legend_label_applies_title_functions(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver(
            source=lambda _: 'Monitor 1', output=lambda _: 'Total counts'
        )
        assert (
            resolver.get_legend_label('raw_src', 'raw_out') == 'Monitor 1/Total counts'
        )

    def test_get_legend_label_strips_output_when_not_included(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver(
            source=lambda _: 'Monitor 1',
            output=lambda _: 'Total counts',
            include_output_in_label=False,
        )
        assert resolver.get_legend_label('raw_src', 'raw_out') == 'Monitor 1'

    def test_get_axis_label(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver(output=lambda _: 'I(d)')
        assert resolver.get_axis_label('raw_output') == 'I(d)'

    def test_get_axis_label_identity(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver()
        assert resolver.get_axis_label('total_counts') == 'total_counts'

    def test_dim_default_is_identity(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver()
        assert resolver.dim('detector_number') == 'detector_number'

    def test_dim_callback_applied(self):
        from ess.livedata.dashboard.plots import TitleResolver

        resolver = TitleResolver(dim=lambda _: 'Pixel ID')
        assert resolver.dim('detector_number') == 'Pixel ID'


class TestImagePlotter:
    def test_plot_with_all_zeros_does_not_raise(
        self, image_plotter, zero_data, data_key
    ):
        """Test that plotting image data with all zeros does not raise an exception."""
        result = image_plotter.plot(zero_data, data_key)
        assert result is not None

    def test_plot_with_all_zeros_renders_to_bokeh(
        self, image_plotter, zero_data, data_key
    ):
        """Test that image data with all zeros can be rendered to a Bokeh plot."""
        hv_element = image_plotter.plot(zero_data, data_key)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            render_to_bokeh(hv_element)

    def test_renders_with_cell_hooks(
        self, image_plotter, constant_nonzero_data, data_key
    ):
        """Cell-attached hooks must not break the presenter's DynamicMap."""
        present_figure_with_cell_hooks(image_plotter, {data_key: constant_nonzero_data})

    def test_plot_with_constant_nonzero_values_does_not_raise(
        self, image_plotter, constant_nonzero_data, data_key
    ):
        """Test image data with constant non-zero values does not raise an exception."""
        result = image_plotter.plot(constant_nonzero_data, data_key)
        assert result is not None

    def test_plot_with_constant_nonzero_values_renders_to_bokeh(
        self, image_plotter, constant_nonzero_data, data_key
    ):
        """Test image with constant non-zero values can be rendered to a Bokeh plot."""
        hv_element = image_plotter.plot(constant_nonzero_data, data_key)
        render_to_bokeh(hv_element)

    def test_plot_with_negative_values_does_not_raise(
        self, image_plotter, negative_data, data_key
    ):
        """Test plotting image data with negative values does not raise an exception."""
        result = image_plotter.plot(negative_data, data_key)
        assert result is not None

    def test_plot_with_negative_values_renders_to_bokeh(
        self, image_plotter, negative_data, data_key
    ):
        """Test that image data with negative values can be rendered to a Bokeh plot."""
        hv_element = image_plotter.plot(negative_data, data_key)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            render_to_bokeh(hv_element)

    def test_plot_with_bin_edge_coordinate_does_not_raise(
        self, image_plotter, data_key
    ):
        """Test that 2D data with bin-edge coordinate on one dimension works."""
        # Reproduce the scenario from problem.txt: wire dimension without coord,
        # event_time_offset dimension with bin-edge coordinate
        event_time_offset_edges = sc.linspace(
            'event_time_offset', 0.0, 71.0, num=101, unit='ns'
        )
        data = sc.DataArray(
            sc.zeros(
                dims=['wire', 'event_time_offset'], shape=[32, 100], unit='counts'
            ),
            coords={'event_time_offset': event_time_offset_edges},
        )
        result = image_plotter.plot(data, data_key)
        assert result is not None

    def test_plot_with_bin_edge_coordinate_renders_to_bokeh(
        self, image_plotter, data_key
    ):
        """Test that 2D data with bin-edge coordinate can be rendered to Bokeh."""
        # Reproduce the scenario from problem.txt with actual data name
        event_time_offset_edges = sc.linspace(
            'event_time_offset', 0.0, 7.1e7, num=101, unit='ns'
        )
        data = sc.DataArray(
            sc.zeros(
                dims=['wire', 'event_time_offset'], shape=[32, 100], unit='counts'
            ),
            coords={'event_time_offset': event_time_offset_edges},
        )
        data.name = 'Spectrum View'

        hv_element = image_plotter.plot(data, data_key)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            render_to_bokeh(hv_element)

    def test_plot_with_2d_coordinate_does_not_raise(self, image_plotter, data_key):
        """Test that 2D data with a 2D coordinate (like detector_number) works."""
        # Reproduce the broken scenario from info.txt: 2D coordinate
        detector_number = sc.array(
            dims=['wire', 'strip'],
            values=np.arange(1, 32 * 64 + 1).reshape(32, 64),
            unit=None,
            dtype='int32',
        )
        data = sc.DataArray(
            sc.ones(dims=['wire', 'strip'], shape=[32, 64], unit='counts'),
            coords={'detector_number': detector_number},
        )
        data.name = 'Current Counts'

        result = image_plotter.plot(data, data_key)
        assert result is not None

    def test_plot_with_bin_edges_can_be_relabeled(self, image_plotter, data_key):
        """Test that 2D Image with bin edges can be relabeled without bounds error.

        This is a regression test for the issue where converting bin edges to
        midpoints causes floating-point rounding errors in HoloViews' automatic
        bound inference, which are then rejected when the Image is cloned during
        relabel().
        """
        # Create data with large coordinate values and bin edges (like bad.h5)
        event_time_offset_edges = sc.linspace(
            'event_time_offset', 0.0, 7.1e7, num=101, unit='ns'
        )
        data = sc.DataArray(
            sc.zeros(
                dims=['wire', 'event_time_offset'], shape=[32, 100], unit='counts'
            ),
            coords={'event_time_offset': event_time_offset_edges},
        )
        data.name = 'Spectrum View'

        # Get the plot element
        plot_element = image_plotter.plot(data, data_key)

        # This should not raise - relabel clones the Image and validates bounds
        labeled = plot_element.relabel('test_label')
        assert labeled is not None

    def test_plot_uses_output_display_name_as_vdim_label(self, zero_data, data_key):
        """Test that output_display_name is used as the vdim label."""
        params = PlotParams2d()
        plotter = plots.ImagePlotter.from_params(params)
        result = plotter.plot(zero_data, data_key, output_display_name='Total counts')
        assert result.vdims[0].label == 'Total counts'

    def test_plot_vdim_label_falls_back_to_values(self, zero_data, data_key):
        """Test that vdim label falls back to 'values' without output_display_name."""
        params = PlotParams2d()
        plotter = plots.ImagePlotter.from_params(params)
        result = plotter.plot(zero_data, data_key)
        assert result.vdims[0].label == 'values'

    def test_manual_color_limits_pin_color_mapper(
        self, constant_nonzero_data, data_key
    ):
        """Manual limits fix the rendered color mapper, ignoring the data range."""
        from bokeh.models import LinearColorMapper

        params = PlotParams2d()
        params.plot_scale.color_scale = PlotScale.linear
        params.plot_scale.color_limits = ColorLimits.manual
        params.plot_scale.color_min = 2.0
        params.plot_scale.color_max = 9.0
        plotter = plots.ImagePlotter.from_params(params)
        fig = present_figure(plotter, {data_key: constant_nonzero_data})
        mappers = fig.select(LinearColorMapper)
        assert mappers
        assert mappers[0].low == 2.0
        assert mappers[0].high == 9.0

    def test_color_mapper_uses_viridis_on_every_frame(
        self, image_plotter, constant_nonzero_data, data_key
    ):
        """The palette is viridis, also on frames after the first compute."""
        image_plotter.compute({'primary': {data_key: constant_nonzero_data}})
        fig = present_figure(image_plotter, {data_key: constant_nonzero_data * 2.0})
        (mapper,) = fig.select(ColorMapper)
        assert [c.lower() for c in mapper.palette] == [c.lower() for c in Viridis256]


class TestImagePlotterRenderedValues:
    """Exact pixel values, extents, units and labels of the rendered image.

    An image that is transposed, flipped or plotted over the wrong extent still
    renders, and looks like a plausible detector view.
    """

    @pytest.fixture
    def counts_image(self) -> sc.DataArray:
        """2x3 counts over 1 m wide x-bins and 2 mm high y-bins."""
        return sc.DataArray(
            sc.array(
                dims=['y', 'x'],
                values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                unit='counts',
            ),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0, 3.0], unit='m'),
                'y': sc.array(dims=['y'], values=[0.0, 2.0, 4.0], unit='mm'),
            },
        )

    def test_pixels_keep_their_row_and_column(self, counts_image, data_key):
        """Row 0 of the array is the lowest y, and pixels sit at bin centres."""
        image = plots.ImagePlotter.from_params(PlotParams2d()).plot(
            counts_image, data_key
        )

        np.testing.assert_array_equal(
            image.dimension_values(2, flat=False), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        )
        np.testing.assert_array_equal(image.data['x'], [0.5, 1.5, 2.5])
        np.testing.assert_array_equal(image.data['y'], [1.0, 3.0])

    def test_extent_and_units_describe_the_binned_axes(self, counts_image, data_key):
        """The extent comes from the edges themselves, not from padded centres."""
        image = plots.ImagePlotter.from_params(PlotParams2d()).plot(
            counts_image, data_key, output_display_name='Intensity'
        )

        assert image.bounds.lbrt() == (0.0, 0.0, 3.0, 4.0)
        assert [dim.unit for dim in image.kdims] == ['m', 'mm']
        assert image.vdims[0].label == 'Intensity'
        assert image.vdims[0].unit == 'counts'

    def test_log_scale_hides_nonpositive_pixels_and_brackets_the_rest(self, data_key):
        """Zero and negative pixels become NaN (transparent) on a log color scale.

        Left in, they would take the lowest color of the map and read as low
        intensity. The color range must then bracket only the positive pixels.
        """
        params = PlotParams2d()
        params.plot_scale.color_scale = PlotScale.log
        plotter = plots.ImagePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['y', 'x'], values=[[0.0, 2.0], [-1.0, 8.0]], unit='counts'),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0], unit='m'),
                'y': sc.array(dims=['y'], values=[0.0, 1.0], unit='m'),
            },
        )

        image = plotter.plot(data, data_key)
        plotter.compute({PRIMARY: {data_key: data}})

        np.testing.assert_array_equal(
            image.dimension_values(2, flat=False),
            [[np.nan, 2.0], [np.nan, 8.0]],
        )
        np.testing.assert_allclose(plotter.get_range_targets(data_key)['c'], (2.0, 8.0))


class TestPlotScaleParams2dManualLimits:
    def test_rejects_max_not_greater_than_min_when_manual(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PlotScaleParams2d(
                color_limits=ColorLimits.manual, color_min=5.0, color_max=5.0
            )

    def test_rejects_nonpositive_min_on_log_scale(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PlotScaleParams2d(
                color_scale=PlotScale.log,
                color_limits=ColorLimits.manual,
                color_min=0.0,
                color_max=10.0,
            )

    def test_allows_nonpositive_min_on_linear_scale(self):
        params = PlotScaleParams2d(
            color_scale=PlotScale.linear,
            color_limits=ColorLimits.manual,
            color_min=-5.0,
            color_max=10.0,
        )
        assert params.color_min == -5.0

    def test_limits_unvalidated_when_manual_off(self):
        # Limits are ignored when manual is off, so an inverted pair is allowed.
        params = PlotScaleParams2d(color_min=5.0, color_max=1.0)
        assert params.color_limits == ColorLimits.data


class TestLinePlotter:
    @pytest.fixture
    def line_plotter(self):
        """Create a LinePlotter instance."""
        from ess.livedata.dashboard.plot_params import PlotParams1d

        return plots.LinePlotter.from_params(PlotParams1d())

    def test_plot_without_dimension_coord(self, line_plotter, data_key):
        """Test that LinePlotter handles data without dimension coordinate."""
        # Create 1D data without a coordinate for the dimension (like strip view)
        data = sc.DataArray(
            sc.array(dims=['strip'], values=[1.0, 2.0, 3.0], unit='counts'),
        )
        result = line_plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_plot_with_metadata_coord_but_no_dimension_coord(
        self, line_plotter, data_key
    ):
        """Test LinePlotter with metadata coord but no dimension coordinate."""
        # This is the actual case that was failing: data has a 'time' metadata coord
        # but no coord for the 'strip' dimension
        data = sc.DataArray(
            sc.array(dims=['strip'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'time': sc.scalar(123456789, unit='ns')},
        )
        result = line_plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_plot_with_dimension_coord(self, line_plotter, data_key):
        """Test that LinePlotter works normally with dimension coordinate."""
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = line_plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_plot_with_edge_coord(self, line_plotter, data_key):
        """Test that LinePlotter handles bin-edge coordinates."""
        edges = sc.array(dims=['x'], values=[0.0, 10.0, 20.0, 30.0], unit='m')
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': edges},
        )
        result = line_plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_compute_uses_source_title_in_overlay_label(self, line_plotter, data_key):
        """Test that compute uses source_title for overlay labels."""
        from ess.livedata.dashboard.plots import TitleResolver

        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0], unit='m')},
        )
        resolver = TitleResolver(
            source=lambda _: 'Friendly Name', include_output_in_label=True
        )
        line_plotter.compute({'primary': {data_key: data}}, title_resolver=resolver)
        result = line_plotter.get_cached_state()
        assert result.label == 'Friendly Name/test_result'

    def test_compute_uses_output_title_in_overlay_label(self, line_plotter, data_key):
        """Test that compute uses output_title for overlay labels."""
        from ess.livedata.dashboard.plots import TitleResolver

        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0], unit='m')},
        )
        resolver = TitleResolver(
            source=lambda _: 'Source',
            output=lambda _: 'I(d)',
            include_output_in_label=True,
        )
        line_plotter.compute({'primary': {data_key: data}}, title_resolver=resolver)
        result = line_plotter.get_cached_state()
        assert result.label == 'Source/I(d)'

    def test_compute_strips_output_from_label_when_not_included(
        self, line_plotter, data_key
    ):
        """Test that include_output_in_label=False produces source-only labels."""
        from ess.livedata.dashboard.plots import TitleResolver

        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0], unit='m')},
        )
        resolver = TitleResolver(
            source=lambda _: 'Monitor 1',
            output=lambda _: 'Total counts',
            include_output_in_label=False,
        )
        line_plotter.compute({'primary': {data_key: data}}, title_resolver=resolver)
        result = line_plotter.get_cached_state()
        assert result.label == 'Monitor 1'

    def test_compute_falls_back_to_source_name_without_title(
        self, line_plotter, data_key
    ):
        """Test that compute uses raw source_name when no title resolver."""
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0], unit='m')},
        )
        line_plotter.compute({'primary': {data_key: data}})
        result = line_plotter.get_cached_state()
        assert result.label == 'test_source/test_result'

    def test_plot_applies_dim_label_to_axis(self, line_plotter, data_key):
        """LinePlotter.plot should pass dim_label through to the x-axis kdim."""
        data = sc.DataArray(
            sc.array(dims=['detector_number'], values=[1.0, 2.0], unit='counts'),
            coords={
                'detector_number': sc.array(
                    dims=['detector_number'], values=[4, 5], unit=None
                )
            },
        )
        result = line_plotter.plot(data, data_key, dim_label=lambda _: 'Pixel ID')

        assert result.kdims[0].name == 'detector_number'
        assert result.kdims[0].label == 'Pixel ID'

    def test_line_mode_produces_curve(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.line))
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_points_mode_produces_scatter(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.points))
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Scatter)

    def test_histogram_mode_produces_histogram(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.histogram))
        plotter = plots.LinePlotter.from_params(params)
        edges = sc.array(dims=['x'], values=[0.0, 10.0, 20.0, 30.0], unit='m')
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': edges},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Histogram)

    def test_line_with_error_bars(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        elements = list(result)
        assert isinstance(elements[0], hv.Curve)
        assert isinstance(elements[1], hv.ErrorBars)

    def test_line_with_error_band(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.band)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        elements = list(result)
        assert isinstance(elements[0], hv.Curve)
        assert isinstance(elements[1], hv.Spread)

    def test_line_with_errors_none(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.none)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_points_with_error_bars(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.points, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        elements = list(result)
        assert isinstance(elements[0], hv.Scatter)
        assert isinstance(elements[1], hv.ErrorBars)

    def test_no_variances_never_shows_errors(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_histogram_mode_without_bin_edges_falls_back_to_curve(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.histogram))
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Curve)

    def test_histogram_mode_without_coord_bins_around_indices(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.histogram))
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(dims=['panel'], values=[1.0, 2.0, 3.0], unit='counts')
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Histogram)
        np.testing.assert_array_equal(result.edges, [-0.5, 0.5, 1.5, 2.5])

    def test_line_mode_without_coord_plots_at_indices(self, data_key):
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        data = sc.DataArray(
            sc.array(dims=['panel'], values=[1.0, 2.0, 3.0], unit='counts')
        )
        result = plotter.plot(data, data_key)
        np.testing.assert_array_equal(result.dimension_values(0), [0.0, 1.0, 2.0])

    def test_histogram_mode_with_errors(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.histogram, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        edges = sc.array(dims=['x'], values=[0.0, 10.0, 20.0, 30.0], unit='m')
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': edges},
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        elements = list(result)
        assert isinstance(elements[0], hv.Histogram)
        assert isinstance(elements[1], hv.ErrorBars)

    @pytest.mark.parametrize(
        ('mode', 'errors', 'base_type', 'error_type'),
        [
            (Line1dRenderMode.line, ErrorDisplay.bars, hv.Curve, hv.ErrorBars),
            (Line1dRenderMode.line, ErrorDisplay.band, hv.Curve, hv.Spread),
            (Line1dRenderMode.points, ErrorDisplay.bars, hv.Scatter, hv.ErrorBars),
        ],
    )
    def test_error_elements_match_line_color(
        self, data_key, mode, errors, base_type, error_type
    ):
        params = PlotParams1d(line=Line1dParams(mode=mode, errors=errors))
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = plotter.plot(data, data_key)
        elements = list(result)
        assert isinstance(elements[0], base_type)
        assert isinstance(elements[1], error_type)
        base_color = hv.Store.lookup_options('bokeh', elements[0], 'style').kwargs[
            'color'
        ]
        error_color = hv.Store.lookup_options('bokeh', elements[1], 'style').kwargs[
            'color'
        ]
        assert base_color == error_color
        if error_type is hv.ErrorBars:
            fig = present_figure(plotter, {data_key: data})
            _assert_error_bar_endcaps_colored(fig, {base_color})

    def test_overlaid_sources_get_distinct_matching_colors(self, data_key):
        """Each overlaid source gets a distinct color; its error bars match it."""
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        data_key2 = DataKey(
            workflow_id=data_key.workflow_id,
            source_name='other_source',
            output_name=data_key.output_name,
        )
        plotter.compute({'primary': {data_key: data, data_key2: data}})

        fig = hv.render(plotter.get_cached_state())
        line_colors = [
            r.glyph.line_color
            for r in fig.select(GlyphRenderer)
            if type(r.glyph).__name__ == 'Line'
        ]
        assert len(line_colors) == 2
        assert line_colors[0] != line_colors[1]
        _assert_error_bar_endcaps_colored(fig, set(line_colors))

    def test_error_bars_render_in_several_sessions(
        self, data_key, data_1d_with_variances
    ):
        """One computed element renders, with colored endcaps, in each session.

        The element is computed once and shared by every session. Bokeh lets a
        model belong to only one document, so the element must not hold models.
        """
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        plotter.compute({'primary': {data_key: data_1d_with_variances}})
        presenter = plotter.create_presenter()
        for _ in range(2):
            doc = Document()
            pipe = hv.streams.Pipe(data=plotter.get_cached_state())
            plot = BokehRenderer.instance().get_plot(presenter.present(pipe), doc=doc)
            doc.add_root(plot.state)
            _assert_error_bar_endcaps_colored(plot.state, {_FIRST_CYCLE_COLOR})

    def test_error_bar_endcaps_colored_with_fixed_aspect(
        self, data_key, data_1d_with_variances
    ):
        """A fixed aspect adds sizing hooks without dropping the endcap hook."""
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars),
            plot_aspect=PlotAspect(aspect_type=PlotAspectType.square),
        )
        plotter = plots.LinePlotter.from_params(params)
        fig = present_figure(plotter, {data_key: data_1d_with_variances})
        # Precondition: the fixed aspect is active.
        assert 'change:inner_width' in fig.js_property_callbacks
        _assert_error_bar_endcaps_colored(fig, {_FIRST_CYCLE_COLOR})

    def test_layered_error_free_lines_get_distinct_colors(self, data_key):
        """Error-free lines from independent plotters auto-cycle when layered.

        Without errors no explicit color is set, so HoloViews' cross-overlay
        cycling distinguishes sources even across plotters composed via the
        cell layer mechanism. (Error bars require explicit colors and therefore
        still collide across layers; see the per-plotter coloring limitation.)
        """
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.none)
        )
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        layer_a = plots.LinePlotter.from_params(params)
        layer_a.compute({'primary': {data_key: data}})
        layer_b = plots.LinePlotter.from_params(params)
        layer_b.compute({'primary': {data_key: data}})

        composed = hv.Overlay(
            [layer_a.get_cached_state(), layer_b.get_cached_state()]
        ).collate()
        fig = hv.render(composed)
        line_colors = [
            r.glyph.line_color
            for r in fig.select(GlyphRenderer)
            if type(r.glyph).__name__ == 'Line'
        ]
        assert len(line_colors) == 2
        assert line_colors[0] != line_colors[1]

    def test_error_overlay_renders_responsive(self, data_key):
        """A line+error overlay renders as a responsive (stretch_both) figure."""
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.LinePlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['x'],
                values=[1.0, 2.0, 3.0],
                variances=[0.1, 0.2, 0.3],
                unit='counts',
            ),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        assert isinstance(plotter.plot(data, data_key), hv.Overlay)
        fig = present_figure(plotter, {data_key: data})
        assert fig.sizing_mode == 'stretch_both'

    def test_plot_uses_output_display_name_as_vdim_label(self, line_plotter, data_key):
        """Test that output_display_name is used as the vdim label."""
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = line_plotter.plot(data, data_key, output_display_name='Total counts')
        assert result.vdims[0].label == 'Total counts'

    def test_plot_vdim_label_falls_back_to_values(self, line_plotter, data_key):
        """Test that vdim label falls back to 'values' without output_display_name."""
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        result = line_plotter.plot(data, data_key)
        assert result.vdims[0].label == 'values'


class TestLinePlotterRenderedValues:
    """Exact values, coordinates, units and labels of the rendered 1-D element.

    Type-level checks cannot see a curve drawn from the wrong array, at shifted
    coordinates, or annotated with a unit it was not computed in.
    """

    @pytest.fixture
    def binned_counts(self) -> sc.DataArray:
        """Three 10 ms bins whose variances are exact squares."""
        return sc.DataArray(
            sc.array(
                dims=['tof'],
                values=[1.0, 2.0, 3.0],
                variances=[0.04, 0.09, 0.16],
                unit='counts',
            ),
            coords={
                'tof': sc.array(dims=['tof'], values=[0.0, 10.0, 20.0, 30.0], unit='ms')
            },
        )

    def test_curve_carries_input_values_at_input_coords(self, data_key):
        data = sc.DataArray(
            sc.array(dims=['tof'], values=[1.5, 2.5, 3.5], unit='counts'),
            coords={
                'tof': sc.array(dims=['tof'], values=[10.0, 20.0, 30.0], unit='ms')
            },
        )
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        resolver = plots.TitleResolver(
            output=lambda _: 'Intensity', dim={'tof': 'Time-of-flight'}.get
        )

        plotter.compute({'primary': {data_key: data}}, title_resolver=resolver)

        curve = single_layer(plotter)
        np.testing.assert_array_equal(curve.dimension_values(0), [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(curve.dimension_values(1), [1.5, 2.5, 3.5])
        assert curve.kdims[0].label == 'Time-of-flight'
        assert curve.kdims[0].unit == 'ms'
        assert curve.vdims[0].label == 'Intensity'
        assert curve.vdims[0].unit == 'counts'

    def test_histogram_mode_keeps_bin_edges(self, binned_counts, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.histogram, errors=ErrorDisplay.none)
        )
        element = plots.LinePlotter.from_params(params).plot(binned_counts, data_key)

        # The element stores the N+1 edges and reports the N bin centres.
        np.testing.assert_array_equal(element.data['tof'], [0.0, 10.0, 20.0, 30.0])
        np.testing.assert_array_equal(element.dimension_values(0), [5.0, 15.0, 25.0])
        np.testing.assert_array_equal(element.dimension_values(1), [1.0, 2.0, 3.0])

    def test_line_mode_moves_bin_contents_to_the_bin_centres(
        self, binned_counts, data_key
    ):
        """Binned data drawn as a line sits at the centres, never at the edges.

        Reusing the edges would shift every point half a bin to the left.
        """
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.none)
        )
        curve = plots.LinePlotter.from_params(params).plot(binned_counts, data_key)

        np.testing.assert_array_equal(curve.dimension_values(0), [5.0, 15.0, 25.0])
        np.testing.assert_array_equal(curve.dimension_values(1), [1.0, 2.0, 3.0])

    def test_error_bars_carry_standard_deviations_not_variances(
        self, binned_counts, data_key
    ):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        _, errors = plots.LinePlotter.from_params(params).plot(binned_counts, data_key)

        np.testing.assert_allclose(errors.dimension_values(2), [0.2, 0.3, 0.4])

    def test_histogram_error_bars_sit_at_the_bin_centres(self, binned_counts, data_key):
        """Whiskers annotate bins, so they take the N centres, not the N+1 edges."""
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.histogram, errors=ErrorDisplay.bars)
        )
        histogram, errors = plots.LinePlotter.from_params(params).plot(
            binned_counts, data_key
        )

        np.testing.assert_array_equal(histogram.data['tof'], [0.0, 10.0, 20.0, 30.0])
        np.testing.assert_array_equal(errors.dimension_values(0), [5.0, 15.0, 25.0])
        np.testing.assert_array_equal(errors.dimension_values(1), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(errors.dimension_values(2), [0.2, 0.3, 0.4])


class TestSlicerPlotter:
    """Tests for SlicerPlotter two-stage architecture.

    SlicerPlotter uses a two-stage architecture:
    - compute(): Returns SlicerState with 3D data and pre-computed clim (shared)
    - SlicerPresenter: Handles interactive slicing per-session with kdims
    """

    @pytest.fixture
    def coordinates_3d(self):
        """Create test coordinates for 3D data."""
        x = sc.linspace('x', 0.0, 10.0, num=10, unit='m')
        y = sc.linspace('y', 0.0, 8.0, num=8, unit='m')
        z = sc.linspace('z', 0.0, 5.0, num=5, unit='s')
        return {'x': x, 'y': y, 'z': z}

    @pytest.fixture
    def data_3d(self, coordinates_3d):
        """Create 3D test data."""
        data = sc.DataArray(
            sc.arange('z', 0, 5 * 8 * 10, dtype='float64').fold(
                dim='z', sizes={'z': 5, 'y': 8, 'x': 10}
            ),
            coords=coordinates_3d,
        )
        data.data.unit = 'counts'
        return data

    @pytest.fixture
    def data_3d_no_coords(self):
        """Create 3D test data without coordinates."""
        return sc.DataArray(
            sc.arange('z', 0, 5 * 8 * 10, dtype='float64').fold(
                dim='z', sizes={'z': 5, 'y': 8, 'x': 10}
            ),
            coords={},
        )

    @pytest.fixture
    def slicer_plotter(self):
        """Create SlicerPlotter with linear color scale for easier testing."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        # Use linear scale to avoid NaN masking of zeros in tests
        params.plot_scale.color_scale = PlotScale.linear
        return SlicerPlotter.from_params(params)

    @pytest.fixture
    def slicer_presenter(self, slicer_plotter):
        """Create SlicerPresenter for testing render_slice."""
        return slicer_plotter.create_presenter()

    # === Stage 1: compute() tests ===

    def test_compute_returns_slicer_state(self, slicer_plotter, data_3d, data_key):
        """Test that compute() returns a SlicerState with prepared data and clim."""
        data_dict = {data_key: data_3d}
        slicer_plotter.compute({'primary': data_dict})
        result = slicer_plotter.get_cached_state()

        assert isinstance(result, SlicerState)
        # Data should have same keys
        assert set(result.data.keys()) == set(data_dict.keys())
        # Data should be prepared (converted to float64)
        assert result.data[data_key].dtype == 'float64'
        assert result.clim is not None  # Should have computed clim

    def test_compute_calculates_global_clim(self, data_3d, data_key):
        """Test that compute() pre-calculates color limits from the full 3D data."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        params.plot_scale.color_scale = PlotScale.linear
        plotter = SlicerPlotter.from_params(params)

        data_dict = {data_key: data_3d}
        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # clim should span the full range of data
        expected_min = float(data_3d.values.min())
        expected_max = float(data_3d.values.max())
        assert result.clim == (expected_min, expected_max)

    def test_compute_log_scale_clim_excludes_nonpositive(self, data_3d, data_key):
        """Test that log scale clim excludes zero and negative values."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        params.plot_scale.color_scale = PlotScale.log
        plotter = SlicerPlotter.from_params(params)

        data_dict = {data_key: data_3d}
        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # data_3d starts at 0 (from arange), so min should be > 0
        assert result.clim is not None
        assert result.clim[0] > 0

    # === Stage 2: render_slice() tests (on SlicerPresenter) ===

    def test_render_slice_slices_3d_data(self, slicer_presenter, data_3d):
        """Test that render_slice correctly slices 3D data."""
        z_value = float(data_3d.coords['z'].values[0])
        result = slicer_presenter.render_slice(
            data_3d, clim=None, slice_dim='z', z_value=z_value
        )

        assert isinstance(result, hv.Image)
        expected_slice = data_3d['z', 0]
        np.testing.assert_allclose(result.data['values'], expected_slice.values)

    def test_render_slice_with_different_positions(self, data_3d):
        """Test that different slice positions produce different results."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        params.plot_scale.color_scale = PlotScale.linear
        plotter = SlicerPlotter.from_params(params)
        presenter = plotter.create_presenter()

        z_value_0 = float(data_3d.coords['z'].values[0])
        result_0 = presenter.render_slice(
            data_3d, clim=None, slice_dim='z', z_value=z_value_0
        )

        z_value_2 = float(data_3d.coords['z'].values[2])
        result_2 = presenter.render_slice(
            data_3d, clim=None, slice_dim='z', z_value=z_value_2
        )

        # Values should be different
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(result_0.data['values'], result_2.data['values'])

    @pytest.mark.parametrize('slice_dim', ['z', 'y', 'x'])
    def test_render_slice_along_different_dimensions(
        self, slicer_presenter, data_3d, slice_dim
    ):
        """Test slicing along different dimensions."""
        slice_value = float(data_3d.coords[slice_dim].values[0])
        result = slicer_presenter.render_slice(
            data_3d,
            clim=None,
            slice_dim=slice_dim,
            **{f'{slice_dim}_value': slice_value},
        )

        assert isinstance(result, hv.Image)
        expected = data_3d[slice_dim, 0]
        np.testing.assert_allclose(result.data['values'], expected.values)

    def test_render_slice_uses_provided_clim(self, slicer_presenter, data_3d):
        """Test that render_slice uses the provided clim for consistent color scale."""
        clim = (10.0, 100.0)
        z_value = float(data_3d.coords['z'].values[0])
        result = slicer_presenter.render_slice(
            data_3d, clim=clim, slice_dim='z', z_value=z_value
        )

        # Check that clim is set in options (clim is a 'plot' option, not 'norm')
        plot_opts = hv.Store.lookup_options('bokeh', result, 'plot').kwargs
        assert plot_opts.get('clim') == clim

    def test_render_slice_flatten_mode(self, data_3d):
        """Test that flatten mode works in render_slice."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        params.plot_scale.color_scale = PlotScale.linear
        plotter = SlicerPlotter.from_params(params)
        presenter = plotter.create_presenter()

        # Original data is (z:5, y:8, x:10)
        # Keep x: flatten z,y -> (40, 10)
        result = presenter.render_slice(
            data_3d, clim=None, mode='flatten', slice_dim='x'
        )
        assert isinstance(result, hv.Image | hv.QuadMesh)
        assert result.data['values'].shape == (40, 10)

    def test_flatten_outer_dims_keeps_genuine_2d_coordinate(self, slicer_presenter):
        """Flattening should keep a real 2D coordinate spanning the flattened
        dims, using it for the flattened axis instead of synthesized integer
        indices.
        """
        z = sc.arange('z', 5, dtype='float64', unit='s')
        x = sc.arange('x', 10, dtype='float64', unit='m')
        y_2d = sc.array(
            dims=['z', 'y'],
            values=np.arange(40, dtype='float64').reshape(5, 8) * 2.5 + 100.0,
            unit='m',
        )
        data = sc.DataArray(
            sc.ones(dims=['z', 'y', 'x'], shape=[5, 8, 10], unit='counts'),
            coords={'x': x, 'z': z, 'y': y_2d},
        )

        result = slicer_presenter._flatten_outer_dims(data, keep_dim='x')

        assert 'y' in result.dims
        np.testing.assert_allclose(result.coords['y'].values, y_2d.values.flatten())

    def test_compute_log_scale_masks_zeros(self, data_3d, data_key):
        """Test that log scale masks zeros in compute()."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        params.plot_scale.color_scale = PlotScale.log
        plotter = SlicerPlotter.from_params(params)

        data_dict = {data_key: data_3d}
        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # First value (0) should be NaN in log scale (data_3d starts at 0 from arange)
        prepared_data = result.data[data_key]
        assert np.isnan(prepared_data.values[0, 0, 0])

    # === SlicerPresenter tests ===

    def test_create_presenter_returns_slicer_presenter(self, slicer_plotter):
        """Test that create_presenter returns a SlicerPresenter."""
        presenter = slicer_plotter.create_presenter()
        assert isinstance(presenter, SlicerPresenter)

    def test_presenter_initializes_kdims_from_state(
        self, slicer_plotter, data_3d, data_key
    ):
        """Test that SlicerPresenter creates kdims from SlicerState."""
        data_dict = {data_key: data_3d}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        # DynamicMap should have kdims
        assert dmap.kdims is not None
        assert len(dmap.kdims) == 5  # mode + selector + 3 sliders

    def test_presenter_kdims_with_coords(self, slicer_plotter, data_3d, data_key):
        """Test that presenter kdims use coordinate values when available."""
        data_dict = {data_key: data_3d}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        kdims = dmap.kdims
        assert kdims[0].name == 'mode'
        assert kdims[1].name == 'slice_dim'

        z_dim = next(d for d in kdims if 'z' in d.name)
        assert z_dim.name == 'z_value'  # Uses value not index
        assert z_dim.unit == 's'

    def test_presenter_kdims_without_coords(
        self, slicer_plotter, data_3d_no_coords, data_key
    ):
        """Test that presenter kdims fall back to indices without coordinates."""
        data_dict = {data_key: data_3d_no_coords}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        kdims = dmap.kdims
        z_dim = next(d for d in kdims if 'z' in d.name)
        assert z_dim.name == 'z_index'  # Falls back to index

    def test_presenter_dmap_renders_slice(self, slicer_plotter, data_3d, data_key):
        """Test that presenter's DynamicMap can render slices."""
        data_dict = {data_key: data_3d}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        # Get a slice
        z_value = float(data_3d.coords['z'].values[0])
        y_value = float(data_3d.coords['y'].values[0])
        x_value = float(data_3d.coords['x'].values[0])

        result = dmap['slice', 'z', z_value, y_value, x_value]
        assert isinstance(result, hv.Image)

    def test_presenter_dmap_renders_with_cell_hooks(
        self, slicer_plotter, data_3d, data_key
    ):
        """Cell-attached hooks must not break the slicer's kdim-driven DynamicMap."""
        present_figure_with_cell_hooks(slicer_plotter, {data_key: data_3d})

    def test_presenter_dmap_updates_through_stacked_opts(
        self, slicer_plotter, data_3d, data_key
    ):
        """A pipe update must reach the slice when the DynamicMap is wrapped twice.

        The phone layout's cell places the color bar with one ``.opts()`` and
        attaches its hooks with another; each wraps the DynamicMap once more.
        """
        slicer_plotter.compute({'primary': {data_key: data_3d}})
        pipe = hv.streams.Pipe(data=slicer_plotter.get_cached_state())
        composed = (
            slicer_plotter.create_presenter()
            .present(pipe)
            .opts(hv.opts.Image(colorbar_position='bottom'))
            .opts(hooks=[lambda plot, element: None])
        )
        bokeh_plot = render_to_bokeh(composed)

        slicer_plotter.compute({'primary': {data_key: data_3d * 2.0}})
        pipe.send(slicer_plotter.get_cached_state())

        rendered = bokeh_plot.handles['source'].data['image'][0]
        np.testing.assert_array_equal(rendered, 2.0 * data_3d['z', 0].values)

    # === Edge coordinate tests ===

    def test_edge_coordinates_in_presenter(self, slicer_plotter, data_key):
        """Test handling of edge coordinates in presenter kdims."""
        x_edges = sc.linspace('x', 0.0, 10.0, num=11, unit='m')
        y_edges = sc.linspace('y', 0.0, 8.0, num=9, unit='m')
        z_edges = sc.linspace('z', 0.0, 5.0, num=6, unit='s')

        data = sc.DataArray(
            sc.ones(dims=['z', 'y', 'x'], shape=[5, 8, 10], unit='counts'),
            coords={'x': x_edges, 'y': y_edges, 'z': z_edges},
        )

        data_dict = {data_key: data}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        # For edge coords, slider uses midpoints
        z_kdim = next(d for d in dmap.kdims if 'z' in d.name)
        expected_midpoint = float(sc.midpoints(z_edges, dim='z').values[0])
        assert z_kdim.values[0] == pytest.approx(expected_midpoint)

    def test_2d_dimension_coords_in_presenter(self, slicer_plotter, data_key):
        """Test that 2D dimension coordinates fall back to index-based slider."""
        data = sc.DataArray(
            data=sc.array(
                dims=['z', 'y', 'x'],
                values=np.arange(24).reshape(2, 3, 4).astype('float64'),
                unit='counts',
            ),
        )
        y_2d = sc.array(
            dims=['z', 'y'],
            values=np.arange(6).reshape(2, 3).astype('float64'),
            unit='m',
        )
        data = data.assign_coords(
            {
                'z': sc.array(dims=['z'], values=[0.0, 1.0], unit='s'),
                'y': y_2d,
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0, 3.0], unit='m'),
            }
        )

        data_dict = {data_key: data}
        slicer_plotter.compute({'primary': data_dict})
        state = slicer_plotter.get_cached_state()

        presenter = slicer_plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        y_kdim = next(d for d in dmap.kdims if d.name.startswith('y'))
        assert y_kdim.name == 'y_index'  # Falls back to index


class TestPlotterLabelChanges:
    """Test Plotter label changes with output_name."""

    @pytest.fixture
    def simple_data(self):
        """Create simple 1D data for testing."""
        return sc.DataArray(
            data=sc.array(dims=['x'], values=[1, 2, 3]),
            coords={'x': sc.array(dims=['x'], values=[10, 20, 30])},
        )

    @pytest.fixture
    def data_key_with_output_name(self):
        """Create a test DataKey with output_name."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id, source_name='detector', output_name='roi_current_0'
        )

    def test_label_includes_output_name(self, simple_data, data_key_with_output_name):
        """Test that plot label includes output_name."""
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        data_dict = {data_key_with_output_name: simple_data}

        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # Result should have label that includes output_name
        # Label format: "detector/roi_current_0"
        assert hasattr(result, 'label')
        assert 'detector' in result.label
        assert 'roi_current_0' in result.label


class TestPlotterOverlayMode:
    """Test Plotter overlay mode changes."""

    @pytest.fixture
    def simple_data_1(self):
        """Create simple 1D data for testing."""
        return sc.DataArray(
            data=sc.array(dims=['x'], values=[1, 2, 3]),
            coords={'x': sc.array(dims=['x'], values=[10, 20, 30])},
        )

    @pytest.fixture
    def simple_data_2(self):
        """Create another simple 1D data for testing."""
        return sc.DataArray(
            data=sc.array(dims=['x'], values=[4, 5, 6]),
            coords={'x': sc.array(dims=['x'], values=[10, 20, 30])},
        )

    @pytest.fixture
    def data_key_1(self):
        """Create first test DataKey."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id, source_name='detector', output_name='roi_current_0'
        )

    @pytest.fixture
    def data_key_2(self):
        """Create second test DataKey."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id, source_name='detector', output_name='roi_current_1'
        )

    def test_overlay_mode_with_single_item(self, simple_data_1, data_key_1):
        """Test that overlay mode returns Overlay even with single item."""
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode='overlay'))
        plotter = plots.LinePlotter.from_params(params)
        data_dict = {data_key_1: simple_data_1}

        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # Should return Overlay, not raw Curve
        assert isinstance(result, hv.Overlay)
        # Should contain one element
        assert len(result) == 1

    def test_overlay_mode_with_multiple_items(
        self, simple_data_1, simple_data_2, data_key_1, data_key_2
    ):
        """Test that overlay mode combines multiple plots into Overlay."""
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode='overlay'))
        plotter = plots.LinePlotter.from_params(params)
        data_dict = {data_key_1: simple_data_1, data_key_2: simple_data_2}

        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        # Should return Overlay
        assert isinstance(result, hv.Overlay)
        # Should contain two elements
        assert len(result) == 2

    def test_layout_mode_with_single_item_returns_layout(
        self, simple_data_1, data_key_1
    ):
        """Layout mode always produces a Layout, even for a single item.

        This keeps "produces a Layout" a config-time property (mode only, not
        the runtime source count), which cell composition relies on.
        """
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode='layout'))
        plotter = plots.LinePlotter.from_params(params)
        data_dict = {data_key_1: simple_data_1}

        plotter.compute({'primary': data_dict})
        result = plotter.get_cached_state()

        assert isinstance(result, hv.Layout)
        assert len(result) == 1
        assert isinstance(next(iter(result)), hv.Curve)

    def test_layout_mode_applies_aspect_hook_to_every_subfigure(
        self, simple_data_1, simple_data_2, data_key_1, data_key_2
    ):
        """A non-free aspect must reach every sub-figure of a layout-mode plot.

        The frame-aspect hook is declared per element type by the plotter, so it
        lands on each figure of the rendered Layout, attaching the CustomJS that
        letterboxes the frame. Regression: detector images (square + layout)
        collapsed to zero height when the hook only ran on a single shared
        figure and was skipped for Layouts.
        """
        from bokeh.models import Plot

        from ess.livedata.dashboard.plot_params import (
            LayoutParams,
            PlotAspect,
            PlotAspectType,
        )

        params = PlotParams1d(
            layout=LayoutParams(combine_mode='layout'),
            plot_aspect=PlotAspect(aspect_type=PlotAspectType.square),
        )
        plotter = plots.LinePlotter.from_params(params)
        plotter.compute(
            {'primary': {data_key_1: simple_data_1, data_key_2: simple_data_2}}
        )
        result = plotter.get_cached_state()
        assert isinstance(result, hv.Layout)

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=result)
        state = render_to_bokeh(presenter.present(pipe)).state

        figures = [m for m in state.references() if isinstance(m, Plot)]
        assert len(figures) == 2
        assert all(fig.sizing_mode == 'stretch_both' for fig in figures)
        assert all('change:inner_width' in fig.js_property_callbacks for fig in figures)

    def test_empty_data_returns_no_data_text(self):
        """Test that empty data returns 'No data' text element in overlay mode."""
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode='overlay'))
        plotter = plots.LinePlotter.from_params(params)
        data_dict = {}

        plotter.compute(data_dict)
        result = plotter.get_cached_state()

        # With overlay mode and empty data, returns Overlay containing Text
        assert isinstance(result, hv.Overlay)
        assert len(result) == 1
        # First element should be Text
        text_element = next(iter(result))
        assert isinstance(text_element, hv.Text)
        assert 'No data' in str(text_element.data)

    def test_empty_data_returns_no_data_text_layout_mode(self):
        """Test that empty data returns 'No data' text element in layout mode."""
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode='layout'))
        plotter = plots.LinePlotter.from_params(params)
        data_dict = {}

        plotter.compute(data_dict)
        result = plotter.get_cached_state()

        # Layout mode always wraps in a Layout, even the 'No data' placeholder.
        assert isinstance(result, hv.Layout)
        text_element = next(iter(result))
        assert isinstance(text_element, hv.Text)
        assert 'No data' in str(text_element.data)


class TestRenderErrorPlaceholder:
    """A failed render must not change the container type of the frame.

    The session's DynamicMap holds one container type per plotter; a bare
    error placeholder next to Overlay/Layout frames wedges it permanently and
    the cell never updates again (#1193).
    """

    @pytest.fixture
    def poison_data(self):
        """Data a LinePlotter cannot render: a Curve needs 1-D input."""
        return sc.DataArray(sc.array(dims=['x', 'y'], values=[[1.0], [2.0]]))

    @pytest.mark.parametrize(
        ('combine_mode', 'container'),
        [('overlay', hv.Overlay), ('layout', hv.Layout)],
    )
    def test_error_placeholder_uses_same_container_as_data(
        self, data_key, poison_data, combine_mode, container
    ):
        from ess.livedata.dashboard.plot_params import LayoutParams

        params = PlotParams1d(layout=LayoutParams(combine_mode=combine_mode))
        plotter = plots.LinePlotter.from_params(params)

        plotter.compute({'primary': {data_key: poison_data}})
        result = plotter.get_cached_state()

        assert isinstance(result, container)
        text_element = next(iter(result))
        assert isinstance(text_element, hv.Text)
        assert 'Error' in str(text_element.data)

    def test_rendered_plot_survives_error_frame_and_recovers(
        self, data_key, poison_data
    ):
        """A rendered session shows the error, then data again.

        The wedge lives in the rendered plot's frame pull (``get_plot_frame``
        caches each frame into the DynamicMap): with a bare-Text placeholder
        the error frame raised there, and the cell never updated again.
        """
        good = {
            data_key: sc.DataArray(
                sc.array(dims=['x'], values=[1.0, 2.0]),
                coords={'x': sc.array(dims=['x'], values=[0.0, 1.0])},
            )
        }
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute({'primary': good})
        pipe = hv.streams.Pipe(data=plotter.get_cached_state())
        dmap = plotter.create_presenter().present(pipe)
        plot = render_to_bokeh(dmap)

        plotter.compute({'primary': {data_key: poison_data}})
        pipe.send(plotter.get_cached_state())
        (error_frame,) = plot.current_frame
        assert isinstance(error_frame, hv.Text)

        plotter.compute({'primary': good})
        pipe.send(plotter.get_cached_state())
        (recovered_frame,) = plot.current_frame
        assert isinstance(recovered_frame, hv.Curve)


class TestOverlayUnitConsistency:
    """Layers sharing one figure must share one unit per axis.

    Bokeh labels an axis from the first layer alone. A layer computed in another
    unit is then drawn unscaled against a label that does not describe it: on a
    ``ms`` axis an identical ``ns`` spectrum collapses onto the origin, with
    nothing on the plot to say so.
    """

    def _overlay(self, first: sc.DataArray, second: sc.DataArray) -> hv.Overlay:
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute(
            {
                'primary': {
                    make_data_key('monitor0'): first,
                    make_data_key('monitor1'): second,
                }
            }
        )
        return plotter.get_cached_state()

    @pytest.mark.xfail(
        reason='#870: coordinate units are never reconciled across layers. A fix '
        'that converts to a common unit flips this test; one that rejects the '
        'mismatch outright must replace it.',
        strict=True,
    )
    def test_layers_share_one_coordinate_unit(self):
        """Two spectra covering the same 20 ms, one of them expressed in ns."""
        overlay = self._overlay(
            sc.DataArray(
                sc.array(dims=['tof'], values=[1.0, 2.0], unit='counts'),
                coords={
                    'tof': sc.array(dims=['tof'], values=[0.0, 10.0, 20.0], unit='ms')
                },
            ),
            sc.DataArray(
                sc.array(dims=['tof'], values=[3.0, 4.0], unit='counts'),
                coords={
                    'tof': sc.array(dims=['tof'], values=[0.0, 1.0e7, 2.0e7], unit='ns')
                },
            ),
        )

        assert len({element.kdims[0].unit for element in overlay}) == 1

    @pytest.mark.xfail(
        reason='#870: value units are never reconciled across layers, so a '
        'counts/s layer is drawn unscaled against a counts axis.',
        strict=True,
    )
    def test_layers_share_one_value_unit(self):
        coord = sc.array(dims=['tof'], values=[0.0, 10.0, 20.0], unit='ms')
        overlay = self._overlay(
            sc.DataArray(
                sc.array(dims=['tof'], values=[1.0, 2.0], unit='counts'),
                coords={'tof': coord},
            ),
            sc.DataArray(
                sc.array(dims=['tof'], values=[3.0, 4.0], unit='counts/s'),
                coords={'tof': coord},
            ),
        )

        assert len({element.vdims[0].unit for element in overlay}) == 1


class TestBarsPlotter:
    """Tests for BarsPlotter with 0D data."""

    @pytest.fixture
    def bars_plotter(self):
        """Create a BarsPlotter instance with default settings."""
        from ess.livedata.dashboard.plot_params import PlotParamsBars

        return plots.BarsPlotter.from_params(PlotParamsBars())

    @pytest.fixture
    def horizontal_bars_plotter(self):
        """Create a BarsPlotter instance with horizontal bars."""
        from ess.livedata.dashboard.plot_params import BarOrientation, PlotParamsBars

        return plots.BarsPlotter.from_params(
            PlotParamsBars(orientation=BarOrientation(horizontal=True))
        )

    @pytest.fixture
    def scalar_data(self):
        """Create 0D scalar data for testing."""
        return sc.DataArray(sc.scalar(42.0, unit='counts'))

    def test_plot_creates_bars_element(self, bars_plotter, scalar_data, data_key):
        """Test that BarsPlotter creates hv.Bars from 0D data."""
        result = bars_plotter.plot(scalar_data, data_key)
        assert isinstance(result, hv.Bars)

    def test_plot_contains_correct_value(self, bars_plotter, scalar_data, data_key):
        """Test that the bar contains the correct scalar value."""
        result = bars_plotter.plot(scalar_data, data_key)
        # Extract the data from the Bars element (pandas DataFrame)
        bar_data = result.data
        assert len(bar_data) == 1
        # The vdims column is named after output_name
        assert bar_data[data_key.output_name].iloc[0] == 42.0

    def test_plot_uses_source_name_as_default_label(
        self, bars_plotter, scalar_data, data_key
    ):
        """Test that the bar is labeled with source_name when no title resolver."""
        result = bars_plotter.plot(scalar_data, data_key)
        bar_data = result.data
        assert data_key.source_name in bar_data['source'].iloc[0]

    def test_plot_uses_source_display_name_when_provided(
        self, bars_plotter, scalar_data, data_key
    ):
        """Test that the bar uses the provided display name."""
        result = bars_plotter.plot(
            scalar_data, data_key, source_display_name='My Title'
        )
        bar_data = result.data
        assert bar_data['source'].iloc[0] == 'My Title'

    def test_plot_uses_output_name_as_vdims(self, bars_plotter, scalar_data):
        """Test that output_name is used as the vdims column name."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        data_key = DataKey(
            workflow_id=workflow_id, source_name='detector', output_name='roi_sum'
        )

        result = bars_plotter.plot(scalar_data, data_key)
        bar_data = result.data
        # output_name is used as the column name for values
        assert 'roi_sum' in bar_data.columns
        assert bar_data['roi_sum'].iloc[0] == 42.0

    def test_plot_uses_output_display_name_as_vdim_label(
        self, bars_plotter, scalar_data, data_key
    ):
        """Test that output_display_name is used as the vdim label."""
        result = bars_plotter.plot(scalar_data, data_key, output_display_name='I(d)')
        vdim = result.vdims[0]
        assert vdim.label == 'I(d)'

    def test_vertical_bars_default(self, bars_plotter, scalar_data, data_key):
        """Test that bars are vertical by default (rendered as VBar glyphs)."""
        fig = present_figure(bars_plotter, {data_key: scalar_data})
        glyphs = {type(gr.glyph).__name__ for gr in fig.select({'type': GlyphRenderer})}
        assert 'VBar' in glyphs
        assert 'HBar' not in glyphs

    def test_horizontal_bars_option(
        self, horizontal_bars_plotter, scalar_data, data_key
    ):
        """Test that the horizontal option inverts axes (rendered as HBar glyphs)."""
        fig = present_figure(horizontal_bars_plotter, {data_key: scalar_data})
        glyphs = {type(gr.glyph).__name__ for gr in fig.select({'type': GlyphRenderer})}
        assert 'HBar' in glyphs
        assert 'VBar' not in glyphs

    def test_rejects_2d_data(self, bars_plotter, data_key):
        """Test that BarsPlotter rejects data with more than one dim."""
        data_2d = sc.DataArray(sc.zeros(dims=['y', 'x'], shape=[2, 3]))
        with pytest.raises(ValueError, match="Expected 0D or 1D data"):
            bars_plotter.plot(data_2d, data_key)

    def test_call_with_multiple_sources(self, bars_plotter):
        """Test __call__ with multiple 0D data sources creates multiple bars."""
        from ess.livedata.dashboard.plot_params import LayoutParams, PlotParamsBars

        plotter = plots.BarsPlotter.from_params(
            PlotParamsBars(layout=LayoutParams(combine_mode='layout'))
        )

        workflow_id = WorkflowId(
            instrument='test',
            name='test',
            version=1,
        )
        key1 = DataKey(
            workflow_id=workflow_id,
            source_name='source1',
            output_name='counts',
        )
        key2 = DataKey(
            workflow_id=workflow_id,
            source_name='source2',
            output_name='counts',
        )

        data = {
            key1: sc.DataArray(sc.scalar(10.0, unit='counts')),
            key2: sc.DataArray(sc.scalar(20.0, unit='counts')),
        }

        plotter.compute({'primary': data})
        result = plotter.get_cached_state()
        # With layout mode and 2 sources, should return Layout
        assert isinstance(result, hv.Layout)
        assert len(result) == 2

    def test_renders_to_bokeh(self, bars_plotter, scalar_data, data_key):
        """Test that bars can be rendered to Bokeh."""
        result = bars_plotter.plot(scalar_data, data_key)
        render_to_bokeh(result)


class TestBarsPlotterScalarOverlay:
    """Overlaid 0D sources: one element, and so one glyph renderer, for all bars."""

    @pytest.fixture
    def plotter(self):
        return plots.BarsPlotter.from_params(PlotParamsBars())

    @pytest.fixture
    def data(self):
        return {
            make_data_key(f'bank{i}'): sc.DataArray(sc.scalar(10.0 * i, unit='counts'))
            for i in range(3)
        }

    def test_sources_are_bars_of_one_renderer(self, plotter, data):
        fig, _ = _render(plotter, data)
        (renderer,) = fig.select({'type': GlyphRenderer})
        assert list(renderer.data_source.data['source']) == ['bank0', 'bank1', 'bank2']
        assert list(renderer.data_source.data['test_result']) == [0.0, 10.0, 20.0]

    def test_sources_get_distinct_colors_in_cycle_order(self, plotter, data):
        fig, _ = _render(plotter, data)
        (renderer,) = fig.select({'type': GlyphRenderer})
        colors = hv.Cycle.default_cycles["default_colors"]
        assert list(renderer.data_source.data['color']) == colors[:3]

    def test_bars_are_labeled_by_source_display_name(self, plotter, data):
        resolver = plots.TitleResolver(source=str.upper)
        plotter.compute({PRIMARY: data}, title_resolver=resolver)
        (bars,) = plotter.get_cached_state()
        assert list(bars.dimension_values('source')) == ['BANK0', 'BANK1', 'BANK2']

    def test_tooltips_show_source_and_value_but_not_the_color(self, plotter, data):
        fig, _ = _render(plotter, data)
        (hover,) = fig.select({'type': HoverTool})
        assert [name for name, _ in hover.tooltips] == [
            'source',
            hv.Dimension('test_result', unit='counts').pprint_label,
        ]

    def test_values_update_on_next_compute(self, plotter, data):
        fig, pipe = _render(plotter, data)
        updated = {key: da * 2.0 for key, da in data.items()}
        plotter.compute({PRIMARY: updated})
        pipe.send(plotter.get_cached_state())
        (renderer,) = fig.select({'type': GlyphRenderer})
        assert list(renderer.data_source.data['test_result']) == [0.0, 20.0, 40.0]

    def test_added_source_appears_on_next_compute(self, plotter, data):
        first, *_ = data
        fig, pipe = _render(plotter, {first: data[first]})
        plotter.compute({PRIMARY: data})
        pipe.send(plotter.get_cached_state())
        (renderer,) = fig.select({'type': GlyphRenderer})
        assert list(renderer.data_source.data['source']) == ['bank0', 'bank1', 'bank2']
        assert fig.x_range.factors == ['bank0', 'bank1', 'bank2']


class TestTablePlotter:
    """Tests for TablePlotter with 0D data."""

    @pytest.fixture
    def table_plotter(self):
        from ess.livedata.dashboard.plot_params import PlotParamsTable
        from ess.livedata.dashboard.table_plotter import TablePlotter

        return TablePlotter.from_params(PlotParamsTable())

    @staticmethod
    def _key(source: str, output: str) -> DataKey:
        workflow_id = WorkflowId(instrument='test', name='test', version=1)
        return DataKey(
            workflow_id=workflow_id,
            source_name=source,
            output_name=output,
        )

    def test_single_source_produces_single_table(self, table_plotter):
        key = self._key('bank0', 'counts')
        table_plotter.compute(
            {'primary': {key: sc.DataArray(sc.scalar(42.0, unit='counts'))}}
        )
        result = table_plotter.get_cached_state()
        assert isinstance(result, hv.Table)
        assert list(result.data['source']) == ['bank0']
        assert list(result.data['counts']) == [42.0]

    def test_multiple_sources_become_rows_of_one_table(self, table_plotter):
        data = {
            self._key('bank0', 'counts'): sc.DataArray(sc.scalar(10.0, unit='counts')),
            self._key('bank1', 'counts'): sc.DataArray(sc.scalar(20.0, unit='counts')),
            self._key('bank2', 'counts'): sc.DataArray(sc.scalar(30.0, unit='counts')),
        }
        table_plotter.compute({'primary': data})
        result = table_plotter.get_cached_state()
        assert isinstance(result, hv.Table)
        assert list(result.data['source']) == ['bank0', 'bank1', 'bank2']
        assert list(result.data['counts']) == [10.0, 20.0, 30.0]

    def test_column_unit_and_label_from_resolver(self, table_plotter):
        from ess.livedata.dashboard.plots import TitleResolver

        key = self._key('raw_source', 'raw_output')
        resolver = TitleResolver(
            source=lambda _: 'Bank 0', output=lambda _: 'Total counts'
        )
        table_plotter.compute(
            {'primary': {key: sc.DataArray(sc.scalar(42.0, unit='counts'))}},
            title_resolver=resolver,
        )
        result = table_plotter.get_cached_state()
        assert list(result.data['source']) == ['Bank 0']
        vdim = result.vdims[0]
        assert vdim.label == 'Total counts'
        assert vdim.unit == 'counts'

    def test_homogeneous_units_share_value_column_header(self, table_plotter):
        # When every row carries the same unit, it belongs in the value-column
        # header and there is no dedicated unit column.
        data = {
            self._key('bank0', 'counts'): sc.DataArray(sc.scalar(10.0, unit='counts')),
            self._key('bank1', 'counts'): sc.DataArray(sc.scalar(20.0, unit='counts')),
        }
        table_plotter.compute({'primary': data})
        result = table_plotter.get_cached_state()
        assert [d.name for d in result.vdims] == ['counts']
        assert result.vdims[0].unit == 'counts'

    def test_heterogeneous_units_get_dedicated_column(self, table_plotter):
        # Device data forwarded by the timeseries service shares an output_name
        # but not a unit; mixed units move into a dedicated 'unit' column and the
        # value-column header carries no unit.
        data = {
            self._key('motor', 'delta'): sc.DataArray(sc.scalar(45.5, unit='deg')),
            self._key('temperature', 'delta'): sc.DataArray(sc.scalar(298.0, unit='K')),
        }
        table_plotter.compute({'primary': data})
        result = table_plotter.get_cached_state()
        assert [d.name for d in result.vdims] == ['delta', 'unit']
        assert result.vdims[0].unit is None
        assert list(result.data['source']) == ['motor', 'temperature']
        assert list(result.data['delta']) == [45.5, 298.0]
        assert list(result.data['unit']) == ['deg', 'K']

    def test_unit_column_keeps_string_formatter(self, table_plotter):
        from bokeh.models import DataTable, ScientificFormatter, StringFormatter

        data = {
            self._key('motor', 'delta'): sc.DataArray(sc.scalar(45.5, unit='deg')),
            self._key('temperature', 'delta'): sc.DataArray(sc.scalar(298.0, unit='K')),
        }
        fig = present_figure(table_plotter, data)
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        by_field = {c.field: c.formatter for c in table.columns}
        assert isinstance(by_field['delta'], ScientificFormatter)
        # The unit column is a plain string column, not a numeric one.
        assert isinstance(by_field['unit'], StringFormatter)
        assert not isinstance(by_field['unit'], ScientificFormatter)

    def test_rejects_2d_data(self, table_plotter):
        key = self._key('bank0', 'counts')
        data_2d = sc.DataArray(sc.zeros(dims=['y', 'x'], shape=[2, 3]))
        table_plotter.compute({'primary': {key: data_2d}})
        # Errors are surfaced in-band as a Text element, matching other plotters.
        assert isinstance(table_plotter.get_cached_state(), hv.Text)

    def test_1d_data_gives_a_row_per_source_and_entry(self, table_plotter):
        data = {
            self._key('bank0', 'counts'): _per_roi([0, 3], values=[1.0, 2.0]),
            self._key('bank1', 'counts'): _per_roi([0], values=[3.0]),
        }
        table_plotter.compute({'primary': data})
        result = table_plotter.get_cached_state()
        assert [d.name for d in result.kdims] == ['source', 'roi']
        assert list(result.data['source']) == ['bank0', 'bank0', 'bank1']
        assert list(result.data['roi']) == ['0', '3', '0']
        assert list(result.data['counts']) == [1.0, 2.0, 3.0]
        assert result.vdims[0].unit == 'counts'

    def test_1d_data_without_entries_keeps_a_row_for_the_source(self, table_plotter):
        key = self._key('bank0', 'counts')
        table_plotter.compute({'primary': {key: _per_roi([], values=[])}})
        result = table_plotter.get_cached_state()
        assert list(result.data['source']) == ['bank0']
        assert list(result.data['roi']) == ['no roi']
        assert np.isnan(result.data['counts'][0])

    def test_1d_entry_labels_keep_string_formatter(self, table_plotter):
        from bokeh.models import DataTable, ScientificFormatter, StringFormatter

        fig = present_figure(
            table_plotter, {self._key('bank0', 'counts'): _per_roi([0, 3])}
        )
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        by_field = {c.field: c.formatter for c in table.columns}
        assert isinstance(by_field['counts'], ScientificFormatter)
        assert isinstance(by_field['roi'], StringFormatter)
        assert not isinstance(by_field['roi'], ScientificFormatter)

    def test_bin_edge_coord_labels_rows_by_midpoint(self, table_plotter):
        key = self._key('bank0', 'counts')
        table_plotter.compute({'primary': {key: _with_edges()}})
        result = table_plotter.get_cached_state()
        assert list(result.data['x']) == ['1.0', '3.0']
        assert list(result.data['counts']) == [1.0, 2.0]

    def test_rejects_sources_with_different_dims(self, table_plotter):
        data = {
            self._key('bank0', 'counts'): _per_roi([0]),
            self._key('bank1', 'counts'): sc.DataArray(sc.scalar(1.0, unit='counts')),
        }
        table_plotter.compute({'primary': data})
        assert isinstance(table_plotter.get_cached_state(), hv.Text)

    def test_empty_data_shows_no_data(self, table_plotter):
        table_plotter.compute({'primary': {}})
        assert isinstance(table_plotter.get_cached_state(), hv.Text)

    def test_renders_single_datatable(self, table_plotter):
        from bokeh.models import DataTable

        data = {
            self._key('bank0', 'counts'): sc.DataArray(sc.scalar(10.0, unit='counts')),
            self._key('bank1', 'counts'): sc.DataArray(sc.scalar(20.0, unit='counts')),
        }
        fig = present_figure(table_plotter, data)
        tables = [m for m in fig.references() if isinstance(m, DataTable)]
        assert len(tables) == 1

    @staticmethod
    def _plotter(**fmt):
        from ess.livedata.dashboard.plot_params import (
            PlotParamsTable,
            TableFormatParams,
        )
        from ess.livedata.dashboard.table_plotter import TablePlotter

        return TablePlotter.from_params(
            PlotParamsTable(format=TableFormatParams(**fmt))
        )

    def _value_columns(self, plotter, output='counts'):
        from bokeh.models import DataTable

        da = sc.DataArray(sc.scalar(10.0, unit='counts'))
        data = {self._key('bank0', output): da}
        fig = present_figure(plotter, data)
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        return [c for c in table.columns if c.field != 'source'], table

    def test_value_columns_use_scientific_formatter(self, table_plotter):
        from bokeh.models import DataTable, ScientificFormatter, StringFormatter

        data = {
            self._key('bank0', 'counts'): sc.DataArray(sc.scalar(10.0, unit='counts')),
        }
        fig = present_figure(table_plotter, data)
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        by_field = {c.field: c.formatter for c in table.columns}
        assert isinstance(by_field['counts'], ScientificFormatter)
        # The source (index) column stays a plain string column.
        assert isinstance(by_field['source'], StringFormatter)
        assert not isinstance(by_field['source'], ScientificFormatter)

    def test_value_columns_are_right_aligned(self):
        columns, _ = self._value_columns(self._plotter())
        assert all(c.formatter.text_align == 'right' for c in columns)

    def test_default_precision_is_three(self):
        columns, _ = self._value_columns(self._plotter())
        assert columns[0].formatter.precision == 3

    def test_decimal_notation_uses_fixed_point_formatter(self):
        from bokeh.models import NumberFormatter

        from ess.livedata.dashboard.plot_params import TableNotation

        columns, _ = self._value_columns(
            self._plotter(notation=TableNotation.decimal, precision=2)
        )
        fmt = columns[0].formatter
        assert isinstance(fmt, NumberFormatter)
        assert fmt.format == '0.00'

    def test_decimal_notation_zero_precision_drops_decimals(self):
        from ess.livedata.dashboard.plot_params import TableNotation

        columns, _ = self._value_columns(
            self._plotter(notation=TableNotation.decimal, precision=0)
        )
        assert columns[0].formatter.format == '0'

    def test_compact_notation_uses_abbreviated_formatter(self):
        from bokeh.models import NumberFormatter

        from ess.livedata.dashboard.plot_params import TableNotation

        columns, _ = self._value_columns(
            self._plotter(notation=TableNotation.compact, precision=1)
        )
        fmt = columns[0].formatter
        assert isinstance(fmt, NumberFormatter)
        assert fmt.format == '0.0a'

    def test_negative_precision_rounds_magnitude_in_decimal_mode(self):
        from ess.livedata.dashboard.plot_params import TableNotation

        plotter = self._plotter(notation=TableNotation.decimal, precision=-3)
        plotter.compute(
            {
                'primary': {
                    self._key('bank0', 'counts'): sc.DataArray(
                        sc.scalar(140235.0, unit='counts')
                    )
                }
            }
        )
        result = plotter.get_cached_state()
        assert list(result.data['counts']) == [140000.0]

    def test_negative_precision_ignored_outside_decimal_mode(self):
        from ess.livedata.dashboard.plot_params import TableNotation

        plotter = self._plotter(notation=TableNotation.scientific, precision=-3)
        plotter.compute(
            {
                'primary': {
                    self._key('bank0', 'counts'): sc.DataArray(
                        sc.scalar(140235.0, unit='counts')
                    )
                }
            }
        )
        result = plotter.get_cached_state()
        # Value is untouched; rounding only applies to decimal notation.
        assert list(result.data['counts']) == [140235.0]

    def test_scientific_notation_forces_scientific(self):
        from bokeh.models import ScientificFormatter

        from ess.livedata.dashboard.plot_params import TableNotation

        columns, _ = self._value_columns(
            self._plotter(notation=TableNotation.scientific, precision=2)
        )
        fmt = columns[0].formatter
        assert isinstance(fmt, ScientificFormatter)
        assert fmt.precision == 2
        # Equal power limits leave no fixed-point window: always scientific.
        assert fmt.power_limit_low == fmt.power_limit_high == 0

    def test_formatter_applied_to_columns_with_special_characters(self):
        # Output names with special characters are sanitized into different
        # Bokeh column fields; the formatter must still reach them.
        from bokeh.models import ScientificFormatter

        columns, _ = self._value_columns(self._plotter(), output='I(Q)')
        assert len(columns) == 1
        assert isinstance(columns[0].formatter, ScientificFormatter)

    def test_formatter_persists_across_streaming_updates(self):
        # HoloViews rebuilds every column on each streaming update without
        # re-running hooks; the configured formatter must survive rather than
        # reverting to the default comma-grouped NumberFormatter.
        from bokeh.models import DataTable, ScientificFormatter

        plotter = self._plotter()
        plotter.compute(
            {
                'primary': {
                    self._key('bank0', 'counts'): sc.DataArray(
                        sc.scalar(10.0, unit='counts')
                    )
                }
            }
        )
        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=plotter.get_cached_state())
        bokeh_plot = render_to_bokeh(presenter.present(pipe))

        # Stream a new value, triggering update_frame's column rebuild.
        plotter.compute(
            {
                'primary': {
                    self._key('bank0', 'counts'): sc.DataArray(
                        sc.scalar(12345.0, unit='counts')
                    )
                }
            }
        )
        pipe.send(plotter.get_cached_state())

        table = next(
            m for m in bokeh_plot.state.references() if isinstance(m, DataTable)
        )
        counts = next(c for c in table.columns if c.field == 'counts')
        assert isinstance(counts.formatter, ScientificFormatter)
        assert counts.formatter.text_align == 'right'

    def _widths(self, plotter, sources, values, output='counts'):
        from bokeh.models import DataTable

        data = {
            self._key(source, output): sc.DataArray(sc.scalar(value, unit='counts'))
            for source, value in zip(sources, values, strict=True)
        }
        fig = present_figure(plotter, data)
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        return {c.field: c.width for c in table.columns}

    def test_columns_keep_their_width_instead_of_filling_the_widget(
        self, table_plotter
    ):
        # Bokeh's default 'force_fit' stretches every column to an equal share of
        # the widget, which is what made short values sit in half-empty cells.
        from bokeh.models import DataTable

        data = {self._key('bank0', 'counts'): sc.DataArray(sc.scalar(10.0))}
        fig = present_figure(table_plotter, data)
        table = next(m for m in fig.references() if isinstance(m, DataTable))
        assert table.autosize_mode == 'none'

    def test_source_column_width_follows_longest_source_name(self, table_plotter):
        narrow = self._widths(table_plotter, ['b0', 'b1'], [1.0, 2.0])
        wide = self._widths(table_plotter, ['bank_with_a_long_name', 'b1'], [1.0, 2.0])
        assert wide['source'] > narrow['source']

    def test_column_width_covers_the_header(self, table_plotter):
        # Source names shorter than the 'Source' header leave the column at the
        # width the header needs.
        tiny = self._widths(table_plotter, ['a'], [1.0])
        small = self._widths(table_plotter, ['abcde'], [1.0])
        assert tiny['source'] == small['source']

    def test_bounded_notation_width_is_independent_of_magnitude(self):
        from ess.livedata.dashboard.plot_params import TableNotation

        for notation in (
            TableNotation.auto,
            TableNotation.scientific,
            TableNotation.compact,
        ):
            plotter = self._plotter(notation=notation, precision=2)
            small = self._widths(plotter, ['b0'], [1.0])
            large = self._widths(plotter, ['b0'], [1.2e12])
            assert small['counts'] == large['counts']

    def test_decimal_notation_width_grows_with_magnitude(self):
        # Decimal notation spells out every digit, so the column has to follow
        # the data -- it is the one notation without a bounded width.
        from ess.livedata.dashboard.plot_params import TableNotation

        plotter = self._plotter(notation=TableNotation.decimal, precision=2)
        small = self._widths(plotter, ['b0'], [1.0])
        large = self._widths(plotter, ['b0'], [1.2e12])
        assert large['counts'] > small['counts']

    def test_precision_widens_value_column(self):
        from ess.livedata.dashboard.plot_params import TableNotation

        # A short output name keeps the header from setting the column width.
        coarse = self._widths(
            self._plotter(notation=TableNotation.scientific, precision=1),
            ['b0'],
            [1.0],
            output='c',
        )
        fine = self._widths(
            self._plotter(notation=TableNotation.scientific, precision=6),
            ['b0'],
            [1.0],
            output='c',
        )
        assert fine['c'] > coarse['c']


class TestOverlay1DPlotter:
    """Tests for Overlay1DPlotter with 2D data."""

    @pytest.fixture
    def overlay_plotter(self):
        """Create an Overlay1DPlotter instance."""
        return plots.Overlay1DPlotter.from_params(PlotParams1d())

    def test_bin_edge_coord_labels_curves_by_midpoint(self, overlay_plotter, data_key):
        data = sc.DataArray(
            sc.ones(dims=['x', 'toa'], shape=[2, 3], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[0.0, 2.0, 4.0], unit='m')},
        )
        result = overlay_plotter.plot(data, data_key)
        assert [curve.label for curve in result] == ['x=1.0', 'x=3.0']

    def test_time_as_first_dim_is_sliced_like_any_other(
        self, overlay_plotter, data_key
    ):
        """A ToNXlog-style ``(time, x)`` array gives one curve per time."""
        data = sc.DataArray(
            sc.array(dims=['time', 'x'], values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            coords={
                'time': sc.array(dims=['time'], values=[0, 1], unit=None),
                'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m'),
            },
        )
        result = overlay_plotter.plot(data, data_key)
        assert [curve.label for curve in result] == ['time=0', 'time=1']
        assert list(result)[-1].dimension_values(1).tolist() == [4.0, 5.0, 6.0]

    @pytest.fixture
    def data_2d_with_roi_coord(self):
        """Create 2D data with roi coordinate (like stacked ROI spectra)."""
        return sc.DataArray(
            sc.array(
                dims=['roi', 'toa'],
                values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 3, 5], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0, 30.0], unit='us'),
            },
        )

    @pytest.fixture
    def data_2d_no_first_coord(self):
        """Create 2D data without coordinate for first dimension."""
        return sc.DataArray(
            sc.array(
                dims=['row', 'col'],
                values=[[1.0, 2.0], [3.0, 4.0]],
                unit='counts',
            ),
            coords={
                'col': sc.array(dims=['col'], values=[10.0, 20.0], unit='m'),
            },
        )

    @pytest.fixture
    def data_2d_empty_first_dim(self):
        """Create 2D data with empty first dimension."""
        return sc.DataArray(
            sc.zeros(dims=['roi', 'toa'], shape=[0, 5], unit='counts'),
            coords={
                'roi': sc.array(dims=['roi'], values=[], unit=None),
                'toa': sc.linspace('toa', 0.0, 100.0, num=5, unit='us'),
            },
        )

    def test_plot_creates_overlay(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that Overlay1DPlotter creates hv.Overlay from 2D data."""
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)
        assert isinstance(result, hv.Overlay)

    def test_overlay_has_correct_number_of_curves(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that overlay contains one curve per slice along first dim."""
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)
        assert len(result) == 3  # 3 ROIs

    def test_single_slice_returns_single_element(self, overlay_plotter, data_key):
        """Test that single slice returns single element, not overlay."""
        data = sc.DataArray(
            sc.array(dims=['roi', 'toa'], values=[[1.0, 2.0, 3.0]], unit='counts'),
            coords={
                'roi': sc.array(dims=['roi'], values=[2], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0, 30.0], unit='us'),
            },
        )
        result = overlay_plotter.plot(data, data_key)
        # Single curve, not wrapped in Overlay
        assert isinstance(result, hv.Curve)
        # No label: a lone labelled element would render its label as the title.
        assert result.label == ''

    @pytest.mark.parametrize(
        ('output_display_name', 'expected'),
        [('ROI spectra', 'ROI spectra, roi=2'), ('', 'roi=2')],
    )
    def test_single_slice_names_its_entry_in_the_value_label(
        self, overlay_plotter, data_key, output_display_name, expected
    ):
        """Without a legend entry, the value label says which entry is shown."""
        data = sc.DataArray(
            sc.array(dims=['roi', 'toa'], values=[[1.0, 2.0, 3.0]], unit='counts'),
            coords={
                'roi': sc.array(dims=['roi'], values=[2], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0, 30.0], unit='us'),
            },
        )
        result = overlay_plotter.plot(
            data, data_key, output_display_name=output_display_name
        )
        assert result.vdims[0].label == expected

    def test_several_slices_leave_the_entries_to_the_legend(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        result = overlay_plotter.plot(
            data_2d_with_roi_coord, data_key, output_display_name='ROI spectra'
        )
        assert {curve.vdims[0].label for curve in result} == {'ROI spectra'}

    def test_empty_first_dim_returns_empty_curve(
        self, overlay_plotter, data_2d_empty_first_dim, data_key
    ):
        """Test that empty first dimension returns empty curve."""
        result = overlay_plotter.plot(data_2d_empty_first_dim, data_key)
        assert isinstance(result, hv.Curve)

    def test_curves_labeled_by_coord_value(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that curves are labeled using coordinate values."""
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)
        labels = [curve.label for curve in result]
        assert 'roi=0' in labels
        assert 'roi=3' in labels
        assert 'roi=5' in labels

    def test_colors_assigned_by_coord_value(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that colors are assigned by coordinate value for stable identity."""
        colors = hv.Cycle.default_cycles["default_colors"]
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)

        # ROI 0 should get colors[0], ROI 3 -> colors[3], ROI 5 -> colors[5]
        curve_colors = {}
        for curve in result:
            opts = hv.Store.lookup_options('bokeh', curve, 'style').kwargs
            curve_colors[curve.label] = opts.get('color')

        assert curve_colors['roi=0'] == colors[0]
        assert curve_colors['roi=3'] == colors[3]
        assert curve_colors['roi=5'] == colors[5]

    def test_float_coords_colored_by_position(self, overlay_plotter, data_key):
        """Closely-spaced float coords must not collapse onto the same color.

        Integer rounding (``int(6.1) == int(6.2) == 6``) would give all three
        choppers the same color; non-integer coords color by position instead.
        """
        colors = hv.Cycle.default_cycles["default_colors"]
        data = sc.DataArray(
            sc.array(
                dims=['distance', 'event_time_offset'],
                values=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                unit='angstrom',
            ),
            coords={
                'distance': sc.array(
                    dims=['distance'], values=[6.155, 6.177, 6.185], unit='m'
                ),
                'event_time_offset': sc.array(
                    dims=['event_time_offset'], values=[10.0, 20.0], unit='us'
                ),
            },
        )
        result = overlay_plotter.plot(data, data_key)
        curve_colors = [
            hv.Store.lookup_options('bokeh', curve, 'style').kwargs.get('color')
            for curve in result
        ]
        assert curve_colors == [colors[0], colors[1], colors[2]]

    def test_fallback_to_indices_without_coord(
        self, overlay_plotter, data_2d_no_first_coord, data_key
    ):
        """Test that indices are used when first dim has no coordinate."""
        result = overlay_plotter.plot(data_2d_no_first_coord, data_key)
        labels = [curve.label for curve in result]
        # Should use 0, 1 indices
        assert 'row=0' in labels
        assert 'row=1' in labels

    def test_rejects_non_2d_data(self, overlay_plotter, data_key):
        """Test that Overlay1DPlotter rejects non-2D data."""
        data_1d = sc.DataArray(sc.array(dims=['x'], values=[1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="Expected 2D data"):
            overlay_plotter.plot(data_1d, data_key)

    def test_renders_to_bokeh(self, overlay_plotter, data_2d_with_roi_coord, data_key):
        """Test that overlay can be rendered to Bokeh."""
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)
        render_to_bokeh(result)

    def test_registered_in_plotter_registry(self):
        """Test that overlay_1d plotter is registered in the registry."""
        from ess.livedata.dashboard.plotter_registry import plotter_registry

        assert 'overlay_1d' in plotter_registry
        spec = plotter_registry.get_spec('overlay_1d')
        assert spec.data_requirements.min_dims == 2
        assert spec.data_requirements.max_dims == 2

    def test_compatible_with_2d_data(self, data_2d_with_roi_coord, data_key):
        """Test that registry identifies overlay_1d as compatible with 2D data."""
        from ess.livedata.dashboard.plotter_registry import plotter_registry

        data = {data_key: data_2d_with_roi_coord}
        compatible = plotter_registry.get_compatible_plotters(data)
        assert 'overlay_1d' in compatible

    def test_bin_edge_coords_produce_curves_not_histograms(
        self, overlay_plotter, data_key
    ):
        """Test bin-edge coordinates are converted to midpoints for Curve output."""
        # Create data with bin-edge coordinate (like TOA histograms)
        toa_edges = sc.array(dims=['toa'], values=[0.0, 10.0, 20.0, 30.0], unit='us')
        data = sc.DataArray(
            sc.array(dims=['roi', 'toa'], values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': toa_edges,  # 4 edges for 3 bins
            },
        )
        result = overlay_plotter.plot(data, data_key)

        # Should be Curve elements, not Histogram
        for elem in result:
            assert isinstance(elem, hv.Curve), f"Expected Curve, got {type(elem)}"

    def test_non_free_aspect_carries_the_aspect_on_the_frame_hook(
        self, data_2d_with_roi_coord, data_key
    ):
        """A non-free aspect makes the plotter declare the frame-aspect hook on
        its elements. The figure keeps filling its cell on both axes; the aspect
        is enforced by the hook's CustomJS sizing the frame inside it."""
        from ess.livedata.dashboard.plot_params import PlotAspect, PlotAspectType

        params = PlotParams1d()
        params.plot_aspect = PlotAspect(aspect_type=PlotAspectType.square)
        plotter = plots.Overlay1DPlotter.from_params(params)

        fig = present_figure(plotter, {data_key: data_2d_with_roi_coord})
        assert fig.sizing_mode == 'stretch_both'
        assert fig.aspect_ratio is None
        assert 'change:inner_width' in fig.js_property_callbacks

    def test_free_aspect_renders_responsive_without_aspect(
        self, data_2d_with_roi_coord, data_key
    ):
        """'free' aspect renders responsive (stretch_both) without an aspect ratio."""
        from ess.livedata.dashboard.plot_params import PlotAspect, PlotAspectType

        params = PlotParams1d()
        params.plot_aspect = PlotAspect(aspect_type=PlotAspectType.free)
        plotter = plots.Overlay1DPlotter.from_params(params)

        fig = present_figure(plotter, {data_key: data_2d_with_roi_coord})
        assert fig.sizing_mode == 'stretch_both'
        assert fig.aspect_ratio is None

    def test_plot_uses_output_display_name_as_vdim_label(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that output_display_name is used as the vdim label."""
        result = overlay_plotter.plot(
            data_2d_with_roi_coord, data_key, output_display_name='Total counts'
        )
        for curve in result:
            vdim = curve.vdims[0]
            assert vdim.label == 'Total counts'

    def test_plot_vdim_label_falls_back_to_values(
        self, overlay_plotter, data_2d_with_roi_coord, data_key
    ):
        """Test that vdim label falls back to 'values' without output_display_name."""
        result = overlay_plotter.plot(data_2d_with_roi_coord, data_key)
        for curve in result:
            vdim = curve.vdims[0]
            assert vdim.label == 'values'

    def test_points_mode_produces_scatter(self, data_2d_with_roi_coord, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.points))
        plotter = plots.Overlay1DPlotter.from_params(params)
        result = plotter.plot(data_2d_with_roi_coord, data_key)
        assert isinstance(result, hv.Overlay)
        for elem in result:
            assert isinstance(elem, hv.Scatter)

    def test_histogram_mode_produces_histograms(self, data_key):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.histogram))
        plotter = plots.Overlay1DPlotter.from_params(params)
        toa_edges = sc.array(dims=['toa'], values=[0.0, 10.0, 20.0, 30.0], unit='us')
        data = sc.DataArray(
            sc.array(dims=['roi', 'toa'], values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': toa_edges,
            },
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        for elem in result:
            assert isinstance(elem, hv.Histogram)

    def test_histogram_mode_without_bin_edges_falls_back_to_curve(
        self, data_2d_with_roi_coord, data_key
    ):
        params = PlotParams1d(line=Line1dParams(mode=Line1dRenderMode.histogram))
        plotter = plots.Overlay1DPlotter.from_params(params)
        result = plotter.plot(data_2d_with_roi_coord, data_key)
        for elem in result:
            assert isinstance(elem, hv.Curve)

    def test_error_bars_with_variances(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.Overlay1DPlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['roi', 'toa'],
                values=[[1.0, 2.0], [3.0, 4.0]],
                variances=[[0.1, 0.2], [0.3, 0.4]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0], unit='us'),
            },
        )
        result = plotter.plot(data, data_key)
        assert isinstance(result, hv.Overlay)
        elements = list(result)
        # 2 slices x (Curve + ErrorBars)
        assert len(elements) == 4
        assert isinstance(elements[0], hv.Curve)
        assert isinstance(elements[1], hv.ErrorBars)
        assert isinstance(elements[2], hv.Curve)
        assert isinstance(elements[3], hv.ErrorBars)
        base_colors = {
            hv.Store.lookup_options('bokeh', base, 'style').kwargs['color']
            for base in (elements[0], elements[2])
        }
        fig = present_figure(plotter, {data_key: data})
        _assert_error_bar_endcaps_colored(fig, base_colors)

    def test_error_band_with_variances(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.band)
        )
        plotter = plots.Overlay1DPlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['roi', 'toa'],
                values=[[1.0, 2.0], [3.0, 4.0]],
                variances=[[0.1, 0.2], [0.3, 0.4]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0], unit='us'),
            },
        )
        result = plotter.plot(data, data_key)
        elements = list(result)
        assert isinstance(elements[0], hv.Curve)
        assert isinstance(elements[1], hv.Spread)

    def test_errors_none_suppresses_error_display(self, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.none)
        )
        plotter = plots.Overlay1DPlotter.from_params(params)
        data = sc.DataArray(
            sc.array(
                dims=['roi', 'toa'],
                values=[[1.0, 2.0], [3.0, 4.0]],
                variances=[[0.1, 0.2], [0.3, 0.4]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0], unit='us'),
            },
        )
        result = plotter.plot(data, data_key)
        for elem in result:
            assert isinstance(elem, hv.Curve)

    def test_no_variances_no_errors_displayed(self, data_2d_with_roi_coord, data_key):
        params = PlotParams1d(
            line=Line1dParams(mode=Line1dRenderMode.line, errors=ErrorDisplay.bars)
        )
        plotter = plots.Overlay1DPlotter.from_params(params)
        result = plotter.plot(data_2d_with_roi_coord, data_key)
        for elem in result:
            assert isinstance(elem, hv.Curve)


def _render(plotter, data):
    """Compute ``data`` and render it as a session does; returns (figure, pipe)."""
    plotter.compute({PRIMARY: data})
    pipe = hv.streams.Pipe(data=plotter.get_cached_state())
    dmap = plotter.create_presenter().present(pipe)
    return BokehRenderer.instance().get_plot(dmap).state, pipe


def _per_roi(rois, values=None, source_unit='counts'):
    return sc.DataArray(
        sc.array(
            dims=['roi'],
            values=values if values is not None else [10.0 * (i + 1) for i in rois],
            unit=source_unit,
        ),
        coords={'roi': sc.array(dims=['roi'], values=rois, dtype='int32', unit=None)},
    )


class TestBarsPlotterPerRoi:
    """BarsPlotter with 1D data: one bar per ROI, grouped by source."""

    @pytest.fixture
    def plotter(self):
        return plots.BarsPlotter.from_params(PlotParamsBars())

    def test_bars_are_colored_by_roi_index(self, plotter, data_key):
        bars = plotter.plot(_per_roi([0, 3, 5]), data_key)
        colors = hv.Cycle.default_cycles["default_colors"]
        assert list(bars.dimension_values('roi')) == ['roi=0', 'roi=3', 'roi=5']
        assert list(bars.dimension_values('color')) == [colors[0], colors[3], colors[5]]

    def test_tooltips_show_the_value_but_not_the_color(self, plotter, data_key):
        fig, _ = _render(plotter, {data_key: _per_roi([0, 3])})
        (hover,) = fig.select({'type': HoverTool})
        assert [name for name, _ in hover.tooltips] == [
            'source',
            'roi',
            hv.Dimension('test_result', unit='counts').pprint_label,
        ]

    def test_rendered_axis_is_categorical_with_the_bars(self, plotter, data_key):
        fig, _ = _render(plotter, {data_key: _per_roi([0, 3])})
        assert isinstance(fig.x_range, FactorRange)
        assert [f[1] for f in fig.x_range.factors] == ['roi=0', 'roi=3']

    def test_several_sources_are_groups_of_bars(self, plotter, data_key):
        other = make_data_key('other_source')
        fig, _ = _render(plotter, {data_key: _per_roi([0, 3]), other: _per_roi([0])})
        assert fig.x_range.factors == [
            ('test_source', 'roi=0'),
            ('test_source', 'roi=3'),
            ('other_source', 'roi=0'),
        ]

    def test_axis_stays_categorical_when_first_frame_has_no_roi(
        self, plotter, data_key
    ):
        fig, pipe = _render(plotter, {data_key: _per_roi([], values=[])})
        assert isinstance(fig.x_range, FactorRange)

        plotter.compute({PRIMARY: {data_key: _per_roi([0, 3])}})
        pipe.send(plotter.get_cached_state())

        assert [f[1] for f in fig.x_range.factors] == ['roi=0', 'roi=3']

    def test_rejects_2d_data(self, plotter, data_key):
        with pytest.raises(ValueError, match="Expected 0D or 1D data"):
            plotter.plot(sc.zeros(dims=['a', 'b'], shape=[2, 2]), data_key)

    def test_bin_edge_coord_labels_bars_by_midpoint(self, plotter, data_key):
        fig, _ = _render(plotter, {data_key: _with_edges()})
        assert [f[1] for f in fig.x_range.factors] == ['x=1.0', 'x=3.0']

    def test_0d_and_1d_sources_give_an_error_frame(self, plotter, data_key):
        data = {
            data_key: _per_roi([0, 3]),
            make_data_key('other_source'): sc.DataArray(sc.scalar(1.0)),
        }
        plotter.compute({PRIMARY: data})
        result = plotter.get_cached_state()
        assert [t.text for t in result.traverse(specs=[hv.Text])] == [
            "Error: Cannot draw 0D and 1D data as bars in one plot."
        ]
        render_to_bokeh(result)


def _with_edges():
    """1D data with a bin-edge coord, ``x`` edges [0, 2, 4]."""
    return sc.DataArray(
        sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
        coords={'x': sc.array(dims=['x'], values=[0.0, 2.0, 4.0], unit='m')},
    )


def _error_texts(plotter, data, data_key):
    """Compute ``data``; the texts of the 'Error: ...' frame, if it was drawn."""
    plotter.compute({PRIMARY: {data_key: data}})
    return [t.text for t in plotter.get_cached_state().traverse(specs=[hv.Text])]


class TestEntryLimit:
    """Data with more entries than the limit gets an error frame, not a plot."""

    @pytest.fixture
    def limit(self):
        return plots.MAX_ENTRIES

    @staticmethod
    def spectra(n):
        return sc.DataArray(
            sc.ones(dims=['roi', 'x'], shape=[n, 4], unit='counts'),
            coords={'roi': sc.arange('roi', n, dtype='int32', unit=None)},
        )

    @pytest.fixture(
        params=['bars', 'table', 'spectra', 'history'],
    )
    def case(self, request):
        """A plotter and a function making data of n entries."""
        match request.param:
            case 'bars':
                plotter = plots.BarsPlotter.from_params(PlotParamsBars())
                return plotter, lambda n: _per_roi(list(range(n)))
            case 'table':
                plotter = TablePlotter.from_params(PlotParamsTable())
                return plotter, lambda n: _per_roi(list(range(n)))
            case 'spectra':
                plotter = plots.Overlay1DPlotter.from_params(PlotParams1d())
                return plotter, self.spectra
            case 'history':
                plotter = plots.Overlay1DPlotter.from_timeseries_params(
                    PlotParamsTimeseriesOverlay()
                )
                # Later times for larger n: the plotter throttles repeated times.
                return plotter, lambda n: _roi_history(rois=range(n), start=100 * n)

    def test_data_at_the_limit_is_drawn(self, case, limit, data_key):
        plotter, make = case
        assert _error_texts(plotter, make(limit), data_key) == []

    def test_data_over_the_limit_gives_an_error_frame(self, case, limit, data_key):
        plotter, make = case
        (text,) = _error_texts(plotter, make(limit + 1), data_key)
        assert text == (
            f"Error: {limit + 1} entries along 'roi'; at most {limit} can be drawn."
        )

    def test_empty_first_frame_then_over_the_limit(self, case, limit, data_key):
        plotter, make = case
        assert _error_texts(plotter, make(0), data_key) == []
        assert len(_error_texts(plotter, make(limit + 1), data_key)) == 1


def _roi_history(
    rois: Sequence[int] = (1, 4), n: int = 4, start: int = 0
) -> sc.DataArray:
    """``(time, roi)`` history of per-ROI totals, values ``1, 2, ...`` row-major."""
    time = sc.datetime('2026-01-01T00:00:00', unit='ns') + sc.arange(
        'time', start, start + n, unit='s'
    ).to(unit='ns')
    return sc.DataArray(
        sc.array(
            dims=['time', 'roi'],
            values=np.arange(1.0, n * len(rois) + 1).reshape(n, len(rois)),
            unit='counts',
        ),
        coords={
            'time': time,
            'roi': sc.array(dims=['roi'], values=list(rois), dtype='int32', unit=None),
        },
    )


class TestOverlay1DPlotterHistory:
    """Overlay1DPlotter with ``(time, roi)`` history: one curve per roi."""

    @pytest.fixture
    def plotter(self):
        return plots.Overlay1DPlotter.from_timeseries_params(
            PlotParamsTimeseriesOverlay()
        )

    def test_slices_along_roi_not_time(self, plotter, data_key):
        result = plotter.plot(_roi_history(), data_key)
        assert [curve.label for curve in result] == ['roi=1', 'roi=4']
        assert [len(curve) for curve in result] == [4, 4]
        assert list(result)[-1].dimension_values(1).tolist() == [2.0, 4.0, 6.0, 8.0]

    def test_time_may_be_the_last_dim(self, plotter, data_key):
        result = plotter.plot(_roi_history().transpose(), data_key)
        assert [curve.label for curve in result] == ['roi=1', 'roi=4']
        assert [len(curve) for curve in result] == [4, 4]

    def test_x_range_target_spans_time_not_roi_index(self, plotter, data_key):
        history = _roi_history()
        plotter.compute({PRIMARY: {data_key: history}})

        lo, hi = plotter.get_range_targets(data_key)['x']

        times = history.coords['time'].values.astype('datetime64[ns]').astype('int64')
        assert lo <= times.min()
        assert hi >= times.max()

    def test_renders_with_datetime_axis(self, plotter, data_key):
        fig, _ = _render(plotter, {data_key: _roi_history()})
        assert isinstance(fig.xaxis[0], DatetimeAxis)

    def test_datetime_axis_is_labelled_in_facility_time(self, plotter, data_key):
        fig, _ = _render(plotter, {data_key: _roi_history()})
        assert isinstance(fig.xaxis[0].formatter, CustomJSTickFormatter)

    def test_datetime_hover_is_in_facility_time(self, plotter, data_key):
        fig, pipe = _render(plotter, {data_key: _roi_history()})
        plotter.compute({PRIMARY: {data_key: _roi_history(start=100)}})
        pipe.send(plotter.get_cached_state())

        (hover,) = fig.select(type=HoverTool)
        assert isinstance(hover.formatters['@{time}'], CustomJSHover)

    def test_axis_stays_datetime_when_first_frame_has_no_roi(self, plotter, data_key):
        fig, pipe = _render(plotter, {data_key: _roi_history(rois=())})
        assert isinstance(fig.xaxis[0], DatetimeAxis)

        # A later update, as the timeseries plotter throttles repeated times.
        plotter.compute({PRIMARY: {data_key: _roi_history(start=100)}})
        pipe.send(plotter.get_cached_state())

        assert isinstance(fig.xaxis[0], DatetimeAxis)


class TestOverlay1DPlotterRenderedValues:
    """Each slice must carry its own row of the 2-D input.

    Slicing the wrong axis, or off by one, produces an overlay of the right
    shape holding another ROI's spectrum.
    """

    def test_each_slice_carries_its_own_row(self, data_key):
        data = sc.DataArray(
            sc.array(
                dims=['roi', 'x'],
                values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m'),
            },
        )
        plotter = plots.Overlay1DPlotter.from_params(PlotParams1d())

        overlay = plotter.plot(data, data_key, output_display_name='Intensity')

        by_label = {element.label: element for element in overlay}
        np.testing.assert_array_equal(
            by_label['roi=0'].dimension_values(1), [1.0, 2.0, 3.0]
        )
        np.testing.assert_array_equal(
            by_label['roi=1'].dimension_values(1), [4.0, 5.0, 6.0]
        )
        for element in overlay:
            np.testing.assert_array_equal(
                element.dimension_values(0), [10.0, 20.0, 30.0]
            )
            assert element.kdims[0].unit == 'm'
            assert element.vdims[0].unit == 'counts'
            assert element.vdims[0].label == 'Intensity'


class TestLagIndicator:
    """Tests for lag indicator functionality in plotters."""

    @pytest.fixture
    def data_key(self):
        """Create a test DataKey."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id,
            source_name='test_source',
            output_name='test_result',
        )

    def test_time_info_shown_when_coords_present(self, data_key):
        """Time interval and lag are exposed via the plotter's time bounds."""
        import time

        now_ns = time.time_ns()
        # Create data with start_time 2 seconds ago and end_time 1 second ago
        start_time_ns = now_ns - int(2e9)
        end_time_ns = now_ns - int(1e9)
        data = sc.DataArray(
            data=sc.array(dims=['x'], values=[1.0, 2.0, 3.0]),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0]),
                'start_time': sc.scalar(start_time_ns, unit='ns'),
                'end_time': sc.scalar(end_time_ns, unit='ns'),
            },
        )

        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute({'primary': {data_key: data}})

        title = plots.format_time_info(plotter.time_bounds)
        # Should contain time range separator and lag
        assert ' - ' in title  # hyphen between times
        assert 'Lag:' in title
        # Lag should be approximately 1 second
        assert '1.' in title or '2.' in title

    def test_no_lag_title_when_end_time_absent(self, data_key):
        """No time bounds are produced when the end_time coord is absent."""
        data = sc.DataArray(
            data=sc.array(dims=['x'], values=[1.0, 2.0, 3.0]),
            coords={'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0])},
        )

        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute({'primary': {data_key: data}})

        assert plotter.time_bounds is None

    def test_lag_uses_maximum_across_multiple_sources(self):
        """Test that lag shows the maximum (oldest data) when multiple sources."""
        import time

        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )

        now_ns = time.time_ns()
        # Source 1: data from 2s to 1s ago
        data_key1 = DataKey(
            workflow_id=workflow_id,
            source_name='source1',
            output_name='result',
        )
        data1 = sc.DataArray(
            data=sc.array(dims=['x'], values=[1.0, 2.0, 3.0]),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0]),
                'start_time': sc.scalar(now_ns - int(2e9), unit='ns'),
                'end_time': sc.scalar(now_ns - int(1e9), unit='ns'),
            },
        )

        # Source 2: data from 6s to 5s ago (older, should determine the lag)
        data_key2 = DataKey(
            workflow_id=workflow_id,
            source_name='source2',
            output_name='result',
        )
        data2 = sc.DataArray(
            data=sc.array(dims=['x'], values=[4.0, 5.0, 6.0]),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0]),
                'start_time': sc.scalar(now_ns - int(6e9), unit='ns'),
                'end_time': sc.scalar(now_ns - int(5e9), unit='ns'),
            },
        )

        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute({'primary': {data_key1: data1, data_key2: data2}})

        title = plots.format_time_info(plotter.time_bounds)
        assert 'Lag:' in title
        # Should show ~5 seconds, not ~1 second (using oldest end_time)
        assert '5.' in title or '6.' in title


class TestTimeBounds:
    """Tests for time-bounds merging and formatting helpers."""

    @staticmethod
    def _ts(ns: int) -> Timestamp:
        return Timestamp.from_ns(ns)

    def test_merge_returns_none_for_all_none(self) -> None:
        assert plots.merge_time_bounds([None, None]) is None

    def test_merge_returns_none_for_empty(self) -> None:
        assert plots.merge_time_bounds([]) is None

    def test_merge_takes_oldest_end_for_lag(self) -> None:
        a = plots.TimeBounds(
            min_end=self._ts(100), created_at=self._ts(200), max_end=self._ts(100)
        )
        b = plots.TimeBounds(
            min_end=self._ts(50), created_at=self._ts(150), max_end=self._ts(80)
        )
        merged = plots.merge_time_bounds([a, b])
        assert merged.min_end == self._ts(50)

    def test_merge_takes_earliest_created_at(self) -> None:
        a = plots.TimeBounds(min_end=self._ts(100), created_at=self._ts(200))
        b = plots.TimeBounds(min_end=self._ts(50), created_at=self._ts(150))
        merged = plots.merge_time_bounds([a, b])
        assert merged.created_at == self._ts(150)

    def test_merge_spans_full_range(self) -> None:
        a = plots.TimeBounds(
            min_end=self._ts(100),
            created_at=self._ts(200),
            min_start=self._ts(90),
            max_end=self._ts(110),
        )
        b = plots.TimeBounds(
            min_end=self._ts(50),
            created_at=self._ts(150),
            min_start=self._ts(40),
            max_end=self._ts(60),
        )
        merged = plots.merge_time_bounds([a, b, None])
        assert merged.min_start == self._ts(40)
        assert merged.min_end == self._ts(50)
        assert merged.max_end == self._ts(110)

    def test_merge_drops_missing_start(self) -> None:
        a = plots.TimeBounds(min_end=self._ts(100), created_at=self._ts(200))
        b = plots.TimeBounds(
            min_end=self._ts(50),
            created_at=self._ts(150),
            min_start=self._ts(40),
            max_end=self._ts(60),
        )
        merged = plots.merge_time_bounds([a, b])
        assert merged.min_start == self._ts(40)
        assert merged.max_end == self._ts(60)

    def test_lag_is_frozen_at_created_at(self) -> None:
        bounds = plots.TimeBounds(
            min_end=self._ts(int(8e9)), created_at=self._ts(int(10e9))
        )
        assert bounds.lag_seconds() == pytest.approx(2.0)

    def test_age_grows_against_now(self) -> None:
        bounds = plots.TimeBounds(
            min_end=self._ts(int(8e9)), created_at=self._ts(int(10e9))
        )
        assert bounds.age_seconds(now=self._ts(int(25e9))) == pytest.approx(17.0)

    def test_format_with_range_shows_interval(self) -> None:
        bounds = plots.TimeBounds(
            min_end=self._ts(int(8e9)),
            created_at=self._ts(int(10e9)),
            min_start=self._ts(int(7e9)),
            max_end=self._ts(int(9e9)),
        )
        text = plots.format_time_info(bounds)
        assert ' - ' in text
        assert 'Lag: 2.0s' in text

    def test_format_without_range_shows_single_time(self) -> None:
        bounds = plots.TimeBounds(
            min_end=self._ts(int(7e9)), created_at=self._ts(int(10e9))
        )
        text = plots.format_time_info(bounds)
        assert ' - ' not in text
        assert 'Lag: 3.0s' in text


class TestTwoStageArchitecture:
    """Tests for the two-stage compute/present architecture."""

    @pytest.fixture
    def simple_data(self):
        """Create simple 1D data for testing."""
        return sc.DataArray(
            data=sc.array(dims=['x'], values=[1.0, 2.0, 3.0]),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0])},
        )

    @pytest.fixture
    def data_key(self):
        """Create a test DataKey."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id,
            source_name='test_source',
            output_name='test_result',
        )

    def test_create_presenter_returns_presenter(self, simple_data, data_key):
        """Test that create_presenter() returns a Presenter."""
        plotter = plots.LinePlotter.from_params(PlotParams1d())

        presenter = plotter.create_presenter()

        # Should have a present() method
        assert hasattr(presenter, 'present')
        assert callable(presenter.present)

    def test_presenter_creates_dynamic_map(self, simple_data, data_key):
        """Test that Presenter.present() creates a DynamicMap."""
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        data_dict = {data_key: simple_data}
        # With new architecture, pipe receives pre-computed elements
        plotter.compute({'primary': data_dict})
        computed = plotter.get_cached_state()

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=computed)
        dmap = presenter.present(pipe)

        assert isinstance(dmap, hv.DynamicMap)

    def test_slicer_presenter_creates_kdims_from_state(self, data_key):
        """Test that SlicerPresenter creates kdims from SlicerState."""
        params = PlotParams3d(plot_scale=PlotScaleParams2d())
        plotter = SlicerPlotter.from_params(params)

        # Create 3D data
        data_3d = sc.DataArray(
            sc.arange('z', 0, 5 * 8 * 10, dtype='float64').fold(
                dim='z', sizes={'z': 5, 'y': 8, 'x': 10}
            ),
            coords={
                'z': sc.linspace('z', 0, 1, 5, unit='s'),
                'y': sc.linspace('y', 0, 1, 8, unit='m'),
                'x': sc.linspace('x', 0, 1, 10, unit='m'),
            },
        )
        data_dict = {data_key: data_3d}

        # Compute returns SlicerState
        plotter.compute({'primary': data_dict})
        state = plotter.get_cached_state()
        assert isinstance(state, SlicerState)

        # Presenter creates DynamicMap with kdims
        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=state)
        dmap = presenter.present(pipe)

        # DynamicMap should have kdims for mode, slice_dim, and per-dimension sliders
        assert len(dmap.kdims) >= 3  # mode, slice_dim, + at least one slider
        kdim_names = [d.name for d in dmap.kdims]
        assert 'mode' in kdim_names
        assert 'slice_dim' in kdim_names

    def test_default_presenter_passes_through_computed_data(
        self, simple_data, data_key
    ):
        """Test that DefaultPresenter passes through pre-computed elements."""
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        data_dict = {data_key: simple_data}
        # With new architecture, compute() is called once and result is passed to pipe
        plotter.compute({'primary': data_dict})
        computed = plotter.get_cached_state()

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=computed)
        dmap = presenter.present(pipe)

        # Get current value - should pass through the computed element
        current = dmap[()]
        assert current is not None
        # The result should be the same as the computed element (pass-through)
        assert type(current) is type(computed)


class TestSaveFilenameHookOnDynamicMap:
    """
    Tests for applying save filename hooks to DynamicMaps wrapping plotter output.

    Reproduces the dashboard composition flow where _get_session_composed_plot
    applies .opts(hooks=[hook]) to a DynamicMap. When the plotter produces a
    Layout (multiple data keys in layout mode), the deferred .opts() fails
    because 'hooks' is not valid for Layout type.
    """

    @staticmethod
    def _make_key(source_name: str) -> DataKey:
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id, source_name=source_name, output_name='test_result'
        )

    @staticmethod
    def _make_2d_data() -> sc.DataArray:
        return sc.DataArray(
            data=sc.array(dims=['y', 'x'], values=np.arange(12.0).reshape(3, 4)),
            coords={
                'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0, 3.0]),
                'y': sc.array(dims=['y'], values=[0.0, 1.0, 2.0]),
            },
        )

    @staticmethod
    def _save_hook(plot, element):
        """Dummy save filename hook."""

    def test_hooks_on_dmap_single_element(self):
        """Hooks on a DynamicMap with a single element work."""
        plotter = plots.ImagePlotter.from_params(PlotParams2d())
        key = self._make_key('rear')
        plotter.compute({'primary': {key: self._make_2d_data()}})

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=plotter.get_cached_state())
        dmap = presenter.present(pipe)
        dmap = dmap.opts(hooks=[self._save_hook])

        # Evaluating the DynamicMap should not raise
        dmap[()]

    def test_hooks_on_dmap_overlay(self):
        """Hooks on a DynamicMap with overlay mode work."""
        from ess.livedata.dashboard.plot_params import CombineMode, LayoutParams

        params = PlotParams2d(layout=LayoutParams(combine_mode=CombineMode.overlay))
        plotter = plots.ImagePlotter.from_params(params)
        data = {
            self._make_key('rear'): self._make_2d_data(),
            self._make_key('front'): self._make_2d_data(),
        }
        plotter.compute({'primary': data})

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=plotter.get_cached_state())
        dmap = presenter.present(pipe)
        dmap = dmap.opts(hooks=[self._save_hook])

        # Evaluating the DynamicMap should not raise
        dmap[()]

    def test_hooks_on_dmap_layout_raises(self):
        """Applying .opts(hooks=...) to a DynamicMap returning Layout raises.

        This documents the HoloViews limitation: 'hooks' is not a valid option
        for Layout type. The dashboard avoids this by skipping hooks when the
        plotter produces a Layout.
        """
        from ess.livedata.dashboard.plot_params import CombineMode, LayoutParams

        params = PlotParams2d(layout=LayoutParams(combine_mode=CombineMode.layout))
        plotter = plots.ImagePlotter.from_params(params)
        data = {
            self._make_key('rear'): self._make_2d_data(),
            self._make_key('front'): self._make_2d_data(),
        }
        plotter.compute({'primary': data})

        assert isinstance(plotter.get_cached_state(), hv.Layout)

        presenter = plotter.create_presenter()
        pipe = hv.streams.Pipe(data=plotter.get_cached_state())
        dmap = presenter.present(pipe)
        dmap = dmap.opts(hooks=[self._save_hook])

        with pytest.raises(ValueError, match="Unexpected option 'hooks' for Layout"):
            dmap[()]


def _make_time_coords(duration_s: float = 5.0) -> dict[str, sc.Variable]:
    """Create start_time/end_time coords with given duration."""
    import time

    now_ns = time.time_ns()
    return {
        'start_time': sc.scalar(now_ns - int(duration_s * 1e9), unit='ns'),
        'end_time': sc.scalar(now_ns, unit='ns'),
    }


class TestNormalizeToRate:
    """Tests for the _normalize_to_rate helper function."""

    def test_counts_data_is_normalized(self):
        """Counts data with valid time coords returns data / duration_s."""
        time_coords = _make_time_coords(duration_s=5.0)
        da = sc.DataArray(
            sc.array(dims=['x'], values=[10.0, 20.0, 50.0], unit='counts'),
            coords={
                'x': sc.arange('x', 3.0, unit='m'),
                **time_coords,
            },
        )
        result = plots._normalize_to_rate(da)
        assert result.unit == 'counts/s'
        expected = da.values / 5.0
        np.testing.assert_allclose(result.values, expected, rtol=0.01)

    def test_non_counts_unit_unchanged(self):
        """Data with non-counts unit is returned unchanged."""
        time_coords = _make_time_coords(duration_s=5.0)
        da = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='m'),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                **time_coords,
            },
        )
        result = plots._normalize_to_rate(da)
        assert result.unit == 'm'
        assert sc.identical(result, da)

    def test_missing_start_time_unchanged(self):
        """Data missing start_time is returned unchanged."""
        import time

        da = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'end_time': sc.scalar(time.time_ns(), unit='ns'),
            },
        )
        result = plots._normalize_to_rate(da)
        assert sc.identical(result, da)

    def test_missing_end_time_unchanged(self):
        """Data missing end_time is returned unchanged."""
        import time

        da = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'start_time': sc.scalar(time.time_ns(), unit='ns'),
            },
        )
        result = plots._normalize_to_rate(da)
        assert sc.identical(result, da)

    def test_zero_duration_unchanged(self):
        """Data with zero duration (start == end) is returned unchanged."""
        import time

        t = time.time_ns()
        da = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'start_time': sc.scalar(t, unit='ns'),
                'end_time': sc.scalar(t, unit='ns'),
            },
        )
        result = plots._normalize_to_rate(da)
        assert sc.identical(result, da)

    def test_negative_duration_unchanged(self):
        """Data with negative duration (end < start) is returned unchanged."""
        import time

        now = time.time_ns()
        da = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'start_time': sc.scalar(now, unit='ns'),
                'end_time': sc.scalar(now - int(1e9), unit='ns'),
            },
        )
        result = plots._normalize_to_rate(da)
        assert sc.identical(result, da)

    def test_works_with_2d_data(self):
        """Normalization works with multi-dimensional (2D image) data."""
        time_coords = _make_time_coords(duration_s=2.0)
        da = sc.DataArray(
            sc.array(
                dims=['y', 'x'], values=[[10.0, 20.0], [30.0, 40.0]], unit='counts'
            ),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'y': sc.arange('y', 2.0, unit='m'),
                **time_coords,
            },
        )
        result = plots._normalize_to_rate(da)
        assert result.unit == 'counts/s'
        expected = da.values / 2.0
        np.testing.assert_allclose(result.values, expected, rtol=0.01)

    def test_works_with_3d_data(self):
        """Normalization works with 3D data."""
        time_coords = _make_time_coords(duration_s=4.0)
        da = sc.DataArray(
            sc.full(dims=['z', 'y', 'x'], shape=[3, 4, 5], value=8.0, unit='counts'),
            coords={
                'x': sc.arange('x', 5.0, unit='m'),
                'y': sc.arange('y', 4.0, unit='m'),
                'z': sc.arange('z', 3.0, unit='m'),
                **time_coords,
            },
        )
        result = plots._normalize_to_rate(da)
        assert result.unit == 'counts/s'
        np.testing.assert_allclose(result.values, 2.0, rtol=0.01)


class TestRateNormalizationIntegration:
    """Integration tests for rate normalization through plotters."""

    @pytest.fixture
    def data_key(self):
        """Create a test DataKey."""
        workflow_id = WorkflowId(
            instrument='test_instrument',
            name='test_workflow',
            version=1,
        )
        return DataKey(
            workflow_id=workflow_id,
            source_name='test_source',
            output_name='test_result',
        )

    @pytest.fixture
    def counts_1d(self):
        """Create 1D counts data with time coords."""
        time_coords = _make_time_coords(duration_s=5.0)
        return sc.DataArray(
            sc.array(dims=['x'], values=[10.0, 20.0, 50.0], unit='counts'),
            coords={
                'x': sc.arange('x', 3.0, unit='m'),
                **time_coords,
            },
        )

    @pytest.fixture
    def counts_2d(self):
        """Create 2D counts data with time coords."""
        time_coords = _make_time_coords(duration_s=5.0)
        return sc.DataArray(
            sc.array(
                dims=['y', 'x'], values=[[10.0, 20.0], [30.0, 40.0]], unit='counts'
            ),
            coords={
                'x': sc.arange('x', 2.0, unit='m'),
                'y': sc.arange('y', 2.0, unit='m'),
                **time_coords,
            },
        )

    def test_line_plotter_normalizes_when_enabled(self, counts_1d, data_key):
        """Rendered y values are the counts divided by the 5 s duration."""
        params = PlotParams1d(
            normalization={'per_second': True},
        )
        plotter = plots.LinePlotter.from_params(params)
        plotter.compute({'primary': {data_key: counts_1d}})
        curve = single_layer(plotter)
        np.testing.assert_allclose(curve.dimension_values(1), [2.0, 4.0, 10.0])
        assert curve.vdims[0].unit == 'counts/s'

    def test_line_plotter_does_not_normalize_when_disabled(self, counts_1d, data_key):
        """LinePlotter with default params displays the raw counts."""
        plotter = plots.LinePlotter.from_params(PlotParams1d())
        plotter.compute({'primary': {data_key: counts_1d}})
        curve = single_layer(plotter)
        np.testing.assert_array_equal(curve.dimension_values(1), [10.0, 20.0, 50.0])
        assert curve.vdims[0].unit == 'counts'

    def test_image_plotter_normalizes_when_enabled(self, counts_2d, data_key):
        """Every pixel is divided by the 5 s duration."""
        params = PlotParams2d(
            normalization={'per_second': True},
        )
        plotter = plots.ImagePlotter.from_params(params)
        plotter.compute({'primary': {data_key: counts_2d}})
        image = single_layer(plotter)
        np.testing.assert_allclose(
            image.dimension_values(2, flat=False), [[2.0, 4.0], [6.0, 8.0]]
        )
        assert image.vdims[0].unit == 'counts/s'

    def test_image_plotter_normalizes_counts_per_area(self, counts_2d, data_key):
        """Images of logical views weighted by area are counts/mm²."""
        per_area = counts_2d / sc.scalar(2.0, unit='mm**2')
        plotter = plots.ImagePlotter.from_params(
            PlotParams2d(normalization={'per_second': True})
        )
        plotter.compute({'primary': {data_key: per_area}})
        image = single_layer(plotter)
        np.testing.assert_allclose(
            image.dimension_values(2, flat=False), [[1.0, 2.0], [3.0, 4.0]]
        )
        assert image.vdims[0].unit == 'counts/mm²/s'

    def test_image_plotter_labels_counts_per_area(self, counts_2d, data_key):
        per_area = counts_2d / sc.scalar(2.0, unit='mm**2')
        plotter = plots.ImagePlotter.from_params(PlotParams2d())
        plotter.compute({'primary': {data_key: per_area}})
        assert single_layer(plotter).vdims[0].unit == 'counts/mm²'

    def test_window_aggregated_counts_become_a_rate(self, data_key):
        """Windowed counts normalize by the window the extractor stamped.

        Rate normalization divides by ``start_time``/``end_time``, which the raw
        per-frame stream does not carry as a window. The extractor mints the pair
        from the slice it summed; without it the toggle is silently inoperative
        on everything reduced through a window (issue #844).
        """
        buffer = TemporalBuffer()
        for frame in range(4):
            opened = 1_000_000_000 + frame * 1_000_000_000
            buffer.add(
                sc.DataArray(
                    sc.array(dims=['x'], values=[10.0, 20.0], unit='counts'),
                    coords={
                        'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0], unit='m'),
                        'start_time': sc.scalar(opened, unit='ns'),
                        'time': sc.scalar(opened + 1_000_000_000, unit='ns'),
                    },
                )
            )
        extractor = WindowAggregatingExtractor(
            window_duration_seconds=4.0, aggregation=WindowAggregation.nansum
        )
        params = PlotParams1d(
            normalization={'per_second': True},
            line=Line1dParams(mode=Line1dRenderMode.histogram),
        )
        plotter = plots.LinePlotter.from_params(params)

        plotter.compute({'primary': {data_key: extractor.extract(buffer.get())}})

        # 4 frames of (10, 20) counts summed over a 4 s window.
        histogram = single_layer(plotter)
        np.testing.assert_allclose(histogram.dimension_values(1), [10.0, 20.0])
        assert histogram.vdims[0].unit == 'counts/s'

    def test_slicer_plotter_normalizes_when_enabled(self, data_key):
        """SlicerPlotter with normalize_to_rate=True normalizes 3D data."""
        time_coords = _make_time_coords(duration_s=5.0)
        data_3d = sc.DataArray(
            sc.full(dims=['z', 'y', 'x'], shape=[3, 4, 5], value=50.0, unit='counts'),
            coords={
                'x': sc.linspace('x', 0, 1, 5, unit='m'),
                'y': sc.linspace('y', 0, 1, 4, unit='m'),
                'z': sc.linspace('z', 0, 1, 3, unit='s'),
                **time_coords,
            },
        )
        params = PlotParams3d(
            normalization={'per_second': True},
        )
        plotter = SlicerPlotter.from_params(params)
        plotter.compute({'primary': {data_key: data_3d}})
        state = plotter.get_cached_state()
        assert isinstance(state, SlicerState)
        first_da = next(iter(state.data.values()))
        # Values should be ~10.0 (50/5) with unit counts/s
        assert first_da.unit == 'counts/s'
        np.testing.assert_allclose(first_da.values, 10.0, rtol=0.01)

    def test_bars_plotter_normalizes_when_enabled(self, data_key):
        """BarsPlotter with normalize_to_rate=True shows counts/s in vdim unit."""
        from ess.livedata.dashboard.plot_params import PlotParamsBars

        time_coords = _make_time_coords(duration_s=5.0)
        data_0d = sc.DataArray(
            sc.scalar(50.0, unit='counts'),
            coords=time_coords,
        )
        params = PlotParamsBars(normalization={'per_second': True})
        plotter = plots.BarsPlotter.from_params(params)
        plotter.compute({'primary': {data_key: data_0d}})
        result = plotter.get_cached_state()
        # get_cached_state wraps in an Overlay even for single bars
        bars = next(iter(result.values()))
        assert isinstance(bars, hv.Bars)
        assert bars.vdims[0].unit == 'counts/s'


def _roi_spectra(
    counts: list[list[float]], detector_pixels: list[float]
) -> sc.DataArray:
    """Per-ROI spectra as a detector view publishes them, over a 2 s window."""
    return sc.DataArray(
        sc.array(dims=['roi', 'toa'], values=counts, unit='counts'),
        coords={
            'roi': sc.arange('roi', len(counts), unit=None),
            'toa': sc.array(dims=['toa'], values=[10.0, 20.0], unit='ns'),
            'detector_pixels': sc.array(dims=['roi'], values=detector_pixels),
            **_make_time_coords(duration_s=2.0),
        },
    )


def _per_pixel_params(
    params_class: type[pydantic.BaseModel] = PlotParams1d, *, rate: bool = False
) -> pydantic.BaseModel:
    """Params of ``params_class`` with 'Per Detector Pixel' on."""
    normalization = {'per_detector_pixel': True}
    if rate:
        normalization['per_second'] = True
    return params_class(normalization=normalization)


def _curves_by_label(plotter) -> dict[str, hv.Curve]:
    return {
        curve.label: curve
        for curve in plotter.get_cached_state().traverse(lambda el: el, [hv.Curve])
    }


class TestDetectorPixelNormalization:
    """'Per Detector Pixel' divides each ROI by its ``detector_pixels`` coord."""

    @pytest.fixture
    def data_key(self) -> DataKey:
        return DataKey(
            workflow_id=WorkflowId(instrument='i', name='detector_view', version=1),
            source_name='panel',
            output_name='roi_spectra_current',
        )

    def test_lines_divide_each_roi_by_its_own_pixel_count(self, data_key):
        totals = _roi_spectra([[4.0, 0.0], [3.0, 0.0]], [4.0, 1.5])['toa', 0]
        plotter = plots.LinePlotter.from_params(_per_pixel_params())

        plotter.compute({PRIMARY: {data_key: totals}})

        line = single_layer(plotter)
        np.testing.assert_allclose(line.dimension_values(1), [1, 2])
        assert line.vdims[0].unit == 'counts/pixel'

    def test_combines_with_rate_to_counts_per_second_per_pixel(self, data_key):
        plotter = plots.Overlay1DPlotter.from_params(_per_pixel_params(rate=True))

        plotter.compute(
            {PRIMARY: {data_key: _roi_spectra([[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5])}}
        )

        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [0.5, 1.0])
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [1.0, 2.0])
        assert curves['roi=0'].vdims[0].unit == 'counts/pixel/s'

    def test_roi_without_detector_pixels_shows_no_value(self, data_key):
        plotter = plots.Overlay1DPlotter.from_params(_per_pixel_params())

        plotter.compute(
            {PRIMARY: {data_key: _roi_spectra([[4.0, 8.0], [0.0, 0.0]], [4.0, 0.0])}}
        )

        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [1.0, 2.0])
        assert np.isnan(curves['roi=1'].dimension_values(1)).all()

    def test_off_by_default(self, data_key):
        plotter = plots.Overlay1DPlotter.from_params(PlotParams1d())

        plotter.compute(
            {PRIMARY: {data_key: _roi_spectra([[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5])}}
        )

        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [3.0, 6.0])
        assert curves['roi=1'].vdims[0].unit == 'counts'

    def test_bars_divide_each_roi_by_its_own_pixel_count(self, data_key):
        totals = _roi_spectra([[4.0, 0.0], [3.0, 0.0]], [4.0, 1.5])['toa', 0]
        plotter = plots.BarsPlotter.from_params(_per_pixel_params(PlotParamsBars))

        plotter.compute({PRIMARY: {data_key: totals}})

        (bars,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Bars])
        np.testing.assert_allclose(bars.dimension_values(2), [1.0, 2.0])
        assert bars.vdims[0].unit == 'counts/pixel'

    def test_table_divides_each_roi_by_its_own_pixel_count(self, data_key):
        totals = _roi_spectra([[4.0, 0.0], [3.0, 0.0]], [4.0, 1.5])['toa', 0]
        plotter = TablePlotter.from_params(_per_pixel_params(PlotParamsTable))

        plotter.compute({PRIMARY: {data_key: totals}})

        (table,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Table])
        np.testing.assert_allclose(table.dimension_values(table.vdims[0]), [1, 2])
        assert table.vdims[0].unit == 'counts/pixel'

    def test_timeseries_overlay_divides_each_roi_by_its_own_pixel_count(self, data_key):
        history = _roi_history(rois=(0, 1), n=2)
        history.coords['detector_pixels'] = sc.array(dims=['roi'], values=[1.0, 2.0])
        plotter = plots.Overlay1DPlotter.from_timeseries_params(
            _per_pixel_params(PlotParamsTimeseriesOverlay)
        )

        plotter.compute({PRIMARY: {data_key: history}})

        curves = _curves_by_label(plotter)
        # history values are [[1, 2], [3, 4]] along (time, roi)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [1.0, 3.0])
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [1.0, 2.0])
        assert curves['roi=0'].vdims[0].unit == 'counts/pixel'

    def test_missing_coord_shows_error_instead_of_unnormalized_data(self, data_key):
        data = _roi_spectra([[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5])
        plotter = plots.Overlay1DPlotter.from_params(_per_pixel_params())

        plotter.compute({PRIMARY: {data_key: data.drop_coords('detector_pixels')}})

        assert not _curves_by_label(plotter)
        (text,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Text])
        assert 'detector_pixels' in text.text

    def test_window_aggregation_divides_by_pixels_of_one_frame(self, data_key):
        """The window sums counts over frames, never the per-ROI pixel count."""
        buffer = TemporalBuffer()
        for frame in range(4):
            opened = 1_000_000_000 + frame * 1_000_000_000
            data = _roi_spectra([[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5])
            buffer.add(
                data.drop_coords('end_time').assign_coords(
                    start_time=sc.scalar(opened, unit='ns'),
                    time=sc.scalar(opened + 1_000_000_000, unit='ns'),
                )
            )
        extractor = WindowAggregatingExtractor(window_duration_seconds=4.0)
        plotter = plots.Overlay1DPlotter.from_params(_per_pixel_params(rate=True))

        plotter.compute({PRIMARY: {data_key: extractor.extract(buffer.get())}})

        # 4 frames over 4 s: the rate per pixel equals one frame's counts per pixel.
        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [1.0, 2.0])
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [2.0, 4.0])


def _roi_spectra_with_area(
    counts: list[list[float]], detector_area: list[float]
) -> sc.DataArray:
    """Per-ROI spectra of a view weighted by area, over a 2 s window."""
    return (
        _roi_spectra(counts, [1.0] * len(counts))
        .drop_coords('detector_pixels')
        .assign_coords(
            detector_area=sc.array(dims=['roi'], values=detector_area, unit='mm**2')
        )
    )


class TestUnitAreaNormalization:
    """'Per Unit Area' divides each ROI by its ``detector_area`` coord."""

    @pytest.fixture
    def data_key(self) -> DataKey:
        return DataKey(
            workflow_id=WorkflowId(instrument='i', name='detector_view', version=1),
            source_name='panel',
            output_name='roi_spectra_current',
        )

    def test_lines_divide_each_roi_by_its_own_area(self, data_key):
        totals = _roi_spectra_with_area([[4.0, 0.0], [3.0, 0.0]], [4.0, 1.5])
        plotter = plots.LinePlotter.from_params(
            PlotParams1d(normalization={'per_unit_area': True})
        )

        plotter.compute({PRIMARY: {data_key: totals['toa', 0]}})

        line = single_layer(plotter)
        np.testing.assert_allclose(line.dimension_values(1), [1, 2])
        assert line.vdims[0].unit == 'counts/mm²'

    def test_combines_with_rate_to_counts_per_second_per_area(self, data_key):
        plotter = plots.Overlay1DPlotter.from_params(
            PlotParams1d(normalization={'per_unit_area': True, 'per_second': True})
        )

        plotter.compute(
            {
                PRIMARY: {
                    data_key: _roi_spectra_with_area(
                        [[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5]
                    )
                }
            }
        )

        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [0.5, 1.0])
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [1.0, 2.0])
        assert curves['roi=0'].vdims[0].unit == 'counts/mm²/s'

    def test_missing_coord_shows_error_instead_of_unnormalized_data(self, data_key):
        data = _roi_spectra([[4.0, 8.0], [3.0, 6.0]], [4.0, 1.5])
        plotter = plots.Overlay1DPlotter.from_params(
            PlotParams1d(normalization={'per_unit_area': True})
        )

        plotter.compute({PRIMARY: {data_key: data}})

        assert not _curves_by_label(plotter)
        (text,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Text])
        assert 'detector_area' in text.text


def _spectral_range(low: float, high: float, unit: str) -> dict[str, sc.Variable]:
    """Spectral range coords as outputs summed over the spectral axis carry them."""
    return {
        'spectral_range_low': sc.scalar(low, unit=unit),
        'spectral_range_high': sc.scalar(high, unit=unit),
    }


def _monitor_spectrum(variances: bool = False) -> sc.DataArray:
    """Monitor spectrum over TOA bins 1, 2 and 4 ms wide."""
    return sc.DataArray(
        sc.array(
            dims=['time_of_arrival'],
            values=[2.0, 2.0, 2.0],
            variances=[2.0, 2.0, 2.0] if variances else None,
            unit='counts',
        ),
        coords={
            'time_of_arrival': sc.array(
                dims=['time_of_arrival'], values=[0.0, 1.0, 3.0, 7.0], unit='ms'
            )
        },
    )


def _per_spectral_unit_params(
    params_class: type[pydantic.BaseModel] = PlotParams1d, **normalization: bool
) -> pydantic.BaseModel:
    """Params of ``params_class`` with 'Per Unit TOA / Wavelength' on."""
    return params_class(normalization={'per_spectral_unit': True, **normalization})


class TestSpectralUnitNormalization:
    """'Per Unit TOA / Wavelength' divides counts by spectral bin or range width."""

    @pytest.fixture
    def data_key(self) -> DataKey:
        return DataKey(
            workflow_id=WorkflowId(instrument='i', name='detector_view', version=1),
            source_name='panel',
            output_name='current',
        )

    def test_lines_divide_spectrum_by_each_bin_width(self, data_key):
        plotter = plots.LinePlotter.from_params(_per_spectral_unit_params())

        plotter.compute({PRIMARY: {data_key: _monitor_spectrum()}})

        line = single_layer(plotter)
        np.testing.assert_allclose(line.dimension_values(1), [2.0, 1.0, 0.5])
        assert line.vdims[0].unit == 'counts/ms'

    def test_image_divides_by_range_width_and_labels_colorbar(self, data_key):
        image = sc.DataArray(
            sc.full(sizes={'y': 2, 'x': 3}, value=12.0, unit='counts'),
            coords=_spectral_range(100.0, 104.0, 'us'),
        )
        plotter = plots.ImagePlotter.from_params(
            _per_spectral_unit_params(PlotParams2d)
        )

        plotter.compute({PRIMARY: {data_key: image}})

        element = single_layer(plotter)
        np.testing.assert_allclose(element.dimension_values(2), 3.0)
        assert element.vdims[0].unit == 'counts/µs'

    def test_image_combines_with_rate(self, data_key):
        image = sc.DataArray(
            sc.full(sizes={'y': 2, 'x': 3}, value=12.0, unit='counts'),
            coords={**_spectral_range(0.0, 4.0, 'us'), **_make_time_coords(2.0)},
        )
        plotter = plots.ImagePlotter.from_params(
            _per_spectral_unit_params(PlotParams2d, per_second=True)
        )

        plotter.compute({PRIMARY: {data_key: image}})

        element = single_layer(plotter)
        np.testing.assert_allclose(element.dimension_values(2), 1.5)
        assert element.vdims[0].unit == 'counts/µs/s'

    def test_image_weighted_by_area_combines_with_rate(self, data_key):
        image = sc.DataArray(
            sc.full(sizes={'y': 2, 'x': 3}, value=12.0, unit='counts/mm**2'),
            coords={**_spectral_range(0.0, 4.0, 'us'), **_make_time_coords(2.0)},
        )
        plotter = plots.ImagePlotter.from_params(
            _per_spectral_unit_params(PlotParams2d, per_second=True)
        )

        plotter.compute({PRIMARY: {data_key: image}})

        element = single_layer(plotter)
        np.testing.assert_allclose(element.dimension_values(2), 1.5)
        assert element.vdims[0].unit == 'counts/µs/mm²/s'

    def test_overlay_combines_bin_widths_with_pixel_and_rate(self, data_key):
        spectra = sc.DataArray(
            sc.array(
                dims=['roi', 'wavelength'],
                values=[[8.0, 8.0], [4.0, 4.0]],
                unit='counts',
            ),
            coords={
                'roi': sc.arange('roi', 2, unit=None),
                'wavelength': sc.array(
                    dims=['wavelength'], values=[1.0, 2.0, 4.0], unit='angstrom'
                ),
                'detector_pixels': sc.array(dims=['roi'], values=[4.0, 1.0]),
                **_make_time_coords(duration_s=2.0),
            },
        )
        plotter = plots.Overlay1DPlotter.from_params(
            _per_spectral_unit_params(per_detector_pixel=True, per_second=True)
        )

        plotter.compute({PRIMARY: {data_key: spectra}})

        curves = _curves_by_label(plotter)
        np.testing.assert_allclose(curves['roi=0'].dimension_values(1), [1.0, 0.5])
        np.testing.assert_allclose(curves['roi=1'].dimension_values(1), [2.0, 1.0])
        assert curves['roi=0'].vdims[0].unit == 'counts/pixel/Å/s'

    def test_histogram_with_error_bars_labels_both_elements(self, data_key):
        """Error bars are drawn at bin midpoints, which must not lose the unit."""
        params = _per_spectral_unit_params()
        params.line.mode = Line1dRenderMode.histogram
        params.line.errors = ErrorDisplay.bars
        plotter = plots.Overlay1DPlotter.from_params(params)
        spectra = sc.concat([_monitor_spectrum(variances=True)] * 2, 'roi')

        plotter.compute({PRIMARY: {data_key: spectra}})

        elements = plotter.get_cached_state().traverse(
            lambda el: el, [hv.Histogram, hv.ErrorBars]
        )
        assert {type(el) for el in elements} == {hv.Histogram, hv.ErrorBars}
        assert {el.vdims[0].unit for el in elements} == {'counts/ms'}

    def test_bars_divide_per_roi_totals_by_range_width(self, data_key):
        totals = sc.DataArray(
            sc.array(dims=['roi'], values=[6.0, 3.0], unit='counts'),
            coords={
                'roi': sc.arange('roi', 2, unit=None),
                **_spectral_range(2.0, 5.0, 'angstrom'),
            },
        )
        plotter = plots.BarsPlotter.from_params(
            _per_spectral_unit_params(PlotParamsBars)
        )

        plotter.compute({PRIMARY: {data_key: totals}})

        (bars,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Bars])
        np.testing.assert_allclose(bars.dimension_values(2), [2.0, 1.0])
        assert bars.vdims[0].unit == 'counts/Å'

    def test_table_divides_total_by_range_width(self, data_key):
        total = sc.DataArray(
            sc.scalar(10.0, unit='counts'), coords=_spectral_range(0.0, 4.0, 'ms')
        )
        plotter = TablePlotter.from_params(_per_spectral_unit_params(PlotParamsTable))

        plotter.compute({PRIMARY: {data_key: total}})

        (table,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Table])
        np.testing.assert_allclose(table.dimension_values(table.vdims[0]), [2.5])
        assert table.vdims[0].unit == 'counts/ms'

    def test_off_by_default(self, data_key):
        plotter = plots.LinePlotter.from_params(PlotParams1d())

        plotter.compute({PRIMARY: {data_key: _monitor_spectrum()}})

        line = single_layer(plotter)
        np.testing.assert_allclose(line.dimension_values(1), [2.0, 2.0, 2.0])
        assert line.vdims[0].unit == 'counts'

    def test_missing_coords_show_error_instead_of_unnormalized_data(self, data_key):
        total = sc.DataArray(sc.scalar(10.0, unit='counts'))
        plotter = TablePlotter.from_params(_per_spectral_unit_params(PlotParamsTable))

        plotter.compute({PRIMARY: {data_key: total}})

        assert not plotter.get_cached_state().traverse(lambda el: el, [hv.Table])
        (text,) = plotter.get_cached_state().traverse(lambda el: el, [hv.Text])
        assert 'Per Unit TOA / Wavelength' in text.text


def _make_timeseries_data_array(n_points: int, period_s: float = 1.0) -> sc.DataArray:
    """Timeseries shaped like FullHistoryExtractor output: 1-D datetime64 time
    coord plus scalar start_time / end_time coords."""
    times_ns = (np.arange(n_points, dtype=np.int64) * int(period_s * 1e9)).astype(
        'datetime64[ns]'
    )
    time_var = sc.array(dims=['time'], values=times_ns)
    return sc.DataArray(
        data=sc.array(
            dims=['time'], values=np.arange(n_points, dtype=np.float64), unit='K'
        ),
        coords={
            'time': time_var,
            'start_time': time_var[0],
            'end_time': time_var[-1],
        },
    )


class TestTimeseriesScale:
    """The timeseries x-axis is datetime, so x scale is not configurable."""

    def test_x_scale_not_offered(self):
        from ess.livedata.dashboard.plot_params import PlotParamsTimeseries

        scale_fields = PlotParamsTimeseries.model_fields[
            'plot_scale'
        ].annotation.model_fields
        assert 'x_scale' not in scale_fields
        assert 'y_scale' in scale_fields

    def test_x_axis_is_always_linear_y_configurable(self):
        from ess.livedata.dashboard.plot_params import PlotParamsTimeseries

        params = PlotParamsTimeseries.model_validate({'plot_scale': {'y_scale': 'log'}})
        plotter = plots.LinePlotter.from_timeseries_params(params)
        assert plotter._logx is False
        assert plotter._logy is True

    def test_stray_x_scale_in_config_is_ignored(self):
        from ess.livedata.dashboard.plot_params import PlotParamsTimeseries

        params = PlotParamsTimeseries.model_validate(
            {'plot_scale': {'x_scale': 'log', 'y_scale': 'linear'}}
        )
        assert plots.LinePlotter.from_timeseries_params(params)._logx is False


class TestTimeseriesDownsamplingAndThrottle:
    """Downsampling + throttle in LinePlotter.from_timeseries_params."""

    def test_compute_downsamples_long_history(self, data_key):
        from ess.livedata.dashboard.plot_params import PlotParamsTimeseries

        plotter = plots.LinePlotter.from_timeseries_params(PlotParamsTimeseries())
        data = _make_timeseries_data_array(50_000)
        plotter.compute({'primary': {data_key: data}})
        # Just confirms compute ran without raising; the downsample helper is
        # tested directly in timeseries_downsample_test.py.
        assert plotter.has_cached_state()

    def test_second_compute_within_period_is_skipped(self, data_key):
        from ess.livedata.dashboard.plot_params import (
            PlotParamsTimeseries,
            TimeseriesDownsamplingParams,
        )

        params = PlotParamsTimeseries(
            downsampling=TimeseriesDownsamplingParams(
                fine_period_seconds=10.0,
                recent_seconds=3600.0,
                coarse_period_seconds=0.0,
            )
        )
        plotter = plots.LinePlotter.from_timeseries_params(params)

        data1 = _make_timeseries_data_array(100)
        plotter.compute({'primary': {data_key: data1}})
        first_state = plotter.get_cached_state()

        # 5 s more data — under the 10 s period, should skip.
        data2 = _make_timeseries_data_array(105)
        plotter.compute({'primary': {data_key: data2}})
        assert plotter.get_cached_state() is first_state

        # 10 s more data — at/over the period, should recompute.
        data3 = _make_timeseries_data_array(110)
        plotter.compute({'primary': {data_key: data3}})
        assert plotter.get_cached_state() is not first_state

    def test_first_compute_always_runs(self, data_key):
        from ess.livedata.dashboard.plot_params import (
            PlotParamsTimeseries,
            TimeseriesDownsamplingParams,
        )

        params = PlotParamsTimeseries(
            downsampling=TimeseriesDownsamplingParams(fine_period_seconds=3600.0)
        )
        plotter = plots.LinePlotter.from_timeseries_params(params)
        data = _make_timeseries_data_array(5)
        plotter.compute({'primary': {data_key: data}})
        assert plotter.has_cached_state()

    def test_throttle_uses_data_time_not_wall_clock(self, data_key):
        from ess.livedata.dashboard.plot_params import (
            PlotParamsTimeseries,
            TimeseriesDownsamplingParams,
        )

        params = PlotParamsTimeseries(
            downsampling=TimeseriesDownsamplingParams(fine_period_seconds=10.0)
        )
        plotter = plots.LinePlotter.from_timeseries_params(params)

        data = _make_timeseries_data_array(100)
        plotter.compute({'primary': {data_key: data}})
        # Calling compute() with the same data many times must not recompute.
        first_state = plotter.get_cached_state()
        for _ in range(10):
            plotter.compute({'primary': {data_key: data}})
        assert plotter.get_cached_state() is first_state

    def test_non_timeseries_factories_unchanged(self, data_key):
        """from_params / from_display_params keep their non-throttling behaviour."""
        from ess.livedata.dashboard.plot_params import PlotParams1d

        plotter = plots.LinePlotter.from_params(PlotParams1d())
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        plotter.compute({'primary': {data_key: data}})
        first_state = plotter.get_cached_state()
        plotter.compute({'primary': {data_key: data}})
        # No throttle path: recomputes unconditionally, fresh cached state object.
        assert plotter.get_cached_state() is not first_state


class TestGetLogScaleClim:
    @staticmethod
    def _image(values: list[list[float]]) -> sc.DataArray:
        arr = np.array(values, dtype='float64')
        return sc.DataArray(
            sc.array(dims=['y', 'x'], values=arr, unit='counts'),
            coords={
                'y': sc.arange('y', arr.shape[0], unit='m'),
                'x': sc.arange('x', arr.shape[1], unit='m'),
            },
        )

    def test_all_nan_returns_placeholder(self) -> None:
        data = self._image([[np.nan, np.nan], [np.nan, np.nan]])
        assert plots.Plotter._get_log_scale_clim(data) == (1.0, 10.0)

    def test_uniform_positive_data_brackets_the_constant(self) -> None:
        constant = 1e6
        data = self._image([[constant, constant], [constant, constant]])
        low, high = plots.Plotter._get_log_scale_clim(data)
        assert low < constant < high
        assert low == pytest.approx(constant * 0.9)
        assert high == pytest.approx(constant * 1.1)

    def test_uniform_small_constant_keeps_positive_bounds(self) -> None:
        # HoloViews' own additive value+/-1 fallback would give a non-positive
        # lower bound here (0.5 -> -0.5), invalid on a log scale.
        data = self._image([[0.5, 0.5], [0.5, 0.5]])
        low, high = plots.Plotter._get_log_scale_clim(data)
        assert low > 0.0
        assert low < 0.5 < high

    def test_uniform_data_with_nan_brackets_the_constant(self) -> None:
        constant = 1e6
        data = self._image([[constant, np.nan], [np.nan, constant]])
        low, high = plots.Plotter._get_log_scale_clim(data)
        assert low == pytest.approx(constant * 0.9)
        assert high == pytest.approx(constant * 1.1)

    def test_varying_data_defers_to_holoviews(self) -> None:
        data = self._image([[1.0, 2.0], [3.0, 4.0]])
        assert plots.Plotter._get_log_scale_clim(data) is None


class TestLegendPosition:
    """Legend placement, in particular the placements outside the plot frame."""

    @pytest.fixture
    def two_curves(self):
        workflow_id = WorkflowId(instrument='test', name='wf', version=1)
        coords = {'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')}
        return {
            DataKey(workflow_id=workflow_id, source_name='det', output_name=name): (
                sc.DataArray(
                    sc.array(dims=['x'], values=values, unit='counts'), coords=coords
                )
            )
            for name, values in (
                ('roi_0', [1.0, 2.0, 3.0]),
                ('roi_1', [4.0, 5.0, 6.0]),
            )
        }

    @staticmethod
    def _line_figure(position: LegendPosition, data: dict):
        params = PlotParams1d(legend=LegendParams(position=position))
        return present_figure(plots.LinePlotter.from_params(params), data)

    def test_default_draws_the_legend_inside_the_frame(self, two_curves):
        figure = self._line_figure(LegendPosition.top_right, two_curves)
        (legend,) = figure.legend
        assert legend.location == 'top_right'
        assert legend not in figure.right

    def test_inside_placement_selects_the_corner(self, two_curves):
        figure = self._line_figure(LegendPosition.bottom_left, two_curves)
        (legend,) = figure.legend
        assert legend.location == 'bottom_left'
        assert legend not in figure.right

    def test_right_moves_the_legend_out_of_the_frame(self, two_curves):
        figure = self._line_figure(LegendPosition.right, two_curves)
        (legend,) = figure.legend
        assert legend in figure.right

    def test_bottom_moves_the_legend_out_of_the_frame(self, two_curves):
        figure = self._line_figure(LegendPosition.bottom, two_curves)
        (legend,) = figure.legend
        assert legend in figure.below

    def test_hidden_drops_the_legend_entries(self, two_curves):
        figure = self._line_figure(LegendPosition.hidden, two_curves)
        assert not any(legend.items for legend in figure.legend)

    def test_overlay_1d_plotter_places_its_legend_beside_the_plot(self):
        """The per-slice overlay is the plot with the most legend entries."""
        params = PlotParams1d(legend=LegendParams(position=LegendPosition.right))
        plotter = plots.Overlay1DPlotter.from_params(params)
        workflow_id = WorkflowId(instrument='test', name='wf', version=1)
        data_key = DataKey(
            workflow_id=workflow_id, source_name='det', output_name='roi'
        )
        data = sc.DataArray(
            sc.array(
                dims=['roi', 'toa'],
                values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                unit='counts',
            ),
            coords={
                'roi': sc.array(dims=['roi'], values=[0, 1], unit=None),
                'toa': sc.array(dims=['toa'], values=[10.0, 20.0, 30.0], unit='us'),
            },
        )
        figure = present_figure(plotter, {data_key: data})
        (legend,) = figure.legend
        assert legend in figure.right

    def test_timeseries_plotter_forwards_the_position(self):
        from ess.livedata.dashboard.plot_params import PlotParamsTimeseries

        params = PlotParamsTimeseries(
            legend=LegendParams(position=LegendPosition.right)
        )
        plotter = plots.LinePlotter.from_timeseries_params(params)
        assert plotter.legend_position is LegendPosition.right

    def test_plotter_without_a_legend_declares_no_position(self):
        assert plots.ImagePlotter.from_params(PlotParams2d()).legend_position is None
