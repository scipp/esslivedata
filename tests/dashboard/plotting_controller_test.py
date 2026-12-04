# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

from typing import ClassVar

import holoviews as hv
import pydantic
import pytest
import scipp as sc

from ess.livedata.config.spectral_coords import SpectralAxis
from ess.livedata.config.workflow_spec import (
    DETECTORS,
    REDUCTION,
    CumulativeOutput,
    DataKey,
    OutputView,
    Temporality,
    WindowOutput,
    WorkflowId,
    WorkflowOutputsBase,
    WorkflowSpec,
)
from ess.livedata.dashboard.data_roles import PRIMARY
from ess.livedata.dashboard.data_service import DataService
from ess.livedata.dashboard.plot_params import (
    PlotDisplayParams1d,
    PlotParams1d,
    PlotParamsTimeseries,
)
from ess.livedata.dashboard.plotting_controller import (
    PlottingController,
    hidden_window_fields,
    since_start_available,
)
from ess.livedata.dashboard.stream_manager import StreamManager
from ess.livedata.workflows.detector_view_specs import DetectorViewOutputs

hv.extension('bokeh')


@pytest.fixture
def data_service():
    """Create a DataService for testing."""
    return DataService()


@pytest.fixture
def stream_manager(data_service):
    """Create a StreamManager for testing."""
    return StreamManager(data_service=data_service)


@pytest.fixture
def plotting_controller(stream_manager):
    """Create a PlottingController for testing."""
    return PlottingController(
        stream_manager=stream_manager,
    )


class TestGetAvailablePlottersFromSpec:
    """Tests for PlottingController.get_available_plotters_from_spec()."""

    def test_returns_compatible_plotters_for_1d_template(self, plotting_controller):
        """Test that 1D output template returns compatible plotters."""

        class TestOutputs(WorkflowOutputsBase):
            i_of_q: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['Q'], shape=[0], unit='counts'),
                    coords={'Q': sc.arange('Q', 0, unit='1/angstrom')},
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        plotters, has_template = plotting_controller.get_available_plotters_from_spec(
            workflow_spec=spec, view_name='i_of_q'
        )

        assert has_template is True
        assert 'lines' in plotters
        assert 'image' not in plotters

    def test_returns_compatible_plotters_for_2d_template(self, plotting_controller):
        """Test that 2D output template returns compatible plotters."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        plotters, has_template = plotting_controller.get_available_plotters_from_spec(
            workflow_spec=spec, view_name='detector'
        )

        assert has_template is True
        assert 'image' in plotters
        assert 'lines' not in plotters

    def test_returns_all_plotters_when_no_template(self, plotting_controller):
        """Test that all plotters are returned as fallback when no template exists."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = pydantic.Field(title='Result')

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        plotters, has_template = plotting_controller.get_available_plotters_from_spec(
            workflow_spec=spec, view_name='result'
        )

        assert has_template is False
        assert len(plotters) > 0
        assert 'lines' in plotters
        assert 'image' in plotters


class TestAvailablePlottersForSelectedRoi:
    """Plotters for a per-ROI output follow the template of the selected ROI."""

    @pytest.fixture
    def spec(self) -> WorkflowSpec:
        return WorkflowSpec(
            instrument='test',
            name='detector_view',
            version=1,
            title='Detector View',
            description='Test',
            outputs=DetectorViewOutputs,
            group=DETECTORS,
        )

    @pytest.mark.parametrize(
        'plot_name',
        ['correlation_histogram_1d', 'correlation_histogram_2d', 'timeseries'],
    )
    def test_scalar_plotters_offered_for_one_roi(
        self, plotting_controller, spec, plot_name
    ):
        plotters, _ = plotting_controller.get_available_plotters_from_spec(
            workflow_spec=spec, view_name='roi_total_in_range', roi=4
        )

        assert plot_name in plotters

    @pytest.mark.parametrize(
        'plot_name',
        ['correlation_histogram_1d', 'correlation_histogram_2d', 'timeseries'],
    )
    def test_scalar_plotters_not_offered_for_all_rois(
        self, plotting_controller, spec, plot_name
    ):
        plotters, _ = plotting_controller.get_available_plotters_from_spec(
            workflow_spec=spec, view_name='roi_total_in_range', roi=None
        )

        assert plot_name not in plotters


class TestGetAvailableOverlays:
    """Tests for PlottingController.get_available_overlays()."""

    def test_returns_empty_for_non_image_plotter(self, plotting_controller):
        """Test that non-image plotters return no overlays."""

        class TestOutputs(WorkflowOutputsBase):
            i_of_q: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['Q'], shape=[0], unit='counts'),
                    coords={'Q': sc.arange('Q', 0, unit='1/angstrom')},
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='lines'
        )

        assert overlays == []

    def test_returns_empty_when_no_roi_outputs(self, plotting_controller):
        """Test that image plotter without ROI outputs returns no overlays."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='image'
        )

        assert overlays == []

    def test_returns_rectangle_overlays_when_available(self, plotting_controller):
        """Test that rectangle overlays are returned when roi_rectangle exists."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )
            roi_rectangle: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['bounds'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('bounds', 0),
                        'x': sc.arange('bounds', 0, unit='m'),
                        'y': sc.arange('bounds', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='image'
        )

        # Image only suggests readback (request is suggested by readback)
        assert len(overlays) == 1
        output_name, plotter_name, _ = overlays[0]
        assert output_name == 'roi_rectangle'
        assert plotter_name == 'rectangles_readback'

    def test_returns_polygon_overlays_when_available(self, plotting_controller):
        """Test that polygon overlays are returned when roi_polygon exists."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )
            roi_polygon: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['vertex'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('vertex', 0),
                        'x': sc.arange('vertex', 0, unit='m'),
                        'y': sc.arange('vertex', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='image'
        )

        # Image only suggests readback (request is suggested by readback)
        assert len(overlays) == 1
        output_name, plotter_name, _ = overlays[0]
        assert output_name == 'roi_polygon'
        assert plotter_name == 'polygons_readback'

    def test_returns_all_overlays_when_both_roi_types_available(
        self, plotting_controller
    ):
        """Test all overlays returned when both rectangles and polygons exist."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )
            roi_rectangle: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['bounds'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('bounds', 0),
                        'x': sc.arange('bounds', 0, unit='m'),
                        'y': sc.arange('bounds', 0, unit='m'),
                    },
                )
            )
            roi_polygon: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['vertex'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('vertex', 0),
                        'x': sc.arange('vertex', 0, unit='m'),
                        'y': sc.arange('vertex', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='image'
        )

        # Image only suggests readbacks (requests are suggested by readbacks)
        assert len(overlays) == 2
        plotter_names = [o[1] for o in overlays]
        assert 'rectangles_readback' in plotter_names
        assert 'polygons_readback' in plotter_names

    def test_overlay_entries_have_correct_structure(self, plotting_controller):
        """Test overlay entries have (output_name, plotter_name, title) structure."""

        class TestOutputs(WorkflowOutputsBase):
            detector: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                )
            )
            roi_rectangle: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['bounds'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('bounds', 0),
                        'x': sc.arange('bounds', 0, unit='m'),
                        'y': sc.arange('bounds', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='image'
        )

        # Check structure of first entry
        assert len(overlays[0]) == 3
        output_name, plotter_name, title = overlays[0]
        assert isinstance(output_name, str)
        assert isinstance(plotter_name, str)
        assert isinstance(title, str)
        # Title should be human readable (from PlotterSpec)
        # Image only suggests readback, not request
        assert title == 'ROI Rectangles'

    def test_readback_layer_suggests_request_overlay(self, plotting_controller):
        """Test that rectangles_readback layer suggests rectangles_request."""

        class TestOutputs(WorkflowOutputsBase):
            roi_rectangle: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['bounds'], shape=[0]),
                    coords={
                        'roi_index': sc.arange('bounds', 0),
                        'x': sc.arange('bounds', 0, unit='m'),
                        'y': sc.arange('bounds', 0, unit='m'),
                    },
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='test_workflow',
            version=1,
            title='Test',
            description='Test',
            outputs=TestOutputs,
            group=REDUCTION,
        )

        overlays = plotting_controller.get_available_overlays(
            workflow_spec=spec, base_plotter_name='rectangles_readback'
        )

        # Readback suggests request
        assert len(overlays) == 1
        output_name, plotter_name, title = overlays[0]
        assert output_name == 'roi_rectangle'
        assert plotter_name == 'rectangles_request'
        assert title == 'Edit ROI Rectangles'


class TestOverlayPatterns:
    """Tests for OVERLAY_PATTERNS constant."""

    def test_image_has_readback_patterns(self):
        """Test that image plotter suggests readback overlays only."""
        from ess.livedata.dashboard.plotter_registry import OVERLAY_PATTERNS

        assert 'image' in OVERLAY_PATTERNS
        patterns = OVERLAY_PATTERNS['image']
        # Image only suggests readbacks (not requests)
        assert len(patterns) == 2
        plotter_names = [p[1] for p in patterns]
        assert 'rectangles_readback' in plotter_names
        assert 'polygons_readback' in plotter_names

    def test_readback_suggests_request(self):
        """Test that readback plotters suggest their corresponding request overlays."""
        from ess.livedata.dashboard.plotter_registry import OVERLAY_PATTERNS

        # rectangles_readback suggests rectangles_request
        assert 'rectangles_readback' in OVERLAY_PATTERNS
        rect_patterns = OVERLAY_PATTERNS['rectangles_readback']
        assert len(rect_patterns) == 1
        assert rect_patterns[0] == ('roi_rectangle', 'rectangles_request')

        # polygons_readback suggests polygons_request
        assert 'polygons_readback' in OVERLAY_PATTERNS
        poly_patterns = OVERLAY_PATTERNS['polygons_readback']
        assert len(poly_patterns) == 1
        assert poly_patterns[0] == ('roi_polygon', 'polygons_request')

    def test_patterns_have_correct_structure(self):
        """Test that patterns are (output_name, plotter_name) tuples."""
        from ess.livedata.dashboard.plotter_registry import OVERLAY_PATTERNS

        for patterns in OVERLAY_PATTERNS.values():
            for pattern in patterns:
                assert len(pattern) == 2
                output_name, plotter_name = pattern
                assert isinstance(output_name, str)
                assert isinstance(plotter_name, str)

    def test_overlay_chain_enforces_order(self):
        """Test that overlay chain enforces image -> readback -> request order."""
        from ess.livedata.dashboard.plotter_registry import OVERLAY_PATTERNS

        # Image can only go to readback
        image_overlays = [p[1] for p in OVERLAY_PATTERNS['image']]
        assert all('readback' in name for name in image_overlays)
        assert not any('request' in name for name in image_overlays)

        # Readback can only go to request
        for key in ['rectangles_readback', 'polygons_readback']:
            if key in OVERLAY_PATTERNS:
                overlays = [p[1] for p in OVERLAY_PATTERNS[key]]
                assert all('request' in name for name in overlays)


class TestHiddenWindowFields:
    """The window-mode control is hidden when the view cannot back its options."""

    def _spec(self, outputs: type[WorkflowOutputsBase]) -> WorkflowSpec:
        return WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=outputs,
            group=REDUCTION,
        )

    @pytest.fixture
    def both_flavors(self) -> WorkflowSpec:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(
                    name='total', title='Total', fields=('cumulative', 'current')
                ),
            )
            current: WindowOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )
            cumulative: CumulativeOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )

        return self._spec(Outputs)

    @pytest.fixture
    def cumulative_only(self) -> WorkflowSpec:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='i_of_q', title='I(Q)', fields=('i_of_q',)),
            )
            i_of_q: sc.DataArray = pydantic.Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['Q'], shape=[0], unit='counts')
                )
            )

        return self._spec(Outputs)

    @pytest.fixture
    def per_update_only(self) -> WorkflowSpec:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='total', title='Total', fields=('counts_total',)),
            )
            counts_total: WindowOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )

        return self._spec(Outputs)

    @pytest.mark.parametrize('params_class', [PlotParams1d, PlotParamsTimeseries])
    def test_shown_when_view_has_both_flavors(
        self, both_flavors: WorkflowSpec, params_class: type[pydantic.BaseModel]
    ) -> None:
        assert hidden_window_fields(params_class, both_flavors, 'total') == frozenset()

    @pytest.mark.parametrize(
        ('params_class', 'field'),
        [(PlotParams1d, 'time_window'), (PlotParamsTimeseries, 'accumulation')],
    )
    def test_hidden_for_cumulative_only_view(
        self,
        cumulative_only: WorkflowSpec,
        params_class: type[pydantic.BaseModel],
        field: str,
    ) -> None:
        assert hidden_window_fields(
            params_class, cumulative_only, 'i_of_q'
        ) == frozenset({field})

    def test_shown_for_per_update_only_view_with_duration_control(
        self, per_update_only: WorkflowSpec
    ) -> None:
        # The duration/aggregation controls still apply; since_start is rejected at
        # config time rather than by hiding them.
        assert (
            hidden_window_fields(PlotParams1d, per_update_only, 'total') == frozenset()
        )

    def test_hidden_for_per_update_only_view_with_cumulative_toggle(
        self, per_update_only: WorkflowSpec
    ) -> None:
        # The toggle offers nothing but the two flavors, so with one missing there
        # is nothing to toggle.
        assert hidden_window_fields(
            PlotParamsTimeseries, per_update_only, 'total'
        ) == frozenset({'accumulation'})

    def test_shown_when_view_unknown(self, both_flavors: WorkflowSpec) -> None:
        assert (
            hidden_window_fields(PlotParamsTimeseries, both_flavors, 'nonexistent')
            == frozenset()
        )

    def test_shown_for_params_without_window_mode(
        self, cumulative_only: WorkflowSpec
    ) -> None:
        # Correlation histograms have no window-mode control to hide.
        assert (
            hidden_window_fields(PlotDisplayParams1d, cumulative_only, 'i_of_q')
            == frozenset()
        )

    def test_hidden_for_default_view_of_unannotated_field(self) -> None:
        class Outputs(WorkflowOutputsBase):
            result: sc.DataArray = pydantic.Field(title='Result')

        # A field with no Temporality annotation is cumulative, and the fallback
        # one-view-per-field resolution therefore backs since_start only.
        assert hidden_window_fields(
            PlotParams1d, self._spec(Outputs), 'result'
        ) == frozenset({'time_window'})


class TestSinceStartAvailable:
    def _spec(self, outputs: type[WorkflowOutputsBase]) -> WorkflowSpec:
        return WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=outputs,
            group=REDUCTION,
        )

    def test_true_when_view_has_since_start_stream(self) -> None:
        from ess.livedata.config.workflow_spec import OutputView

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(
                    name='total',
                    title='Total',
                    fields=('cumulative', 'current'),
                ),
            )
            cumulative: CumulativeOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )
            current: WindowOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )

        spec = self._spec(Outputs)
        assert since_start_available(spec, 'total') is True

    def test_false_for_per_update_only_view(self) -> None:
        from ess.livedata.config.workflow_spec import OutputView

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='total', title='Total', fields=('counts_total',)),
            )
            counts_total: WindowOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0, unit='counts'))
            )

        spec = self._spec(Outputs)
        assert since_start_available(spec, 'total') is False
        # Unknown view name → permissive.
        assert since_start_available(spec, 'nonexistent') is True


class TestCreateExtractorsFromParams:
    """Verify the new ``since_start`` window mode uses LatestValueExtractor."""

    def _make_keys(self) -> list:
        from ess.livedata.config.workflow_spec import DataKey

        wf_id = WorkflowId(instrument='test', name='wf', version=1)
        return [
            DataKey(
                workflow_id=wf_id,
                source_name='src',
                output_name='current',
            )
        ]

    def test_since_start_uses_latest_value_extractor(self) -> None:
        import uuid as _uuid  # noqa: F401  (avoid masking)

        from ess.livedata.dashboard.extractors import LatestValueExtractor
        from ess.livedata.dashboard.plot_params import TimeWindowMode, TimeWindowParams
        from ess.livedata.dashboard.plotting_controller import (
            create_extractors_from_params,
        )

        keys = self._make_keys()
        params = TimeWindowParams(mode=TimeWindowMode.since_start)
        extractors = create_extractors_from_params(keys, params, {})
        assert all(isinstance(e, LatestValueExtractor) for e in extractors.values())

    def test_window_with_zero_duration_uses_latest_value_extractor(self) -> None:
        from ess.livedata.dashboard.extractors import LatestValueExtractor
        from ess.livedata.dashboard.plot_params import TimeWindowMode, TimeWindowParams
        from ess.livedata.dashboard.plotting_controller import (
            create_extractors_from_params,
        )

        keys = self._make_keys()
        params = TimeWindowParams(
            mode=TimeWindowMode.window, window_duration_seconds=0.0
        )
        extractors = create_extractors_from_params(keys, params, {})
        assert all(isinstance(e, LatestValueExtractor) for e in extractors.values())

    def test_window_uses_window_aggregating_extractor(self) -> None:
        from ess.livedata.dashboard.extractors import WindowAggregatingExtractor
        from ess.livedata.dashboard.plot_params import TimeWindowMode, TimeWindowParams
        from ess.livedata.dashboard.plotting_controller import (
            create_extractors_from_params,
        )

        keys = self._make_keys()
        params = TimeWindowParams(
            mode=TimeWindowMode.window, window_duration_seconds=5.0
        )
        extractors = create_extractors_from_params(keys, params, {})
        assert all(
            isinstance(e, WindowAggregatingExtractor) for e in extractors.values()
        )

    def test_required_extractor_ignores_cumulative_temporality(self) -> None:
        # A plotter fixing its extractor never aggregates, so the window params
        # it was handed say nothing about what its data will be put through.
        from ess.livedata.dashboard.extractors import FullHistoryExtractor
        from ess.livedata.dashboard.plot_params import TimeWindowMode, TimeWindowParams
        from ess.livedata.dashboard.plotter_registry import plotter_registry
        from ess.livedata.dashboard.plotting_controller import (
            create_extractors_from_params,
        )

        keys = self._make_keys()
        params = TimeWindowParams(
            mode=TimeWindowMode.window, window_duration_seconds=5.0
        )
        extractors = create_extractors_from_params(
            keys,
            params,
            dict.fromkeys(keys, Temporality.cumulative),
            plotter_registry.get_spec('timeseries'),
        )
        assert all(isinstance(e, FullHistoryExtractor) for e in extractors.values())


class TestAggregationOfCumulativeIsRejected:
    """Summing consecutive messages of a cumulative field double-counts.

    The window controls are hidden for views without a per-update field, but
    ``field_for`` falls back to the cumulative field, so a persisted config can
    still ask for it.
    """

    def _setup(self, controller, temporality, duration_seconds: float):
        from ess.livedata.dashboard.plot_params import (
            PlotParams1d,
            TimeWindowMode,
            TimeWindowParams,
        )

        wf_id = WorkflowId(instrument='test', name='wf', version=1)
        keys = [DataKey(workflow_id=wf_id, source_name='src', output_name='total')]
        params = PlotParams1d(
            time_window=TimeWindowParams(
                mode=TimeWindowMode.window, window_duration_seconds=duration_seconds
            )
        )
        return controller.setup_pipeline(
            keys_by_role={PRIMARY: keys},
            plot_name='lines',
            params=params,
            on_update=lambda: None,
            temporality=dict.fromkeys(keys, temporality),
        )

    def test_aggregating_a_cumulative_field_raises(self, plotting_controller):
        with pytest.raises(ValueError, match='total'):
            self._setup(plotting_controller, Temporality.cumulative, 5.0)

    @pytest.mark.parametrize(
        'temporality', [Temporality.window, Temporality.series, None]
    )
    def test_aggregating_other_temporalities_is_allowed(
        self, plotting_controller, temporality
    ):
        assert self._setup(plotting_controller, temporality, 5.0) is not None

    def test_cumulative_without_aggregation_is_allowed(self, plotting_controller):
        assert self._setup(plotting_controller, Temporality.cumulative, 0.0) is not None


class TestWorkflowSpecFieldFor:
    """Verify ``WorkflowSpec.field_for`` maps (view, windowing) to the backing field."""

    def _spec(self) -> WorkflowSpec:
        from ess.livedata.config.workflow_spec import OutputView

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(
                    name='image',
                    title='Image',
                    fields=('cumulative', 'current'),
                ),
                OutputView(
                    name='total_counts',
                    title='Total',
                    fields=('counts_total',),
                ),
            )
            cumulative: CumulativeOutput = pydantic.Field()
            current: WindowOutput = pydantic.Field()
            counts_total: WindowOutput = pydantic.Field()

        return WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )

    def test_since_start_windowing_resolves_to_cumulative(self) -> None:
        assert (
            self._spec().field_for(
                'image', windowing='since_start', spectral_axis=SpectralAxis.toa
            )
            == 'cumulative'
        )

    def test_per_update_windowing_resolves_to_current(self) -> None:
        assert (
            self._spec().field_for(
                'image', windowing='per_update', spectral_axis=SpectralAxis.toa
            )
            == 'current'
        )

    def test_falls_back_to_other_windowing_when_requested_missing(self) -> None:
        """``total_counts`` only declares ``per_update``; asking for
        ``since_start`` falls back to it."""
        assert (
            self._spec().field_for(
                'total_counts', windowing='since_start', spectral_axis=SpectralAxis.toa
            )
            == 'counts_total'
        )

    def test_falls_back_to_view_name_when_no_view_declared(self) -> None:
        """For unannotated outputs classes, the view name is treated as the
        backing field name."""

        class BareOutputs(WorkflowOutputsBase):
            result: sc.DataArray = pydantic.Field()

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=BareOutputs,
            group=REDUCTION,
        )
        # The auto-generated view maps `result` via since_start. Asking for
        # per_update on this view falls back to since_start.
        assert (
            spec.field_for(
                'result', windowing='per_update', spectral_axis=SpectralAxis.toa
            )
            == 'result'
        )
