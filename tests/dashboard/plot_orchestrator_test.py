# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import asyncio
import copy
import uuid

import pydantic
import pytest
import scipp as sc

from ess.livedata.config.workflow_spec import DataKey
from ess.livedata.dashboard.data_roles import PRIMARY
from ess.livedata.dashboard.plot_data_service import (
    LayerId,
    LayerState,
    PlotDataService,
)
from ess.livedata.dashboard.plot_orchestrator import (
    CellGeometry,
    CellId,
    DataSourceConfig,
    GridId,
    PlotConfig,
    PlotOrchestrator,
    reject_overlapping_cells,
)
from ess.livedata.dashboard.plot_params import PlotParams1d, PlotParamsTimeseries
from ess.livedata.dashboard.plots import PresenterBase


class FakePlotParams(pydantic.BaseModel):
    """Flexible fake params model that accepts any fields."""

    model_config = pydantic.ConfigDict(extra='allow')


# Default geometry used in tests
DEFAULT_GEOMETRY = CellGeometry(row=0, col=0, row_span=1, col_span=1)


class FakePlotterSpec:
    """Fake PlotterSpec for testing."""

    def __init__(self, params_class=FakePlotParams):
        self.params = params_class


class FakePlot:
    """Dummy plot object for testing."""

    pass


class FakePlotter:
    """Fake Plotter for testing."""

    def __init__(self):
        self.kdims = None
        self._initialized_data = None
        self._cached_state = None
        self.compute_calls: list[dict] = []
        # Invoked at the start of compute(); lets tests simulate concurrent
        # events (plotter swap, layer removal) landing mid-build.
        self.on_compute = None
        # Callback injected by the orchestrator for storing rewritten params.
        self.persist_params = None

    def initialize_from_data(self, data):
        self._initialized_data = data

    def create_presenter(self):
        """Return a fake presenter."""
        return FakePresenter(self)

    def compute(self, data, **kwargs):
        if self.on_compute is not None:
            self.on_compute()
        self.compute_calls.append({'data': data, **kwargs})
        result = FakePlot()
        self._cached_state = result
        return result

    def mark_presenters_dirty(self):
        pass

    def get_cached_state(self):
        return self._cached_state

    def has_cached_state(self):
        return self._cached_state is not None

    def __call__(self, data):
        return self.compute(data)


class FakePresenter(PresenterBase):
    """Fake presenter for testing."""

    def present(self, pipe):
        import holoviews as hv

        return hv.DynamicMap(self._plotter, streams=[pipe], cache_size=1)


class FakePipe:
    """Fake HoloViews Pipe for testing."""

    def __init__(self, data):
        self.data = data

    def send(self, data):
        self.data = data


class FakePlottingController:
    """
    Fake PlottingController for testing plot orchestration.

    Uses real StreamManager for data pipeline setup (avoiding duplication of
    subscription logic), but returns fake plots for easy assertion.
    """

    def __init__(self, stream_manager, extractor_factory=None):
        self._stream_manager = stream_manager
        self._extractor_factory = extractor_factory
        self._should_raise = False
        self._exception_to_raise = None
        self._plot_object = FakePlot()
        self._calls: list[dict] = []
        self._pipeline_setups: list[dict] = []
        self._fake_spec = FakePlotterSpec()
        self.created_plotters: list[FakePlotter] = []

    def get_spec(self, plot_name: str) -> FakePlotterSpec:
        """Return a fake plotter spec that accepts any params."""
        return self._fake_spec

    def configure_to_raise(self, exception: Exception) -> None:
        """Configure the controller to raise an exception on create_plot."""
        self._should_raise = True
        self._exception_to_raise = exception

    def reset(self) -> None:
        """Reset the controller to normal behavior."""
        self._should_raise = False
        self._exception_to_raise = None
        self._calls.clear()
        self._pipeline_setups.clear()

    def call_count(self) -> int:
        """Return the number of create_plotter calls."""
        return len(self._calls)

    def get_calls(self) -> list[dict]:
        """Return all recorded calls."""
        return self._calls.copy()

    def get_pipeline_setups(self) -> list[dict]:
        """Return all recorded pipeline setup calls."""
        return self._pipeline_setups.copy()

    def setup_pipeline(
        self,
        keys_by_role,
        plot_name: str,
        params,
        on_update,
        temporality,
        select_by_role=None,
    ):
        """Set up data pipeline using real StreamManager (unified interface)."""
        from ess.livedata.dashboard.data_roles import PRIMARY

        # Extract source_names and output_name from primary keys for assertions
        primary_keys = keys_by_role.get(PRIMARY, [])
        source_names = [key.source_name for key in primary_keys]
        output_name = primary_keys[0].output_name if primary_keys else None

        # Record the call for assertions
        self._pipeline_setups.append(
            {
                'source_names': source_names,
                'output_name': output_name,
                'plot_name': plot_name,
                'temporality': temporality,
            }
        )

        # Use real StreamManager for subscription (avoids duplicating logic)
        extractors = None
        if self._extractor_factory is not None:
            extractors = {
                key: self._extractor_factory()
                for keys in keys_by_role.values()
                for key in keys
            }
        return self._stream_manager.make_stream(
            keys_by_role,
            on_update=on_update,
            extractors=extractors,
            select_by_role=select_by_role,
        )

    def create_plotter(
        self,
        plot_name: str,
        params: dict,
        on_params_changed=None,
    ):
        """Create a fake plotter, recording the call for assertions."""
        self._calls.append(
            {
                'plot_name': plot_name,
                'params': params,
                '_from_create_plotter': True,
            }
        )
        if self._should_raise:
            raise self._exception_to_raise
        plotter = FakePlotter()
        # Stands in for an ROI request plotter rewriting its own params.
        plotter.persist_params = on_params_changed
        self.created_plotters.append(plotter)
        return plotter

    def is_overlayable(self, plot_name: str, params) -> bool:
        """Report 'table' as non-overlayable, standing in for tables/layouts."""
        return plot_name != 'table'


@pytest.fixture
def job_number():
    """Create a test job number."""
    return uuid.uuid4()


def make_plot_config(
    workflow_id,
    source_names=None,
    output_name='test_output',
    plot_name='test_plot',
    params=None,
    roi=None,
):
    """Helper to create a PlotConfig with a single data source."""
    from ess.livedata.dashboard.data_roles import PRIMARY

    if source_names is None:
        source_names = ['source1', 'source2']
    if params is None:
        params = FakePlotParams(param1='value1')
    data_source = DataSourceConfig(
        workflow_id=workflow_id,
        source_names=source_names,
        view_name=output_name,
        roi=roi,
    )
    return PlotConfig(
        data_sources={PRIMARY: data_source},
        plot_name=plot_name,
        params=params,
    )


@pytest.fixture
def plot_config(workflow_id):
    """Create a basic PlotConfig."""
    return make_plot_config(workflow_id)


@pytest.fixture
def plot_cell(plot_config):
    """Create a basic (geometry, config) tuple for tests."""
    return (DEFAULT_GEOMETRY, plot_config)


class _Viewer:
    """Weakref-compatible stand-in for a viewer (real callers are SessionLayer)."""


def add_cell_with_layer(orchestrator, grid_id, geometry, config):
    """Helper to add a cell with a single layer (replaces old add_plot).

    Simulates a viewer by acquiring an interest token on the new layer so
    subsequent data arrivals run plotter.compute eagerly. Production drives
    this from the polling loop on visible tabs. The token is kept alive on
    the orchestrator so it is not gc-collected mid-test (the gate's weakref
    finalizer would otherwise release it).
    """
    cell_id = orchestrator.add_cell(grid_id, geometry)
    layer_id = orchestrator.add_layer(cell_id, config)
    token = _Viewer()
    orchestrator.__dict__.setdefault('_test_viewer_tokens', []).append(token)
    orchestrator.activate_layer(layer_id, token, True)
    return cell_id


@pytest.fixture
def fake_data_service(data_service):
    """The DataService shared with the ActiveJobRegistry (conftest).

    Sharing matters: a commit's generation flip clears the workflow's
    buffers in this instance, exactly as in production where the plot
    pipelines and the registry operate on the same DataService.
    """
    return data_service


@pytest.fixture
def fake_stream_manager(fake_data_service):
    """Create a real StreamManager with FakePipe factory for testing."""
    from ess.livedata.dashboard.stream_manager import StreamManager

    return StreamManager(data_service=fake_data_service)


@pytest.fixture
def fake_plotting_controller(fake_stream_manager):
    """Create a FakePlottingController with StreamManager."""
    return FakePlottingController(stream_manager=fake_stream_manager)


@pytest.fixture
def fake_job_service():
    """Create a real JobService for testing."""
    from ess.livedata.dashboard.job_service import JobService

    return JobService()


@pytest.fixture
def plot_data_service():
    """Create a PlotDataService for testing."""
    return PlotDataService()


@pytest.fixture
def plot_orchestrator(
    job_orchestrator, fake_plotting_controller, fake_data_service, plot_data_service
):
    """Create a PlotOrchestrator with real JobOrchestrator."""
    return PlotOrchestrator(
        plotting_controller=fake_plotting_controller,
        job_orchestrator=job_orchestrator,
        data_service=fake_data_service,
        instrument='dummy',
        plot_data_service=plot_data_service,
    )


def commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec):
    """
    Stage and commit a workflow for testing using public API only.

    Requires the workflow_spec to have params so that JobOrchestrator
    initializes the workflow with staged configs during construction.
    """
    # With params in workflow_spec, the workflow is already initialized
    # with staged configs. Just commit it.
    return job_orchestrator.commit_workflow(workflow_id)


class TestGridManagement:
    """Tests for basic grid creation and removal."""

    def test_add_grid_creates_retrievable_grid(self, plot_orchestrator):
        """Add grid creates retrievable grid with correct config."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=4)

        grid = plot_orchestrator.get_grid(grid_id)
        assert grid is not None
        assert grid.title == 'Test Grid'
        assert grid.nrows == 3
        assert grid.ncols == 4
        assert len(grid.cells) == 0

    def test_remove_grid_makes_it_unretrievable(self, plot_orchestrator):
        """Remove grid makes it unretrievable."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        plot_orchestrator.remove_grid(grid_id)

        assert plot_orchestrator.get_grid(grid_id) is None

    def test_get_all_grids_returns_all_added_grids(self, plot_orchestrator):
        """Get all grids returns all added grids."""
        grid_id_1 = plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        grid_id_2 = plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)

        all_grids = plot_orchestrator.get_all_grids()

        assert len(all_grids) == 2
        assert grid_id_1 in all_grids
        assert grid_id_2 in all_grids
        assert all_grids[grid_id_1].title == 'Grid 1'
        assert all_grids[grid_id_2].title == 'Grid 2'

    def test_get_non_existent_grid_returns_none(self, plot_orchestrator):
        """Get non-existent grid returns None."""
        fake_grid_id = GridId(uuid.uuid4())
        assert plot_orchestrator.get_grid(fake_grid_id) is None

    def test_get_grid_returns_copy_that_can_be_modified_safely(
        self, plot_orchestrator, plot_cell
    ):
        """Modifying returned grid from get_grid does not affect internal state."""
        grid_id = plot_orchestrator.add_grid(title='Original Title', nrows=3, ncols=3)
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        # Get grid and modify it
        grid = plot_orchestrator.get_grid(grid_id)
        grid.title = 'Modified Title'
        grid.nrows = 99
        grid.ncols = 99

        # Verify internal state unchanged
        internal_grid = plot_orchestrator.get_grid(grid_id)
        assert internal_grid.title == 'Original Title'
        assert internal_grid.nrows == 3
        assert internal_grid.ncols == 3

    def test_get_grid_returns_copy_with_cells_that_can_be_modified_safely(
        self, plot_orchestrator, plot_cell, plot_config
    ):
        """Modifying cells in returned grid from get_grid does not affect internal
        state."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get grid and modify a cell's layer config (params is a Pydantic model)
        grid = plot_orchestrator.get_grid(grid_id)
        grid.cells[cell_id].layers[0].config.params.new_param = 'new_value'

        # Verify internal state unchanged
        internal_grid = plot_orchestrator.get_grid(grid_id)
        assert not hasattr(
            internal_grid.cells[cell_id].layers[0].config.params, 'new_param'
        )
        # Geometry is frozen and cannot be modified
        assert internal_grid.cells[cell_id].geometry.row == 0

    def test_get_all_grids_returns_copy_that_can_be_modified_safely(
        self, plot_orchestrator
    ):
        """Modifying returned dict from get_all_grids does not affect internal state."""
        grid_id_1 = plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        grid_id_2 = plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)

        # Get all grids and modify the dict and a grid
        all_grids = plot_orchestrator.get_all_grids()
        all_grids[grid_id_1].title = 'Modified Grid 1'
        del all_grids[grid_id_2]

        # Verify internal state unchanged
        internal_grids = plot_orchestrator.get_all_grids()
        assert len(internal_grids) == 2
        assert internal_grids[grid_id_1].title == 'Grid 1'
        assert grid_id_2 in internal_grids

    def test_get_all_grids_returns_copy_with_cells_that_can_be_modified_safely(
        self, plot_orchestrator, plot_cell
    ):
        """Modifying cells in grids from get_all_grids does not affect internal
        state."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get all grids and modify a cell's layer (params is a Pydantic model)
        all_grids = plot_orchestrator.get_all_grids()
        all_grids[grid_id].cells[cell_id].layers[
            0
        ].config.params.new_param = 'new_value'

        # Verify internal state unchanged
        internal_grid = plot_orchestrator.get_grid(grid_id)
        assert not hasattr(
            internal_grid.cells[cell_id].layers[0].config.params, 'new_param'
        )
        # Geometry is frozen and cannot be modified
        assert internal_grid.cells[cell_id].geometry.row == 0


class TestCellManagement:
    """Tests for cell operations without triggering plot creation."""

    def test_add_cell_to_grid_makes_it_retrievable_in_grid_config(
        self, plot_orchestrator, plot_cell
    ):
        """Add cell to grid makes it retrievable in grid config."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        grid = plot_orchestrator.get_grid(grid_id)
        assert cell_id in grid.cells
        # Verify cell has correct geometry and layer config
        cell = grid.cells[cell_id]
        assert cell.geometry == plot_cell[0]
        assert len(cell.layers) == 1
        assert cell.layers[0].config == plot_cell[1]

    def test_add_cell_rejects_overlapping_geometry(self, plot_orchestrator):
        """Adding a cell that overlaps an existing cell raises ValueError."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        plot_orchestrator.add_cell(
            grid_id, CellGeometry(row=0, col=0, row_span=1, col_span=1)
        )

        with pytest.raises(ValueError, match='overlaps'):
            plot_orchestrator.add_cell(
                grid_id, CellGeometry(row=0, col=0, row_span=1, col_span=2)
            )

    def test_add_cell_allows_adjacent_geometry(self, plot_orchestrator):
        """Cells that touch without overlapping are allowed."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        plot_orchestrator.add_cell(
            grid_id, CellGeometry(row=0, col=0, row_span=1, col_span=1)
        )

        # Directly adjacent cell (shares an edge, no slot) must succeed.
        plot_orchestrator.add_cell(
            grid_id, CellGeometry(row=0, col=1, row_span=1, col_span=1)
        )

        assert len(plot_orchestrator.get_grid(grid_id).cells) == 2

    def test_remove_cell_from_grid_removes_it_from_grid_config(
        self, plot_orchestrator, plot_cell
    ):
        """Remove cell from grid removes it from grid config."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        plot_orchestrator.remove_cell(cell_id)

        grid = plot_orchestrator.get_grid(grid_id)
        assert cell_id not in grid.cells

    def test_get_layer_config_returns_correct_config(
        self, plot_orchestrator, plot_cell, plot_config
    ):
        """Get layer config returns correct config."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get the layer_id from the cell
        grid = plot_orchestrator.get_grid(grid_id)
        layer_id = grid.cells[cell_id].layers[0].layer_id

        retrieved_config = plot_orchestrator.get_layer_config(layer_id)

        assert retrieved_config == plot_config

    def test_update_layer_config_changes_the_config(
        self, plot_orchestrator, plot_cell, plot_config, workflow_id
    ):
        """Update layer config replaces the layer with a new layer_id."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get the original layer_id from the cell
        grid = plot_orchestrator.get_grid(grid_id)
        old_layer_id = grid.cells[cell_id].layers[0].layer_id

        new_config = make_plot_config(
            workflow_id,
            source_names=['new_source'],
            output_name='new_output',
            plot_name='new_plot',
            params=FakePlotParams(new_param='new_value'),
        )
        plot_orchestrator.update_layer_config(old_layer_id, new_config)

        # After update, the layer has a NEW layer_id (this invalidates session caches)
        grid = plot_orchestrator.get_grid(grid_id)
        new_layer_id = grid.cells[cell_id].layers[0].layer_id
        assert new_layer_id != old_layer_id

        retrieved_config = plot_orchestrator.get_layer_config(new_layer_id)
        assert retrieved_config == new_config
        assert retrieved_config.view_name == 'new_output'

    def test_add_multiple_cells_to_same_grid(self, plot_orchestrator, workflow_id):
        """Add multiple cells to same grid."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        geometry_1 = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config_1 = make_plot_config(
            workflow_id,
            source_names=['src1'],
            output_name='out1',
            plot_name='plot1',
            params=FakePlotParams(),
        )
        geometry_2 = CellGeometry(row=1, col=1, row_span=1, col_span=1)
        config_2 = make_plot_config(
            workflow_id,
            source_names=['src2'],
            output_name='out2',
            plot_name='plot2',
            params=FakePlotParams(),
        )

        cell_id_1 = add_cell_with_layer(
            plot_orchestrator, grid_id, geometry_1, config_1
        )
        cell_id_2 = add_cell_with_layer(
            plot_orchestrator, grid_id, geometry_2, config_2
        )

        grid = plot_orchestrator.get_grid(grid_id)
        assert len(grid.cells) == 2
        assert cell_id_1 in grid.cells
        assert cell_id_2 in grid.cells

    def test_add_cells_to_multiple_grids(self, plot_orchestrator, plot_cell):
        """Add cells to multiple grids."""
        grid_id_1 = plot_orchestrator.add_grid(title='Grid 1', nrows=3, ncols=3)
        grid_id_2 = plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)

        cell_id_1 = add_cell_with_layer(
            plot_orchestrator, grid_id_1, plot_cell[0], plot_cell[1]
        )
        cell_id_2 = add_cell_with_layer(
            plot_orchestrator, grid_id_2, plot_cell[0], plot_cell[1]
        )

        grid_1 = plot_orchestrator.get_grid(grid_id_1)
        grid_2 = plot_orchestrator.get_grid(grid_id_2)
        assert cell_id_1 in grid_1.cells
        assert cell_id_2 in grid_2.cells


class TestWorkflowIntegrationAndPlotCreationTiming:
    """Tests for workflow integration and plot creation timing."""

    def test_workflow_commit_after_cell_added_creates_plot(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """Workflow commit AFTER cell added should create plotter eagerly."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        _ = add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        # Commit workflow - plotter is created eagerly (before data arrives)
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Plotter should be created eagerly when job is ready
        assert fake_plotting_controller.call_count() == 1
        calls = fake_plotting_controller.get_calls()
        assert calls[0]['_from_create_plotter'] is True
        assert calls[0]['plot_name'] == plot_cell[1].plot_name

        # Simulate data arrival by populating DataService
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        # Add data for ALL sources (plot requires both source1 and source2)
        for source_name in plot_cell[1].source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=plot_cell[1].view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))

        # Plotter count unchanged (no new plotter created on data arrival)
        assert fake_plotting_controller.call_count() == 1

    def test_workflow_commit_before_cell_added_creates_plot_when_cell_added(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """Adding cell subscribes to workflow, then workflow commit creates plot."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        # Add cell (subscribes to workflow)
        _ = add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for ALL sources
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in plot_cell[1].source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=plot_cell[1].view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))

        # Verify plot was created
        assert fake_plotting_controller.call_count() == 1

    def test_multiple_cells_subscribed_to_same_workflow_all_receive_plots(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """Multiple cells subscribed to same workflow should all receive plots."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        # Add multiple cells with same workflow_id
        geometry_1 = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config_1 = make_plot_config(
            workflow_id,
            source_names=['src1'],
            output_name='out1',
            plot_name='plot1',
            params=FakePlotParams(),
        )
        geometry_2 = CellGeometry(row=1, col=1, row_span=1, col_span=1)
        config_2 = make_plot_config(
            workflow_id,
            source_names=['src2'],
            output_name='out2',
            plot_name='plot2',
            params=FakePlotParams(),
        )

        add_cell_with_layer(plot_orchestrator, grid_id, geometry_1, config_1)
        add_cell_with_layer(plot_orchestrator, grid_id, geometry_2, config_2)

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for both cells
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for config in [config_1, config_2]:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=config.source_names[0],
                output_name=config.view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))

        # Both plots should be created
        assert fake_plotting_controller.call_count() == 2
        calls = fake_plotting_controller.get_calls()
        assert {c['plot_name'] for c in calls} == {'plot1', 'plot2'}

    def test_removed_cell_layer_not_reset_by_commit(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
    ):
        """A removed layer is no longer tracked: a commit does not touch it."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        # Plotter is created unconditionally at add-layer time
        assert fake_plotting_controller.call_count() == 1

        plot_orchestrator.remove_cell(cell_id)

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        # No presentation reset for the removed layer
        assert fake_plotting_controller.call_count() == 1

    def test_update_config_rebinds_layer_to_new_workflow(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_id_2,
        workflow_spec_2,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """Updating the config re-creates the pipeline against the new
        workflow's keys, so its data drives the layer."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get layer_id for the cell
        grid = plot_orchestrator.get_grid(grid_id)
        layer_id = grid.cells[cell_id].layers[0].layer_id

        # Update to different workflow_id
        new_config = make_plot_config(
            workflow_id_2,
            source_names=['new_source'],
            output_name='new_output',
            plot_name='new_plot',
            params=FakePlotParams(),
        )
        plot_orchestrator.update_layer_config(layer_id, new_config)
        calls = fake_plotting_controller.get_calls()
        assert calls[-1]['plot_name'] == 'new_plot'

        commit_workflow_for_test(job_orchestrator, workflow_id_2, workflow_spec_2)
        plot_orchestrator.sync_job_states()

        new_layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        viewer = _Viewer()
        plot_orchestrator.activate_layer(new_layer_id, viewer, True)

        # Simulate data arrival for new workflow
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        result_key = DataKey(
            workflow_id=workflow_id_2,
            source_name='new_source',
            output_name='new_output',
        )
        fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        plotter = fake_plotting_controller.created_plotters[-1]
        assert plotter.compute_calls


class TestTopologyVersion:
    """The topology version bumps on every grid/cell/layer change, and only on
    those -- sessions poll it to reconcile their widgets (replaces the former
    push-based lifecycle notifications)."""

    def test_add_grid_bumps_version(self, plot_orchestrator):
        before = plot_orchestrator.topology_version()
        plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=4)
        assert plot_orchestrator.topology_version() > before

    def test_remove_grid_bumps_version(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        before = plot_orchestrator.topology_version()
        plot_orchestrator.remove_grid(grid_id)
        assert plot_orchestrator.topology_version() > before

    def test_move_grid_bumps_version(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)
        before = plot_orchestrator.topology_version()
        plot_orchestrator.move_grid(id_a, 1)
        assert plot_orchestrator.topology_version() > before

    def test_set_grid_enabled_bumps_version(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)
        before = plot_orchestrator.topology_version()
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        assert plot_orchestrator.topology_version() > before

    def test_replace_grid_bumps_version(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='X', nrows=2, ncols=2)
        before = plot_orchestrator.topology_version()
        plot_orchestrator.replace_grid(grid_id, 'Y', nrows=3, ncols=3)
        assert plot_orchestrator.topology_version() > before

    def test_add_cell_and_layer_bump_version(self, plot_orchestrator, plot_cell):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        before = plot_orchestrator.topology_version()
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])
        assert plot_orchestrator.topology_version() > before

    def test_remove_cell_bumps_version(self, plot_orchestrator, plot_cell):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        before = plot_orchestrator.topology_version()
        plot_orchestrator.remove_cell(cell_id)
        assert plot_orchestrator.topology_version() > before

    def test_remove_layer_bumps_version(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)
        plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        layer_id = plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        before = plot_orchestrator.topology_version()
        plot_orchestrator.remove_layer(layer_id)
        assert plot_orchestrator.topology_version() > before

    def test_removing_the_last_layer_removes_the_cell(
        self, plot_orchestrator, workflow_id
    ):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)
        layer_id = plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))

        plot_orchestrator.remove_layer(layer_id)

        assert cell_id not in plot_orchestrator.peek_grid(grid_id).cells

    def test_update_layer_config_bumps_version(
        self, plot_orchestrator, plot_cell, workflow_id
    ):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        before = plot_orchestrator.topology_version()
        plot_orchestrator.update_layer_config(
            layer_id,
            make_plot_config(
                workflow_id,
                source_names=['new_source'],
                output_name='new_output',
                plot_name='new_plot',
                params=FakePlotParams(),
            ),
        )
        assert plot_orchestrator.topology_version() > before

    def test_set_cell_title_bumps_version(
        self, plot_orchestrator, plot_cell, workflow_id
    ):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        before = plot_orchestrator.topology_version()
        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        assert plot_orchestrator.topology_version() > before

    def test_flush_frames_does_not_bump_version(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
    ):
        """Pure data flow (commit + data arrival + flush) must not bump the
        topology version: it is not a topology change."""
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        after_setup = plot_orchestrator.topology_version()

        for source_name in plot_cell[1].source_names:
            fake_data_service[
                DataKey(
                    workflow_id=workflow_id,
                    source_name=source_name,
                    output_name=plot_cell[1].view_name,
                )
            ] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.sync_job_states()
        plot_orchestrator.flush_frames()

        assert plot_orchestrator.topology_version() == after_setup


class TestTopologyReadPathsTolerateConcurrentRemoval:
    """The update-thread read paths must not raise when the IOLoop thread
    removed the layer they hold a handle to (Hazard 1). Deletes are leaf-first
    and the reads tolerate the resulting KeyError; this exercises that
    deterministically without threads."""

    def _setup_layer(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, make_plot_config(workflow_id)
        )
        return plot_orchestrator.get_cell(cell_id).layers[0].layer_id

    def test_mark_layer_dirty_after_removal_does_not_raise(
        self, plot_orchestrator, workflow_id
    ):
        layer_id = self._setup_layer(plot_orchestrator, workflow_id)
        plot_orchestrator.remove_layer(layer_id)
        # No cell mapping remains; the mark is silently dropped.
        plot_orchestrator._mark_layer_dirty(layer_id)

    def test_pull_and_build_after_removal_returns_false(
        self, plot_orchestrator, workflow_id
    ):
        layer_id = self._setup_layer(plot_orchestrator, workflow_id)
        plot_orchestrator.remove_layer(layer_id)
        assert plot_orchestrator._pull_and_build(layer_id) is False

    def test_reset_layer_presentation_after_removal_does_not_raise(
        self, plot_orchestrator, workflow_id
    ):
        layer_id = self._setup_layer(plot_orchestrator, workflow_id)
        plot_orchestrator.remove_layer(layer_id)
        plot_orchestrator._reset_layer_presentation(layer_id)


class TestMissingIdsAcrossSessions:
    """Ids can vanish between a session's poll and its click (another session
    removed them). Mutators of a gone target are silent no-ops, matching the
    grid-level mutators; creators/updaters, whose user input would otherwise be
    dropped silently, raise KeyError for the widget layer to surface."""

    def test_remove_cell_missing_id_is_noop(self, plot_orchestrator):
        before = plot_orchestrator.topology_version()
        plot_orchestrator.remove_cell(CellId(uuid.uuid4()))
        assert plot_orchestrator.topology_version() == before

    def test_set_cell_title_missing_id_is_noop(self, plot_orchestrator):
        before = plot_orchestrator.topology_version()
        plot_orchestrator.set_cell_title(CellId(uuid.uuid4()), 'Title')
        assert plot_orchestrator.topology_version() == before

    def test_remove_layer_missing_id_is_noop(self, plot_orchestrator):
        before = plot_orchestrator.topology_version()
        plot_orchestrator.remove_layer(LayerId(uuid.uuid4()))
        assert plot_orchestrator.topology_version() == before

    def test_update_layer_config_missing_layer_raises_key_error(
        self, plot_orchestrator, workflow_id
    ):
        with pytest.raises(KeyError, match='no longer exists'):
            plot_orchestrator.update_layer_config(
                LayerId(uuid.uuid4()), make_plot_config(workflow_id)
            )

    def test_add_layer_missing_cell_raises_key_error(
        self, plot_orchestrator, workflow_id
    ):
        with pytest.raises(KeyError, match='no longer exists'):
            plot_orchestrator.add_layer(
                CellId(uuid.uuid4()), make_plot_config(workflow_id)
            )

    def test_add_cell_missing_grid_raises_key_error(self, plot_orchestrator):
        with pytest.raises(KeyError, match='no longer exists'):
            plot_orchestrator.add_cell(GridId(uuid.uuid4()), DEFAULT_GEOMETRY)


class TestErrorHandling:
    """Tests for error handling."""

    def test_plotting_controller_raises_exception_stores_error_in_plot_data_service(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """PlottingController exception stores error in PlotDataService."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id

        # Configure controller to raise on the plotter re-creation that a
        # commit's presentation reset triggers.
        fake_plotting_controller.configure_to_raise(ValueError('Test error'))

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        # Error is stored in PlotDataService for polling-based detection
        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.error_message is not None
        assert 'Test error' in state.error_message

    def test_plotting_controller_raises_exception_orchestrator_remains_usable(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
    ):
        """PlottingController raises exception but orchestrator remains usable."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        fake_plotting_controller.configure_to_raise(
            RuntimeError('Plot creation failed')
        )
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Orchestrator should still be usable
        fake_plotting_controller.reset()
        plot_orchestrator.remove_cell(cell_id)
        assert plot_orchestrator.get_grid(grid_id) is not None


def feed_result_data(data_service, config, workflow_id):
    """Populate DataService with data for all of a plot config's sources."""
    import scipp as sc

    from ess.livedata.config.workflow_spec import DataKey

    for source_name in config.source_names:
        result_key = DataKey(
            workflow_id=workflow_id,
            source_name=source_name,
            output_name=config.view_name,
        )
        data_service[result_key] = sc.DataArray(sc.scalar(1.0))


class TestBuildRobustness:
    """Pull-and-build vs. bad extractors and concurrent swaps/removals."""

    def test_raising_extractor_marks_layer_error_and_flush_survives(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        fake_stream_manager,
    ):
        """A raising extractor must transition the layer to ERROR, not
        propagate out of flush_frames (which would kill the update thread)."""
        from ess.livedata.dashboard.extractors import LatestValueExtractor

        # Subclassing keeps the buffer type the scalar test data fits into.
        class RaisingExtractor(LatestValueExtractor):
            def extract(self, data):
                raise RuntimeError("extractor boom")

        controller = FakePlottingController(
            stream_manager=fake_stream_manager,
            extractor_factory=RaisingExtractor,
        )
        plot_data_service = PlotDataService()
        orchestrator = PlotOrchestrator(
            plotting_controller=controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
        )
        grid_id = orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        config = make_plot_config(workflow_id)
        cell_id = add_cell_with_layer(orchestrator, grid_id, DEFAULT_GEOMETRY, config)
        layer_id = orchestrator.get_cell(cell_id).layers[0].layer_id
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        feed_result_data(fake_data_service, config, workflow_id)

        orchestrator.flush_frames()

        state = plot_data_service.get(layer_id)
        assert state.state is LayerState.ERROR
        assert "extractor boom" in state.error_message

    def test_layer_recovers_from_transient_extraction_error(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        fake_stream_manager,
    ):
        """A fault that clears must not leave the layer stuck in ERROR: the
        next successful build is evidence the layer is healthy again."""
        from ess.livedata.dashboard.extractors import LatestValueExtractor

        fail = [True]

        class FlakyExtractor(LatestValueExtractor):
            def extract(self, data):
                if fail[0]:
                    raise RuntimeError("extractor boom")
                return super().extract(data)

        controller = FakePlottingController(
            stream_manager=fake_stream_manager, extractor_factory=FlakyExtractor
        )
        plot_data_service = PlotDataService()
        orchestrator = PlotOrchestrator(
            plotting_controller=controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
        )
        grid_id = orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        config = make_plot_config(workflow_id)
        cell_id = add_cell_with_layer(orchestrator, grid_id, DEFAULT_GEOMETRY, config)
        layer_id = orchestrator.get_cell(cell_id).layers[0].layer_id
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        feed_result_data(fake_data_service, config, workflow_id)
        orchestrator.flush_frames()
        assert plot_data_service.get(layer_id).state is LayerState.ERROR

        fail[0] = False
        feed_result_data(fake_data_service, config, workflow_id)
        orchestrator.flush_frames()

        state = plot_data_service.get(layer_id)
        assert state.state is LayerState.READY
        assert state.error_message is None
        assert state.has_displayable_plot()

    def test_stale_build_does_not_mark_swapped_plotter_ready(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """A build whose plotter is replaced mid-compute (job restart on the
        UI thread) must not transition the replacement: it has no cached
        state, so READY would render an empty plot."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        feed_result_data(fake_data_service, plot_cell[1], workflow_id)

        old_plotter = fake_plotting_controller.created_plotters[0]
        new_plotter = FakePlotter()
        old_plotter.on_compute = lambda: plot_data_service.job_started(
            layer_id, new_plotter
        )

        plot_orchestrator.flush_frames()

        assert old_plotter.compute_calls  # the stale build did run
        state = plot_data_service.get(layer_id)
        assert state.plotter is new_plotter
        assert state.state is LayerState.WAITING_FOR_DATA

    def test_layer_removed_during_activation_build_is_tolerated(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """Removing the layer while its 0→1 activation build runs (UI thread
        racing the polling thread) must not raise out of activate_layer."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = plot_orchestrator.add_cell(grid_id, plot_cell[0])
        layer_id = plot_orchestrator.add_layer(cell_id, plot_cell[1])
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        feed_result_data(fake_data_service, plot_cell[1], workflow_id)
        plot_orchestrator.flush_frames()  # no viewer yet: dirty marks dropped

        plotter = fake_plotting_controller.created_plotters[0]
        plotter.on_compute = lambda: plot_orchestrator.remove_layer(layer_id)

        token = _Viewer()
        plot_orchestrator.activate_layer(layer_id, token, True)

        assert plotter.compute_calls  # the build ran and triggered the removal
        assert plot_data_service.get(layer_id) is None


class TestCleanupAndResourceManagement:
    """Tests for cleanup and resource management."""

    def test_remove_grid_with_multiple_cells_untracks_all_layers(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
    ):
        """Removing a grid untracks every layer: a commit resets none of them."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        for i in range(3):
            geometry = CellGeometry(row=i, col=0, row_span=1, col_span=1)
            config = make_plot_config(
                workflow_id,
                source_names=[f'src{i}'],
                output_name=f'out{i}',
                plot_name=f'plot{i}',
                params=FakePlotParams(),
            )
            add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)
        assert fake_plotting_controller.call_count() == 3

        plot_orchestrator.remove_grid(grid_id)
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        assert plot_orchestrator.get_grid(grid_id) is None
        assert fake_plotting_controller.call_count() == 3

    def test_shutdown_all_grids_removed(self, plot_orchestrator):
        """Shutdown should remove all grids."""
        plot_orchestrator.add_grid(title='Grid 1', nrows=3, ncols=3)
        plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)

        plot_orchestrator.shutdown()

        assert len(plot_orchestrator.get_all_grids()) == 0

    def test_remove_last_plot_from_grid_grid_still_exists(
        self, plot_orchestrator, plot_cell
    ):
        """Remove last plot from grid should not remove the grid itself."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        plot_orchestrator.remove_cell(cell_id)

        # Grid should still exist
        grid = plot_orchestrator.get_grid(grid_id)
        assert grid is not None
        assert len(grid.cells) == 0


class TestEdgeCasesAndComplexScenarios:
    """Tests for edge cases and complex scenarios."""

    def test_remove_grid_layer_not_reset_by_commit(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
    ):
        """Removing a grid untracks its layers: a commit does not touch them."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])
        assert fake_plotting_controller.call_count() == 1

        plot_orchestrator.remove_grid(grid_id)
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        assert plot_orchestrator.get_grid(grid_id) is None
        assert fake_plotting_controller.call_count() == 1


class TestCellRetrieval:
    """Test that cells can be retrieved via get_cell and PlotDataService."""

    def test_get_cell_returns_cell_config(self, plot_orchestrator, plot_cell):
        """get_cell should return the cell config."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        cell = plot_orchestrator.get_cell(cell_id)
        assert cell is not None
        assert cell.geometry == plot_cell[0]
        assert len(cell.layers) == 1
        assert cell.layers[0].config == plot_cell[1]

    def test_plot_data_service_has_data_after_workflow_commits(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        plot_data_service,
    ):
        """PlotDataService should have data after workflow commits and data arrives."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        cell = plot_orchestrator.get_cell(cell_id)
        layer_id = cell.layers[0].layer_id

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for ALL sources
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in plot_cell[1].source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=plot_cell[1].view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        # PlotDataService should have data for the layer
        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.plotter.has_cached_state()  # Has computed data
        assert state.error_message is None

    def test_plot_data_service_has_error_when_plot_creation_fails(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        fake_stream_manager,
    ):
        """PlotDataService should have error when plot creation fails."""
        # Create plotting controller configured to fail
        failing_controller = FakePlottingController(stream_manager=fake_stream_manager)
        failing_controller.configure_to_raise(ValueError("Plot creation failed"))

        plot_data_service = PlotDataService()
        plot_orchestrator = PlotOrchestrator(
            plotting_controller=failing_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            config_store=None,
            plot_data_service=plot_data_service,
        )

        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        geometry = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source1'],
            output_name='test_output',
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        cell_id = add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)

        cell = plot_orchestrator.get_cell(cell_id)
        layer_id = cell.layers[0].layer_id

        # Commit workflow - this triggers eager plotter creation which will fail
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # PlotDataService should have error for the layer
        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.error_message is not None
        assert "Plot creation failed" in state.error_message

    def test_late_subscriber_can_retrieve_existing_grids_and_plot_state(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        fake_job_service,
    ):
        """
        Simulate late subscriber scenario: plots exist, new UI component
        initializes and retrieves grid config and plot state from PlotDataService.
        """
        plot_data_service = PlotDataService()
        plot_orchestrator = PlotOrchestrator(
            plotting_controller=fake_plotting_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            config_store=None,
            plot_data_service=plot_data_service,
        )

        # Create grid with multiple cells
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        cell_ids = []
        for i in range(3):
            geometry = CellGeometry(row=i, col=0, row_span=1, col_span=1)
            config = make_plot_config(
                workflow_id,
                source_names=[f'source_{i}'],
                output_name=f'output_{i}',
                plot_name=f'plot_{i}',
                params=FakePlotParams(),
            )
            cell_id = add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)
            cell_ids.append(cell_id)

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for all cells
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for i in range(3):
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=f'source_{i}',
                output_name=f'output_{i}',
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        # Simulate late subscriber (new session, page reload, etc.)
        # Late subscriber retrieves grid config
        grids = plot_orchestrator.get_all_grids()
        assert grid_id in grids

        grid_config = grids[grid_id]
        assert len(grid_config.cells) == 3

        # Late subscriber retrieves plot state from PlotDataService
        for cell_id in cell_ids:
            cell = plot_orchestrator.get_cell(cell_id)
            for layer in cell.layers:
                state = plot_data_service.get(layer.layer_id)
                assert state is not None
                assert state.error_message is None
                assert state.plotter.has_cached_state()  # Has computed data

    def test_layer_config_update_recreates_plotter_with_running_workflow(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        fake_plotting_controller,
        plot_data_service,
    ):
        """
        When layer config is updated and workflow is running, plotter is recreated.
        """
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Get layer_id and config
        cell = plot_orchestrator.get_cell(cell_id)
        layer_id = cell.layers[0].layer_id
        config = cell.layers[0].config

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for ALL sources
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in config.source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=config.view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        # Verify layer has data in PlotDataService
        state1 = plot_data_service.get(layer_id)
        assert state1 is not None
        assert state1.plotter.has_cached_state()

        # Update layer config while workflow is still running
        new_config = make_plot_config(
            workflow_id,
            source_names=['new_source'],
            output_name='new_output',
            plot_name='new_plot',
            params=FakePlotParams(),
        )
        plot_orchestrator.update_layer_config(layer_id, new_config)

        # Simulate data arrival for new config
        result_key2 = DataKey(
            workflow_id=workflow_id,
            source_name='new_source',
            output_name='new_output',
        )
        fake_data_service[result_key2] = sc.DataArray(sc.scalar(2.0))

        # Verify plotter was recreated with new config
        assert fake_plotting_controller.call_count() == 2
        setups = fake_plotting_controller.get_pipeline_setups()
        assert setups[1]['source_names'] == ['new_source']
        assert setups[1]['output_name'] == 'new_output'

    def test_plot_data_service_cleared_when_cell_removed(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        plot_data_service,
    ):
        """PlotDataService should be cleaned up when cell is removed."""
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        cell = plot_orchestrator.get_cell(cell_id)
        layer_id = cell.layers[0].layer_id

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for ALL sources
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in plot_cell[1].source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=plot_cell[1].view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        # Verify layer has data in PlotDataService
        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.plotter.has_cached_state()

        # Remove cell
        plot_orchestrator.remove_cell(cell_id)

        # PlotDataService should no longer have the layer
        assert plot_data_service.get(layer_id) is None

        # get_cell should raise KeyError since cell doesn't exist
        import pytest

        with pytest.raises(KeyError):
            plot_orchestrator.get_cell(cell_id)


class TestSourceNameFiltering:
    """Test that plots only create when their specific source_names have data."""

    def test_plotter_created_when_workflow_commits(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """
        Plotter is created eagerly when workflow commits.

        With the simplified architecture, plotter creation happens when the
        workflow starts (job committed), not when data arrives. The data
        pipeline handles filtering by source_name.
        """
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        # Create a plot that wants data from source_A
        geometry = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source_A'],  # Plot wants source_A
            output_name='test_output',
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)

        # Commit workflow - plotter is created eagerly
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Plotter created when workflow commits (regardless of data)
        assert fake_plotting_controller.call_count() == 1, (
            "Plotter should be created when workflow commits"
        )
        calls = fake_plotting_controller.get_calls()
        assert calls[0]['_from_create_plotter'] is True

    def test_plot_created_progressively_as_sources_arrive(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """
        Plot with multiple source_names created as soon as first source has data.

        A plot wanting sources [A, B] should create when only A has data,
        then update automatically when B arrives (progressive plotting).
        """
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)

        # Create a plot that wants data from BOTH source_A and source_B
        geometry = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source_A', 'source_B'],  # Plot wants BOTH
            output_name='test_output',
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)

        # Commit workflow
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Simulate data arrival for source_A only
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        result_key_A = DataKey(
            workflow_id=workflow_id,
            source_name='source_A',
            output_name='test_output',
        )
        fake_data_service[result_key_A] = sc.DataArray(sc.scalar(1.0))

        # Plotter SHOULD be created with partial data (progressive plotting)
        assert fake_plotting_controller.call_count() == 1, (
            "Plotter should be created as soon as first source has data"
        )
        calls = fake_plotting_controller.get_calls()
        # With multi-session architecture, create_plotter is called
        assert calls[0]['_from_create_plotter'] is True

        # When source_B arrives, the DynamicMap will automatically update
        # (no new create_plot call needed - the existing plot subscribes to updates)
        result_key_B = DataKey(
            workflow_id=workflow_id,
            source_name='source_B',
            output_name='test_output',
        )
        fake_data_service[result_key_B] = sc.DataArray(sc.scalar(2.0))

        # Still only 1 create_plot call (plot updates via streaming, not recreation)
        assert fake_plotting_controller.call_count() == 1

    def test_immediate_creation_when_subscribing_to_running_job_with_correct_sources(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """
        When subscribing to already-running job, plot creates if sources exist.

        This tests the "late subscription" path where workflow is already
        running and has data for the plot's source_names.
        """
        # Commit workflow FIRST
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Add data for source_A
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        result_key_A = DataKey(
            workflow_id=workflow_id,
            source_name='source_A',
            output_name='test_output',
        )
        fake_data_service[result_key_A] = sc.DataArray(sc.scalar(1.0))

        # NOW add the plot (late subscription)
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        geometry = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source_A'],
            output_name='test_output',
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)

        # Plot should be created immediately (data already exists)
        assert fake_plotting_controller.call_count() == 1, (
            "Plot should be created immediately when subscribing to running job"
        )

    def test_late_subscription_creates_plotter_immediately(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """
        Late subscription creates plotter immediately when workflow running.

        With eager plotter creation, subscribing to an already-running workflow
        creates the plotter immediately. The data pipeline handles filtering
        by source_name.
        """
        # Commit workflow FIRST
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # NOW add the plot wanting source_A (late subscription)
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        geometry = CellGeometry(row=0, col=0, row_span=1, col_span=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source_A'],
            output_name='test_output',
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        add_cell_with_layer(plot_orchestrator, grid_id, geometry, config)

        # Plotter is created immediately (workflow already running)
        assert fake_plotting_controller.call_count() == 1, (
            "Plotter should be created when subscribing to running workflow"
        )


class TestPlotConfigIsStatic:
    """Tests for PlotConfig.is_static() method."""

    def test_is_static_returns_true_for_single_data_source_with_empty_source_names(
        self, workflow_id
    ):
        """Static overlay marker: single data source with empty source_names."""
        from ess.livedata.dashboard.data_roles import PRIMARY

        data_source = DataSourceConfig(
            workflow_id=workflow_id,
            source_names=[],  # Empty source_names = static
            view_name='My Custom Overlay',
        )
        config = PlotConfig(
            data_sources={PRIMARY: data_source},
            plot_name='rectangles',
            params=FakePlotParams(),
        )
        assert config.is_static() is True

    def test_is_static_returns_false_for_single_data_source_with_source_names(
        self, workflow_id
    ):
        """Normal plot: single data source with actual source_names."""
        from ess.livedata.dashboard.data_roles import PRIMARY

        data_source = DataSourceConfig(
            workflow_id=workflow_id,
            source_names=['source1'],
            view_name='result',
        )
        config = PlotConfig(
            data_sources={PRIMARY: data_source},
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        assert config.is_static() is False

    def test_is_static_returns_false_for_empty_data_sources(self, workflow_id):
        """Edge case: empty data_sources dict is not static (invalid config)."""
        config = PlotConfig(
            data_sources={},
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        assert config.is_static() is False

    def test_is_static_returns_false_for_multiple_data_sources(self, workflow_id):
        """Future correlation histograms: multiple data sources are not static."""
        from ess.livedata.dashboard.data_roles import PRIMARY, X_AXIS

        data_source1 = DataSourceConfig(
            workflow_id=workflow_id,
            source_names=[],
            view_name='output1',
        )
        data_source2 = DataSourceConfig(
            workflow_id=workflow_id,
            source_names=[],
            view_name='output2',
        )
        config = PlotConfig(
            data_sources={PRIMARY: data_source1, X_AXIS: data_source2},
            plot_name='test_plot',
            params=FakePlotParams(),
        )
        assert config.is_static() is False

    def test_static_config_can_access_output_name(self, workflow_id):
        """Static overlay's output_name holds the user's custom name."""
        from ess.livedata.dashboard.data_roles import PRIMARY

        data_source = DataSourceConfig(
            workflow_id=workflow_id,
            source_names=[],
            view_name='My Rectangles',
        )
        config = PlotConfig(
            data_sources={PRIMARY: data_source},
            plot_name='rectangles',
            params=FakePlotParams(),
        )
        assert config.view_name == 'My Rectangles'


class TestDataSubscriptionCleanup:
    """Tests for data subscription cleanup on workflow restart."""

    def test_workflow_restart_cleans_up_old_data_subscription(
        self,
        plot_orchestrator,
        plot_cell,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
    ):
        """When workflow restarts, old data subscription is unregistered."""
        # Add cell with layer
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        # Commit workflow to create first data subscription
        job_ids_1 = commit_workflow_for_test(
            job_orchestrator, workflow_id, workflow_spec
        )

        # Check subscriber count after first commit
        initial_subscriber_count = len(fake_data_service._subscribers)
        assert initial_subscriber_count >= 1

        # Restart workflow (stop + start)
        job_orchestrator.stop_workflow(workflow_id)
        job_ids_2 = commit_workflow_for_test(
            job_orchestrator, workflow_id, workflow_spec
        )

        # Subscriber count should stay the same (old cleaned up, new added)
        assert len(fake_data_service._subscribers) == initial_subscriber_count
        # Job numbers should be different
        assert job_ids_1[0].job_number != job_ids_2[0].job_number

    def test_layer_removal_cleans_up_data_subscription(
        self,
        plot_orchestrator,
        plot_cell,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
    ):
        """When layer is removed, its data subscription is unregistered."""
        # Add cell with layer
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )

        # Commit workflow to create data subscription
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        # Check subscriber count
        subscriber_count_with_layer = len(fake_data_service._subscribers)
        assert subscriber_count_with_layer >= 1

        # Remove the cell (which removes the layer)
        plot_orchestrator.remove_cell(cell_id)

        # Subscriber should be removed
        assert len(fake_data_service._subscribers) == subscriber_count_with_layer - 1


class TestPlotAfterWorkflowStopped:
    """A layer created after the workflow has stopped binds to the retained
    buffered data from the previous job and ends up in the STOPPED state
    with a cached plot."""

    def _add_data(self, fake_data_service, workflow_id, config):
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in config.source_names:
            key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=config.view_name,
            )
            fake_data_service[key] = sc.DataArray(sc.scalar(1.0))

    def test_new_layer_after_stop_displays_retained_data(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        plot_data_service,
    ):
        from ess.livedata.dashboard.plot_data_service import LayerState

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._add_data(fake_data_service, workflow_id, plot_cell[1])
        job_orchestrator.stop_workflow(workflow_id)

        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id

        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.state == LayerState.STOPPED
        assert state.plotter is not None
        assert state.plotter.has_cached_state()

    def test_update_layer_config_after_stop_displays_retained_data(
        self,
        plot_orchestrator,
        plot_cell,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_data_service,
        plot_data_service,
    ):
        from ess.livedata.dashboard.plot_data_service import LayerState

        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        original_layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._add_data(fake_data_service, workflow_id, plot_cell[1])
        job_orchestrator.stop_workflow(workflow_id)

        plot_orchestrator.update_layer_config(original_layer_id, plot_cell[1])

        new_layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        assert new_layer_id != original_layer_id

        # Simulate the polling loop discovering the replaced layer.
        _new_layer_viewer = _Viewer()
        plot_orchestrator.activate_layer(new_layer_id, _new_layer_viewer, True)

        state = plot_data_service.get(new_layer_id)
        assert state is not None
        assert state.state == LayerState.STOPPED
        assert state.plotter.has_cached_state()

    def test_new_layer_with_workflow_never_run_is_stopped_without_plot(
        self,
        plot_orchestrator,
        plot_cell,
        plot_data_service,
    ):
        from ess.livedata.dashboard.plot_data_service import LayerState

        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, plot_cell[0], plot_cell[1]
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id

        state = plot_data_service.get(layer_id)
        assert state is not None
        assert state.state == LayerState.STOPPED
        assert not state.has_displayable_plot()


class TestTitleResolver:
    """Tests for TitleResolver construction in multi-layer cells."""

    def test_all_layers_include_output_in_label_when_output_names_differ(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        """When layers in a cell have different output names, all layers must
        include the output name in legend labels — not just the second one.

        Commits the workflow before adding layers so that _on_all_jobs_ready
        fires synchronously for each add_layer call. This reproduces the real
        dashboard scenario where workflows are already running when the grid
        is configured.
        """
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        # Commit workflow first so it is already running
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)

        config_a = make_plot_config(
            workflow_id,
            source_names=['monitor_0'],
            output_name='output_a',
        )
        config_b = make_plot_config(
            workflow_id,
            source_names=['monitor_0'],
            output_name='output_b',
        )

        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)
        layer_a_id = plot_orchestrator.add_layer(cell_id, config_a)
        layer_b_id = plot_orchestrator.add_layer(cell_id, config_b)
        # Simulate the polling loop activating both layers' viewers.
        _viewer_a = _Viewer()
        _viewer_b = _Viewer()
        plot_orchestrator.activate_layer(layer_a_id, _viewer_a, True)
        plot_orchestrator.activate_layer(layer_b_id, _viewer_b, True)

        # Simulate data arrival for both layers
        for output_name in ('output_a', 'output_b'):
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name='monitor_0',
                output_name=output_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        assert len(fake_plotting_controller.created_plotters) == 2
        for plotter in fake_plotting_controller.created_plotters:
            assert len(plotter.compute_calls) == 1
            resolver = plotter.compute_calls[0].get('title_resolver')
            assert resolver is not None
            assert resolver.include_output_in_label is True


class TestTitleResolverOutputViews:
    """The resolver maps backing field names to their owning view's title."""

    @pytest.fixture
    def workflow_spec(self, workflow_id):
        """A spec whose single view bundles a cumulative and a window field."""
        import scipp as sc

        from ess.livedata.config.workflow_spec import (
            REDUCTION,
            CumulativeOutput,
            OutputView,
            WindowOutput,
            WorkflowOutputsBase,
            WorkflowSpec,
        )

        class Params(pydantic.BaseModel):
            threshold: float = 100.0

        class ViewedOutputs(WorkflowOutputsBase):
            output_views = (
                OutputView(
                    name='histogram',
                    title='Histogram',
                    fields=('cumulative', 'current'),
                ),
            )

            cumulative: CumulativeOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
                title='Cumulative',
            )
            current: WindowOutput = pydantic.Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
                title='Current',
            )

        return WorkflowSpec(
            instrument=workflow_id.instrument,
            name=workflow_id.name,
            version=workflow_id.version,
            title='Test Workflow',
            description='A test workflow',
            source_names=['source1'],
            params=Params,
            aux_sources=None,
            outputs=ViewedOutputs,
            group=REDUCTION,
        )

    def test_backing_field_resolves_to_view_title(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)
        config = make_plot_config(
            workflow_id, source_names=['source1'], output_name='histogram'
        )
        add_cell_with_layer(plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config)

        fake_data_service[
            DataKey(
                workflow_id=workflow_id,
                source_name='source1',
                output_name='current',
            )
        ] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()

        (plotter,) = fake_plotting_controller.created_plotters
        resolver = plotter.compute_calls[0]['title_resolver']
        assert resolver.output('cumulative') == 'Histogram'
        assert resolver.output('current') == 'Histogram'
        assert resolver.output('unknown_field') == 'unknown_field'


class TestRoiSelection:
    """A layer with a selected ROI plots that ROI of a per-ROI output."""

    @staticmethod
    def _per_roi(rois: list[int]):
        """Per-ROI totals of the drawn ``rois``, the value of ROI i being 10*i."""
        import scipp as sc

        return sc.DataArray(
            sc.array(dims=['roi'], values=[10.0 * i for i in rois], unit='counts'),
            coords={
                'roi': sc.array(dims=['roi'], values=rois, unit=None, dtype='int32'),
                'detector_pixels': sc.array(dims=['roi'], values=[2.0] * len(rois)),
            },
        )

    def _plot_roi(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_data_service,
        workflow_id,
        workflow_spec,
        rois_by_source: dict[str, list[int]],
    ):
        """Plot ROI 4 of 'result' while ``rois_by_source`` are drawn.

        Returns the id of the layer.
        """
        from ess.livedata.config.workflow_spec import DataKey

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)
        config = make_plot_config(
            workflow_id,
            source_names=list(rois_by_source),
            output_name='result',
            roi=4,
        )
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
        )
        for source_name, rois in rois_by_source.items():
            key = DataKey(
                workflow_id=workflow_id, source_name=source_name, output_name='result'
            )
            fake_data_service[key] = self._per_roi(rois)
        plot_orchestrator.flush_frames()
        return plot_orchestrator.get_cell(cell_id).layers[0].layer_id

    def test_roi_survives_a_save_load_round_trip(self, plot_orchestrator, workflow_id):
        from ess.livedata.dashboard.data_roles import PRIMARY

        grid_id = plot_orchestrator.add_grid(title='G', nrows=1, ncols=1)
        add_cell_with_layer(
            plot_orchestrator,
            grid_id,
            DEFAULT_GEOMETRY,
            make_plot_config(workflow_id, roi=4),
        )

        data = plot_orchestrator.serialize_grid(grid_id)
        parsed = plot_orchestrator.parse_raw_cell(data['cells'][0])

        assert parsed.layers[0].config.data_sources[PRIMARY].roi == 4

    def test_layer_without_roi_serializes_without_roi_key(
        self, plot_orchestrator, workflow_id
    ):
        from ess.livedata.dashboard.data_roles import PRIMARY

        grid_id = plot_orchestrator.add_grid(title='G', nrows=1, ncols=1)
        add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, make_plot_config(workflow_id)
        )

        data = plot_orchestrator.serialize_grid(grid_id)

        assert 'roi' not in data['cells'][0]['layers'][0]['data_sources'][PRIMARY]

    def test_plotter_receives_only_the_selected_roi(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        workflow_id,
        workflow_spec,
    ):
        from ess.livedata.dashboard.data_roles import PRIMARY

        self._plot_roi(
            plot_orchestrator,
            job_orchestrator,
            fake_data_service,
            workflow_id,
            workflow_spec,
            {'source1': [0, 4], 'source2': [4, 6]},
        )

        (plotter,) = fake_plotting_controller.created_plotters
        primary = plotter.compute_calls[-1]['data'][PRIMARY]
        assert {key.source_name: da.value for key, da in primary.items()} == {
            'source1': 40.0,
            'source2': 40.0,
        }
        assert all(da.coords['roi'].value == 4 for da in primary.values())

    def test_sources_without_the_roi_are_left_out(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        workflow_id,
        workflow_spec,
    ):
        from ess.livedata.dashboard.data_roles import PRIMARY

        self._plot_roi(
            plot_orchestrator,
            job_orchestrator,
            fake_data_service,
            workflow_id,
            workflow_spec,
            {'source1': [0, 4], 'source2': [0, 6]},
        )

        (plotter,) = fake_plotting_controller.created_plotters
        primary = plotter.compute_calls[-1]['data'][PRIMARY]
        assert [key.source_name for key in primary] == ['source1']

    def test_nothing_is_computed_while_the_roi_is_not_drawn(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        workflow_id,
        workflow_spec,
    ):
        self._plot_roi(
            plot_orchestrator,
            job_orchestrator,
            fake_data_service,
            workflow_id,
            workflow_spec,
            {'source1': [0, 1], 'source2': [6]},
        )

        (plotter,) = fake_plotting_controller.created_plotters
        assert plotter.compute_calls == []

    def test_layer_waits_for_data_again_when_its_roi_is_removed(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        workflow_id,
        workflow_spec,
    ):
        from ess.livedata.config.workflow_spec import DataKey

        layer_id = self._plot_roi(
            plot_orchestrator,
            job_orchestrator,
            fake_data_service,
            workflow_id,
            workflow_spec,
            {'source1': [4]},
        )
        assert plot_data_service.get(layer_id).state is LayerState.READY
        key = DataKey(
            workflow_id=workflow_id, source_name='source1', output_name='result'
        )

        fake_data_service[key] = self._per_roi([0])
        plot_orchestrator.flush_frames()

        snapshot = plot_data_service.get(layer_id)
        assert snapshot.state is LayerState.WAITING_FOR_DATA
        assert not snapshot.plotter.has_cached_state()

        fake_data_service[key] = self._per_roi([0, 4])
        plot_orchestrator.flush_frames()

        snapshot = plot_data_service.get(layer_id)
        assert snapshot.state is LayerState.READY
        assert len(snapshot.plotter.compute_calls) == 1

    def test_title_names_the_roi(
        self,
        plot_orchestrator,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        workflow_id,
        workflow_spec,
    ):
        self._plot_roi(
            plot_orchestrator,
            job_orchestrator,
            fake_data_service,
            workflow_id,
            workflow_spec,
            {'source1': [4]},
        )

        (plotter,) = fake_plotting_controller.created_plotters
        resolver = plotter.compute_calls[-1]['title_resolver']
        assert resolver.output('result') == 'Result, roi=4'


@pytest.fixture
def mixed_temporality_spec(workflow_id):
    """A spec whose ``histogram`` view backs both window modes, ``total`` one."""
    import scipp as sc

    from ess.livedata.config.workflow_spec import (
        REDUCTION,
        CumulativeOutput,
        OutputView,
        WindowOutput,
        WorkflowOutputsBase,
        WorkflowSpec,
    )

    class Params(pydantic.BaseModel):
        threshold: float = 100.0

    class MixedOutputs(WorkflowOutputsBase):
        output_views = (
            OutputView(
                name='histogram',
                title='Histogram',
                fields=('cumulative', 'current'),
            ),
            OutputView(name='total', title='Total', fields=('total',)),
        )

        cumulative: CumulativeOutput = pydantic.Field(
            default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
            title='Cumulative',
        )
        current: WindowOutput = pydantic.Field(
            default_factory=lambda: sc.DataArray(sc.scalar(0.0)), title='Current'
        )
        total: CumulativeOutput = pydantic.Field(
            default_factory=lambda: sc.DataArray(sc.scalar(0.0)), title='Total'
        )

    return WorkflowSpec(
        instrument=workflow_id.instrument,
        name=workflow_id.name,
        version=workflow_id.version,
        title='Test Workflow',
        description='A test workflow',
        source_names=['source1'],
        params=Params,
        aux_sources=None,
        outputs=MixedOutputs,
        group=REDUCTION,
    )


class TestTemporalityOfResolvedField:
    """The pipeline is told what the field a view resolved to means.

    ``PlottingController`` refuses to aggregate a window over a cumulative
    field; without this wiring the guard would never see one.
    """

    @pytest.fixture
    def workflow_spec(self, mixed_temporality_spec):
        # Overrides the conftest fixture, which feeds the registry backing
        # job_orchestrator.
        return mixed_temporality_spec

    @pytest.mark.parametrize(
        ('view_name', 'expected'),
        [('histogram', 'window'), ('total', 'cumulative')],
        ids=['per_update_field', 'cumulative_only_view_falls_back'],
    )
    def test_temporality_follows_the_resolved_field(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        view_name,
        expected,
    ):
        from ess.livedata.config.workflow_spec import Temporality

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)
        config = make_plot_config(
            workflow_id, source_names=['source1'], output_name=view_name
        )
        add_cell_with_layer(plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config)

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert set(setup['temporality'].values()) == {Temporality(expected)}


class TestWindowingSelectedByParams:
    """Which backing field a view resolves to follows the params' window mode.

    The general plots spell the choice as a mode selector, the timeseries
    plotter as a cumulative checkbox; both must reach the same resolution.
    """

    @pytest.fixture
    def workflow_spec(self, mixed_temporality_spec):
        # Overrides the conftest fixture, which feeds the registry backing
        # job_orchestrator.
        return mixed_temporality_spec

    @pytest.mark.parametrize(
        ('params', 'expected_field'),
        [
            (PlotParamsTimeseries(), 'current'),
            (
                PlotParamsTimeseries.model_validate(
                    {'accumulation': {'cumulative': True}}
                ),
                'cumulative',
            ),
            (PlotParams1d(), 'current'),
            (
                PlotParams1d.model_validate({'time_window': {'mode': 'since_start'}}),
                'cumulative',
            ),
        ],
        ids=[
            'timeseries_per_update',
            'timeseries_cumulative',
            'plot_window',
            'plot_since_start',
        ],
    )
    def test_primary_subscribes_to_the_field_the_mode_selects(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        params,
        expected_field,
    ):
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)
        config = make_plot_config(
            workflow_id,
            source_names=['source1'],
            output_name='histogram',
            params=params,
        )
        add_cell_with_layer(plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config)

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == expected_field


@pytest.fixture
def spectral_spec(workflow_id):
    """A spec whose ``histogram`` and ``total`` views back both spectral axes."""
    from typing import Annotated

    import scipp as sc

    from ess.livedata.config.spectral_coords import SpectralAxis
    from ess.livedata.config.workflow_spec import (
        REDUCTION,
        OutputView,
        Temporality,
        WorkflowOutputsBase,
        WorkflowSpec,
    )

    def field() -> pydantic.fields.FieldInfo:
        return pydantic.Field(default_factory=lambda: sc.DataArray(sc.scalar(0.0)))

    toa_window = Annotated[sc.DataArray, Temporality.window, SpectralAxis.toa]
    toa_cumulative = Annotated[sc.DataArray, Temporality.cumulative, SpectralAxis.toa]
    wavelength_window = Annotated[
        sc.DataArray, Temporality.window, SpectralAxis.wavelength
    ]
    wavelength_cumulative = Annotated[
        sc.DataArray, Temporality.cumulative, SpectralAxis.wavelength
    ]

    from ess.livedata.workflows.detector_view_specs import CoordinateModeSettings

    class Params(pydantic.BaseModel):
        coordinate_mode: CoordinateModeSettings = pydantic.Field(
            default_factory=CoordinateModeSettings
        )

    class SpectralOutputs(WorkflowOutputsBase):
        output_views = (
            OutputView(
                name='histogram',
                title='Histogram',
                fields=(
                    'cumulative',
                    'current',
                    'cumulative_wavelength',
                    'current_wavelength',
                ),
            ),
            OutputView(
                name='total', title='Total', fields=('total', 'total_wavelength')
            ),
        )

        cumulative: toa_cumulative = field()
        current: toa_window = field()
        cumulative_wavelength: wavelength_cumulative = field()
        current_wavelength: wavelength_window = field()
        total: toa_window = field()
        total_wavelength: wavelength_window = field()

    return WorkflowSpec(
        instrument=workflow_id.instrument,
        name=workflow_id.name,
        version=workflow_id.version,
        title='Test Workflow',
        description='A test workflow',
        source_names=['source1', 'source2'],
        params=Params,
        outputs=SpectralOutputs,
        group=REDUCTION,
    )


def _plot_params_1d(*, axis: str = 'toa', mode: str = 'window') -> PlotParams1d:
    return PlotParams1d.model_validate(
        {'spectral_axis': {'axis': axis}, 'time_window': {'mode': mode}}
    )


class TestSpectralAxisSelectedByParams:
    """Which backing field a view resolves to follows the params' spectral axis."""

    @pytest.fixture
    def workflow_spec(self, spectral_spec):
        # Overrides the conftest fixture, which feeds the registry backing
        # job_orchestrator.
        return spectral_spec

    @pytest.fixture
    def grid_id(self, plot_orchestrator, job_orchestrator, workflow_id, workflow_spec):
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        return plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)

    @pytest.mark.parametrize(
        ('params', 'expected_field'),
        [
            (PlotParams1d(), 'current'),
            (_plot_params_1d(axis='wavelength'), 'current_wavelength'),
            (
                _plot_params_1d(axis='wavelength', mode='since_start'),
                'cumulative_wavelength',
            ),
        ],
        ids=['default', 'wavelength', 'wavelength_since_start'],
    )
    def test_primary_subscribes_to_the_field_of_the_selected_axis(
        self,
        plot_orchestrator,
        grid_id,
        workflow_id,
        fake_plotting_controller,
        params,
        expected_field,
    ):
        config = make_plot_config(
            workflow_id,
            source_names=['source1'],
            output_name='histogram',
            params=params,
        )
        add_cell_with_layer(plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config)

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == expected_field

    def test_switching_the_axis_resubscribes(
        self, plot_orchestrator, grid_id, workflow_id, fake_plotting_controller
    ):
        config = make_plot_config(
            workflow_id, source_names=['source1'], output_name='histogram'
        )
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
        )
        (layer,) = plot_orchestrator.get_grid(grid_id).cells[cell_id].layers

        plot_orchestrator.update_layer_config(
            layer.layer_id,
            make_plot_config(
                workflow_id,
                source_names=['source1'],
                output_name='histogram',
                params=_plot_params_1d(axis='wavelength'),
            ),
        )

        setups = fake_plotting_controller.get_pipeline_setups()
        assert setups[-1]['output_name'] == 'current_wavelength'

    def test_correlation_axis_follows_the_selected_axis(
        self, plot_orchestrator, grid_id, workflow_id, fake_plotting_controller
    ):
        from ess.livedata.dashboard.data_roles import PRIMARY, X_AXIS

        def source(view_name: str) -> DataSourceConfig:
            return DataSourceConfig(
                workflow_id=workflow_id, source_names=['source1'], view_name=view_name
            )

        config = PlotConfig(
            data_sources={PRIMARY: source('histogram'), X_AXIS: source('total')},
            plot_name='test_plot',
            params=_plot_params_1d(axis='wavelength', mode='since_start'),
        )
        add_cell_with_layer(plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config)

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert {key.output_name for key in setup['temporality']} == {
            'cumulative_wavelength',
            'total_wavelength',
        }


def _run_in_modes(job_orchestrator, workflow_id, **modes: str) -> None:
    """Start the workflow with the given coordinate mode per source name."""
    _stage_modes(job_orchestrator, workflow_id, **modes)
    job_orchestrator.commit_workflow(workflow_id)


def _stage_modes(job_orchestrator, workflow_id, **modes: str) -> None:
    for source_name, mode in modes.items():
        job_orchestrator.stage_config(
            workflow_id,
            source_name=source_name,
            params={'coordinate_mode': {'mode': mode}},
            aux_source_names={},
        )


class TestAutoSpectralAxis:
    """An ``'auto'`` spectral axis follows the coordinate mode of the jobs."""

    @pytest.fixture
    def workflow_spec(self, spectral_spec):
        # Overrides the conftest fixture, which feeds the registry backing
        # job_orchestrator.
        return spectral_spec

    @pytest.fixture
    def add_layer(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='Test Grid', nrows=1, ncols=1)

        def add(
            params: PlotParams1d | None = None,
            source_names: tuple[str, ...] = ('source1',),
        ) -> LayerId:
            config = make_plot_config(
                workflow_id,
                source_names=list(source_names),
                output_name='histogram',
                params=params or PlotParams1d(),
            )
            cell_id = add_cell_with_layer(
                plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
            )
            (layer,) = plot_orchestrator.get_cell(cell_id).layers
            return layer.layer_id

        return add

    @pytest.mark.parametrize(
        ('mode', 'expected_field'),
        [
            ('toa', 'current'),
            ('wavelength', 'current_wavelength'),
            ('both', 'current'),
        ],
    )
    def test_resolves_to_the_first_axis_the_job_publishes(
        self,
        job_orchestrator,
        workflow_id,
        add_layer,
        fake_plotting_controller,
        mode,
        expected_field,
    ):
        _run_in_modes(job_orchestrator, workflow_id, source1=mode, source2=mode)
        add_layer()

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == expected_field

    @pytest.mark.parametrize(
        ('modes', 'expected_field'),
        [
            ({'source1': 'both', 'source2': 'wavelength'}, 'current_wavelength'),
            ({'source1': 'toa', 'source2': 'wavelength'}, 'current'),
        ],
        ids=['shared_wavelength', 'no_shared_axis'],
    )
    def test_resolves_to_an_axis_the_jobs_of_all_sources_publish(
        self,
        job_orchestrator,
        workflow_id,
        add_layer,
        fake_plotting_controller,
        modes,
        expected_field,
    ):
        _run_in_modes(job_orchestrator, workflow_id, **modes)
        add_layer(source_names=('source1', 'source2'))

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == expected_field

    def test_without_a_job_resolves_against_the_staged_config(
        self, job_orchestrator, workflow_id, add_layer, fake_plotting_controller
    ):
        _stage_modes(job_orchestrator, workflow_id, source1='wavelength')
        add_layer()

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == 'current_wavelength'

    def test_restart_in_another_mode_switches_the_axis(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        add_layer,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        def publish(output_name: str, value: float) -> None:
            key = DataKey(
                workflow_id=workflow_id, source_name='source1', output_name=output_name
            )
            fake_data_service[key] = sc.DataArray(sc.scalar(value))
            plot_orchestrator.flush_frames()

        def plotted() -> list[dict[str, float]]:
            plotter = plot_data_service.get(layer_id).plotter
            return [
                {key.output_name: da.value for key, da in call['data'][PRIMARY].items()}
                for call in plotter.compute_calls
            ]

        _run_in_modes(job_orchestrator, workflow_id, source1='toa')
        layer_id = add_layer()
        publish('current', 1.0)
        assert plotted()[-1] == {'current': 1.0}
        subscribers = len(fake_data_service._subscribers)

        _run_in_modes(job_orchestrator, workflow_id, source1='wavelength')
        plot_orchestrator.sync_job_states()
        plot_orchestrator.flush_frames()

        assert plotted() == []  # The TOA frame of the previous job is gone.
        publish('current_wavelength', 2.0)
        assert plotted() == [{'current_wavelength': 2.0}]
        assert len(fake_data_service._subscribers) == subscribers

    def test_pinned_axis_stays_pinned_across_a_restart(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        add_layer,
        fake_plotting_controller,
    ):
        _run_in_modes(job_orchestrator, workflow_id, source1='toa')
        add_layer(_plot_params_1d(axis='toa'))

        _run_in_modes(job_orchestrator, workflow_id, source1='wavelength')
        plot_orchestrator.sync_job_states()

        (setup,) = fake_plotting_controller.get_pipeline_setups()
        assert setup['output_name'] == 'current'


class TestMoveGrid:
    """Tests for grid reorder functionality."""

    def test_move_grid_down(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)

        plot_orchestrator.move_grid(id_a, 1)

        keys = list(plot_orchestrator.get_all_grids().keys())
        assert keys == [id_b, id_a]

    def test_move_grid_up(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)

        plot_orchestrator.move_grid(id_b, -1)

        keys = list(plot_orchestrator.get_all_grids().keys())
        assert keys == [id_b, id_a]

    def test_move_grid_at_top_boundary_is_noop(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)

        plot_orchestrator.move_grid(id_a, -1)

        keys = list(plot_orchestrator.get_all_grids().keys())
        assert keys == [id_a, id_b]

    def test_move_grid_at_bottom_boundary_is_noop(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)

        plot_orchestrator.move_grid(id_b, 1)

        keys = list(plot_orchestrator.get_all_grids().keys())
        assert keys == [id_a, id_b]

    def test_move_grid_missing_id_is_noop(self, plot_orchestrator):
        """A move for a grid another session removed is a silent no-op."""
        plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        before = plot_orchestrator.topology_version()
        plot_orchestrator.move_grid(GridId(uuid.uuid4()), 1)
        assert plot_orchestrator.topology_version() == before


class TestSetGridEnabled:
    """Tests for grid enable/disable functionality."""

    def test_set_grid_disabled(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)

        grids = plot_orchestrator.get_all_grids()
        assert grids[grid_id].enabled is False

    def test_set_grid_re_enabled(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=True)

        grids = plot_orchestrator.get_all_grids()
        assert grids[grid_id].enabled is True

    def test_disabled_grid_serialized(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)

        data = plot_orchestrator.serialize_grid(grid_id)
        assert data['enabled'] is False

    def test_enabled_grid_omits_enabled_from_serialization(self, plot_orchestrator):
        """Enabled grids omit the 'enabled' key for clean YAML output."""
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)

        data = plot_orchestrator.serialize_grid(grid_id)
        assert 'enabled' not in data


class TestCellTitle:
    """Tests for user-defined cell titles."""

    def test_add_cell_defaults_to_no_user_title(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)
        assert plot_orchestrator.get_cell(cell_id).user_title is None

    def test_add_cell_with_user_title(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = plot_orchestrator.add_cell(
            grid_id, DEFAULT_GEOMETRY, user_title='My cell'
        )
        assert plot_orchestrator.get_cell(cell_id).user_title == 'My cell'

    def test_set_cell_title_updates(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = add_cell_with_layer(
            plot_orchestrator,
            grid_id,
            DEFAULT_GEOMETRY,
            make_plot_config(workflow_id),
        )
        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        assert plot_orchestrator.get_cell(cell_id).user_title == 'Renamed'

    def test_set_cell_title_empty_clears(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY, user_title='X')
        plot_orchestrator.set_cell_title(cell_id, '')
        assert plot_orchestrator.get_cell(cell_id).user_title is None

    def test_user_title_serialized_when_set(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = add_cell_with_layer(
            plot_orchestrator,
            grid_id,
            DEFAULT_GEOMETRY,
            make_plot_config(workflow_id),
        )
        plot_orchestrator.set_cell_title(cell_id, 'Saved title')
        data = plot_orchestrator.serialize_grid(grid_id)
        assert data['cells'][0]['user_title'] == 'Saved title'

    def test_user_title_omitted_when_none(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        add_cell_with_layer(
            plot_orchestrator,
            grid_id,
            DEFAULT_GEOMETRY,
            make_plot_config(workflow_id),
        )
        data = plot_orchestrator.serialize_grid(grid_id)
        assert 'user_title' not in data['cells'][0]

    def test_user_title_round_trips_through_parse(self, plot_orchestrator, workflow_id):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = add_cell_with_layer(
            plot_orchestrator,
            grid_id,
            DEFAULT_GEOMETRY,
            make_plot_config(workflow_id),
        )
        plot_orchestrator.set_cell_title(cell_id, 'Round trip')
        data = plot_orchestrator.serialize_grid(grid_id)
        parsed = plot_orchestrator.parse_raw_cell(data['cells'][0])
        assert parsed.user_title == 'Round trip'


class TestForbidNonOverlayableComposition:
    """A non-overlayable layer (table/layout-mode) may not share a cell.

    ``FakePlottingController`` reports ``plot_name == 'table'`` as
    non-overlayable, standing in for real tables and layout-mode plotters.
    """

    def _add_cell(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        return plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)

    def test_single_table_layer_is_allowed(self, plot_orchestrator, workflow_id):
        cell_id = self._add_cell(plot_orchestrator)
        plot_orchestrator.add_layer(
            cell_id, make_plot_config(workflow_id, plot_name='table')
        )
        assert len(plot_orchestrator.get_cell(cell_id).layers) == 1

    def test_two_overlayable_layers_are_allowed(self, plot_orchestrator, workflow_id):
        cell_id = self._add_cell(plot_orchestrator)
        plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        assert len(plot_orchestrator.get_cell(cell_id).layers) == 2

    def test_table_onto_populated_cell_is_rejected(
        self, plot_orchestrator, workflow_id
    ):
        cell_id = self._add_cell(plot_orchestrator)
        plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        with pytest.raises(ValueError, match='cannot share a cell'):
            plot_orchestrator.add_layer(
                cell_id, make_plot_config(workflow_id, plot_name='table')
            )
        assert len(plot_orchestrator.get_cell(cell_id).layers) == 1

    def test_layer_onto_table_cell_is_rejected(self, plot_orchestrator, workflow_id):
        cell_id = self._add_cell(plot_orchestrator)
        plot_orchestrator.add_layer(
            cell_id, make_plot_config(workflow_id, plot_name='table')
        )
        with pytest.raises(ValueError, match='cannot share a cell'):
            plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        assert len(plot_orchestrator.get_cell(cell_id).layers) == 1

    def test_update_to_table_in_multi_layer_cell_is_rejected(
        self, plot_orchestrator, workflow_id
    ):
        cell_id = self._add_cell(plot_orchestrator)
        plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        layer_id = plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        with pytest.raises(ValueError, match='cannot share a cell'):
            plot_orchestrator.update_layer_config(
                layer_id, make_plot_config(workflow_id, plot_name='table')
            )

    def test_update_to_table_in_single_layer_cell_is_allowed(
        self, plot_orchestrator, workflow_id
    ):
        cell_id = self._add_cell(plot_orchestrator)
        layer_id = plot_orchestrator.add_layer(cell_id, make_plot_config(workflow_id))
        plot_orchestrator.update_layer_config(
            layer_id, make_plot_config(workflow_id, plot_name='table')
        )
        assert plot_orchestrator.get_cell(cell_id).layers[0].config.plot_name == 'table'


class TestReplaceGrid:
    """Tests for grid replacement functionality."""

    def test_replace_preserves_position(self, plot_orchestrator):
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=3, ncols=3)
        id_c = plot_orchestrator.add_grid(title='C', nrows=2, ncols=2)

        new_id = plot_orchestrator.replace_grid(id_b, 'B2', nrows=4, ncols=4)

        keys = list(plot_orchestrator.get_all_grids().keys())
        assert keys == [id_a, new_id, id_c]
        assert plot_orchestrator.get_grid(new_id).title == 'B2'
        assert plot_orchestrator.get_grid(new_id).nrows == 4

    def test_replace_returns_new_grid_id(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='X', nrows=2, ncols=2)
        new_id = plot_orchestrator.replace_grid(grid_id, 'Y', nrows=3, ncols=3)
        assert new_id != grid_id
        assert plot_orchestrator.get_grid(grid_id) is None
        assert plot_orchestrator.get_grid(new_id).title == 'Y'

    def test_replace_cleans_up_old_cells(self, plot_orchestrator, plot_cell):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=3, ncols=3)
        add_cell_with_layer(plot_orchestrator, grid_id, plot_cell[0], plot_cell[1])

        new_id = plot_orchestrator.replace_grid(grid_id, 'Test2', nrows=2, ncols=2)

        new_grid = plot_orchestrator.get_grid(new_id)
        assert len(new_grid.cells) == 0

    def test_replace_preserves_enabled_state(self, plot_orchestrator):
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)

        new_id = plot_orchestrator.replace_grid(grid_id, 'Test2', nrows=2, ncols=2)

        assert plot_orchestrator.get_grid(new_id).enabled is False

    def test_replace_unknown_grid_raises_key_error(self, plot_orchestrator):
        fake_id = GridId(uuid.uuid4())

        with pytest.raises(KeyError):
            plot_orchestrator.replace_grid(fake_id, 'X', nrows=2, ncols=2)


class TestPersistenceRoundTrip:
    """Tests that grid state survives persist-then-load cycles via ConfigStore."""

    @pytest.fixture
    def config_store(self):
        from ess.livedata.dashboard.config_store import InMemoryConfigStore

        return InMemoryConfigStore()

    def _make_orchestrator(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        return PlotOrchestrator(
            plotting_controller=fake_plotting_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
            config_store=config_store,
        )

    def test_params_rewritten_by_plotter_survive_a_reload(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
        workflow_id,
        workflow_spec,
    ):
        """ROI edits reach the store, so a restart does not clobber them.

        The plotter stands in for an ROI request plotter, which rewrites its
        geometry as the user draws.
        """
        orch1 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        grid_id = orch1.add_grid(title='Test Grid', nrows=1, ncols=1)
        add_cell_with_layer(
            orch1, grid_id, DEFAULT_GEOMETRY, make_plot_config(workflow_id)
        )
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        orch1.sync_job_states()

        # The generation change replaced the plotter; the live one holds the
        # persister, and its edits must outlive the next replacement.
        fake_plotting_controller.created_plotters[-1].persist_params(
            FakePlotParams(param1='drawn')
        )

        orch2 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        (grid,) = orch2.get_all_grids().values()
        (cell,) = grid.cells.values()
        (layer,) = cell.layers
        assert layer.config.params.param1 == 'drawn'

    def test_disabled_grid_restored_on_load(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        """A disabled grid is still disabled after a store round-trip."""
        orch1 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        grid_id = orch1.add_grid(title='Hidden', nrows=2, ncols=2)
        orch1.set_grid_enabled(grid_id, enabled=False)

        # Create a second orchestrator that loads from the same store
        orch2 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        grids = orch2.get_all_grids()
        assert len(grids) == 1
        loaded_grid = next(iter(grids.values()))
        assert loaded_grid.title == 'Hidden'
        assert loaded_grid.enabled is False

    def test_reordered_grids_restored_on_load(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        """Grid order is preserved after a store round-trip."""
        orch1 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        orch1.add_grid(title='First', nrows=2, ncols=2)
        id_b = orch1.add_grid(title='Second', nrows=2, ncols=2)
        orch1.add_grid(title='Third', nrows=2, ncols=2)
        # Move 'Second' to front
        orch1.move_grid(id_b, -1)

        orch2 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        titles = [g.title for g in orch2.get_all_grids().values()]
        assert titles == ['Second', 'First', 'Third']

    def test_enabled_grid_has_no_enabled_key_in_store(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        """Enabled grids don't pollute the store with an explicit enabled key."""
        orch = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        orch.add_grid(title='Visible', nrows=2, ncols=2)

        raw = config_store.get('plot_grids')
        assert 'enabled' not in raw['grids'][0]


class TestPersistenceResilience:
    """A failing startup replay or a shutdown must never truncate the saved layout.

    Regression tests for #1073: every mutator persists the whole in-memory model
    on each step, so composite lifecycle operations that drive those mutators
    (startup replay, shutdown) could otherwise leak partial or empty state to the
    store and permanently lose the user's tabs.
    """

    @pytest.fixture
    def config_store(self):
        from ess.livedata.dashboard.config_store import InMemoryConfigStore

        return InMemoryConfigStore()

    def _make_orchestrator(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        return PlotOrchestrator(
            plotting_controller=fake_plotting_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
            config_store=config_store,
        )

    def test_replay_failure_preserves_full_saved_layout(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
        workflow_id,
    ):
        """A mid-replay exception leaves the entire saved layout intact."""
        # Two valid grids straddling a broken one in the store.
        orch1 = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        for title in ('First', 'Third'):
            grid_id = orch1.add_grid(title=title, nrows=1, ncols=1)
            add_cell_with_layer(
                orch1, grid_id, DEFAULT_GEOMETRY, make_plot_config(workflow_id)
            )

        # Insert a grid whose cell stacks two non-overlayable ('table') layers
        # between the good ones. It parses fine but add_layer rejects the second
        # layer during replay, aborting the loop before 'Third' is reached.
        grids = config_store['plot_grids']['grids']
        assert [g['title'] for g in grids] == ['First', 'Third']
        table_layer = copy.deepcopy(grids[0]['cells'][0]['layers'][0])
        table_layer['plot_name'] = 'table'
        broken_grid = {
            'title': 'Broken',
            'nrows': 1,
            'ncols': 1,
            'cells': [
                {
                    'geometry': {'row': 0, 'col': 0, 'row_span': 1, 'col_span': 1},
                    'layers': [copy.deepcopy(table_layer), copy.deepcopy(table_layer)],
                }
            ],
        }
        grids.insert(1, broken_grid)
        config_store['plot_grids'] = {'grids': grids}
        saved_before = copy.deepcopy(config_store['plot_grids'])

        # A fresh session replays the store; 'Broken' raises mid-replay.
        self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )

        # All three grid definitions survive, including 'Third' which was never
        # reached: nothing was overwritten, so a later fix/restart recovers them.
        assert config_store['plot_grids'] == saved_before
        assert [g['title'] for g in config_store['plot_grids']['grids']] == [
            'First',
            'Broken',
            'Third',
        ]

    def test_shutdown_preserves_saved_layout(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
        workflow_id,
    ):
        """Tearing down the in-memory model does not wipe the saved layout."""
        orch = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            config_store,
        )
        grid_id = orch.add_grid(title='Keep', nrows=1, ncols=1)
        add_cell_with_layer(
            orch, grid_id, DEFAULT_GEOMETRY, make_plot_config(workflow_id)
        )
        saved_before = copy.deepcopy(config_store['plot_grids'])
        assert saved_before['grids']

        orch.shutdown()

        assert orch.get_all_grids() == {}
        assert config_store['plot_grids'] == saved_before


class TestDeliveryPausedForHiddenLayers:
    """Layers without a viewer token receive no deliveries or computes;
    activation refreshes them from current DataService content."""

    def test_hidden_layer_skips_compute_and_refreshes_on_activation(
        self,
        plot_orchestrator,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
    ):
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)

        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        config = make_plot_config(
            workflow_id, source_names=['monitor_0'], output_name='output_a'
        )
        cell_id = plot_orchestrator.add_cell(grid_id, DEFAULT_GEOMETRY)
        layer_id = plot_orchestrator.add_layer(cell_id, config)
        # No viewer token acquired: the layer sits on a hidden tab.

        key = DataKey(
            workflow_id=workflow_id,
            source_name='monitor_0',
            output_name='output_a',
        )
        fake_data_service[key] = sc.DataArray(sc.scalar(1.0))
        fake_data_service[key] = sc.DataArray(sc.scalar(2.0))
        plot_orchestrator.flush_frames()

        (plotter,) = fake_plotting_controller.created_plotters
        assert plotter.compute_calls == []

        # Activation refreshes from DataService: one compute, latest value.
        viewer = _Viewer()
        plot_orchestrator.activate_layer(layer_id, viewer, True)
        assert len(plotter.compute_calls) == 1
        ((role_data,),) = [plotter.compute_calls[0]['data'].values()]
        (value,) = role_data.values()
        assert value.value == 2.0

        # Releasing the last token pauses delivery again.
        plot_orchestrator.activate_layer(layer_id, viewer, False)
        fake_data_service[key] = sc.DataArray(sc.scalar(3.0))
        plot_orchestrator.flush_frames()
        assert len(plotter.compute_calls) == 1


class TestFrameGeneration:
    """frame_generation reflects visible recomputes via the FrameClock."""

    def _make_orchestrator(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        frame_clock,
    ):
        return PlotOrchestrator(
            plotting_controller=fake_plotting_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
            frame_clock=frame_clock,
        )

    def _feed_data(self, fake_data_service, plot_cell, workflow_id):
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        for source_name in plot_cell[1].source_names:
            result_key = DataKey(
                workflow_id=workflow_id,
                source_name=source_name,
                output_name=plot_cell[1].view_name,
            )
            fake_data_service[result_key] = sc.DataArray(sc.scalar(1.0))

    def test_visible_data_arrival_advances_generation_on_flush(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        plot_cell,
    ):
        from ess.livedata.dashboard.frame_clock import FrameClock

        clock = FrameClock()
        orchestrator = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            clock,
        )
        grid_id = orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        add_cell_with_layer(orchestrator, grid_id, plot_cell[0], plot_cell[1])

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._feed_data(fake_data_service, plot_cell, workflow_id)

        # Data arrival buckets the build; the generation only advances when the
        # ingestion loop flushes the drained burst.
        assert orchestrator.frame_generation(grid_id) == 0
        orchestrator.flush_frames()
        assert orchestrator.frame_generation(grid_id) == 1

    def test_visible_grids_commit_independently_on_flush(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        plot_cell,
    ):
        """Each visible grid's generation advances from one flush of a burst."""
        from ess.livedata.dashboard.frame_clock import FrameClock

        clock = FrameClock()
        orchestrator = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            clock,
        )
        grid_a = orchestrator.add_grid(title='Grid A', nrows=3, ncols=3)
        grid_b = orchestrator.add_grid(title='Grid B', nrows=3, ncols=3)
        # Both grids visible (token acquired) and subscribed to the same data.
        add_cell_with_layer(orchestrator, grid_a, plot_cell[0], plot_cell[1])
        add_cell_with_layer(orchestrator, grid_b, plot_cell[0], plot_cell[1])

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._feed_data(fake_data_service, plot_cell, workflow_id)

        assert orchestrator.frame_generation(grid_a) == 0
        assert orchestrator.frame_generation(grid_b) == 0
        orchestrator.flush_frames()
        assert orchestrator.frame_generation(grid_a) == 1
        assert orchestrator.frame_generation(grid_b) == 1

    def test_hidden_layer_data_arrival_does_not_advance_generation(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        plot_cell,
    ):
        from ess.livedata.dashboard.frame_clock import FrameClock

        clock = FrameClock()
        orchestrator = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            clock,
        )
        grid_id = orchestrator.add_grid(title='Test Grid', nrows=3, ncols=3)
        # Add a cell + layer without acquiring a viewer token (hidden tab): no
        # compute runs on data arrival, so no frame is marked.
        cell_id = orchestrator.add_cell(grid_id, plot_cell[0])
        orchestrator.add_layer(cell_id, plot_cell[1])

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._feed_data(fake_data_service, plot_cell, workflow_id)

        orchestrator.flush_frames()
        assert orchestrator.frame_generation(grid_id) == 0

    def test_generation_is_scoped_per_grid(
        self,
        workflow_id,
        workflow_spec,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        plot_cell,
    ):
        """A recompute only advances the generation of its own grid.

        This is the multi-session case: a session showing grid B must not be
        woken by a burst that recomputes a layer in grid A. Grid B's layer is
        left without a viewer token (hidden tab), so it never computes and never
        marks its grid even though it subscribes to the same data.
        """
        from ess.livedata.dashboard.frame_clock import FrameClock

        clock = FrameClock()
        orchestrator = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            clock,
        )
        grid_a = orchestrator.add_grid(title='Grid A', nrows=3, ncols=3)
        grid_b = orchestrator.add_grid(title='Grid B', nrows=3, ncols=3)
        # Grid A is visible (token acquired); grid B is hidden (no token).
        add_cell_with_layer(orchestrator, grid_a, plot_cell[0], plot_cell[1])
        cell_b = orchestrator.add_cell(grid_b, plot_cell[0])
        orchestrator.add_layer(cell_b, plot_cell[1])

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        self._feed_data(fake_data_service, plot_cell, workflow_id)
        orchestrator.flush_frames()

        assert orchestrator.frame_generation(grid_a) == 1
        assert orchestrator.frame_generation(grid_b) == 0


class TestSyncJobStates:
    """sync_job_states drives layer lifecycle from polled workflow run-state.

    A commit observed by the poll resets the layer presentation (the commit
    cleared the workflow's buffers, so the old frame must not linger); a stop
    freezes the layer with the last frame retained.
    """

    def _ready_layer(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
    ):
        """Commit, add a viewed layer, deliver data: layer ends up READY."""
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        config = make_plot_config(workflow_id, source_names=['source1'])
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        key = DataKey(
            workflow_id=workflow_id,
            source_name='source1',
            output_name=config.view_name,
        )
        fake_data_service[key] = sc.DataArray(sc.scalar(1.0))
        plot_orchestrator.flush_frames()
        return layer_id, key

    def test_recommit_resets_presentation_to_blank(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
        plot_data_service,
    ):
        layer_id, _ = self._ready_layer(
            plot_orchestrator,
            job_orchestrator,
            workflow_id,
            workflow_spec,
            fake_data_service,
        )
        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.READY
        old_plotter = state.plotter

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()
        # The commit cleared the buffers; the flush must not resurrect the
        # previous generation's frame on the fresh plotter.
        plot_orchestrator.flush_frames()

        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.WAITING_FOR_DATA
        assert state.plotter is not old_plotter
        assert not state.plotter.has_cached_state()

    def test_reset_preserves_data_pipeline(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
        plot_data_service,
    ):
        import scipp as sc

        layer_id, key = self._ready_layer(
            plot_orchestrator,
            job_orchestrator,
            workflow_id,
            workflow_spec,
            fake_data_service,
        )
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        fake_data_service[key] = sc.DataArray(sc.scalar(2.0))
        plot_orchestrator.flush_frames()

        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.READY
        assert state.plotter.compute_calls

    def test_stop_freezes_layer_with_retained_frame(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
        plot_data_service,
    ):
        layer_id, _ = self._ready_layer(
            plot_orchestrator,
            job_orchestrator,
            workflow_id,
            workflow_spec,
            fake_data_service,
        )
        old_plotter = plot_data_service.get(layer_id).plotter

        job_orchestrator.stop_workflow(workflow_id)
        plot_orchestrator.sync_job_states()

        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.STOPPED
        assert state.plotter is old_plotter
        assert state.has_displayable_plot()

    def test_sync_without_run_state_change_is_noop(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
        plot_data_service,
        fake_plotting_controller,
    ):
        layer_id, _ = self._ready_layer(
            plot_orchestrator,
            job_orchestrator,
            workflow_id,
            workflow_spec,
            fake_data_service,
        )
        version = plot_data_service.get(layer_id).version
        plotter_count = len(fake_plotting_controller.created_plotters)

        plot_orchestrator.sync_job_states()
        plot_orchestrator.sync_job_states()

        assert plot_data_service.get(layer_id).version == version
        assert len(fake_plotting_controller.created_plotters) == plotter_count

    def test_restart_after_stop_resets_presentation(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        fake_data_service,
        plot_data_service,
    ):
        layer_id, _ = self._ready_layer(
            plot_orchestrator,
            job_orchestrator,
            workflow_id,
            workflow_spec,
            fake_data_service,
        )
        job_orchestrator.stop_workflow(workflow_id)
        plot_orchestrator.sync_job_states()
        stopped_plotter = plot_data_service.get(layer_id).plotter

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()
        plot_orchestrator.flush_frames()

        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.WAITING_FOR_DATA
        assert state.plotter is not stopped_plotter
        assert not state.plotter.has_cached_state()

    def test_failed_setup_layer_keeps_error_state_on_commit(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        plot_data_service,
        fake_plotting_controller,
    ):
        """A layer whose setup failed has no data subscription: a commit must
        not reset its presentation, which would hide the ERROR behind a
        permanently blank WAITING_FOR_DATA."""
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        config = make_plot_config(workflow_id, source_names=['source1'])
        fake_plotting_controller.configure_to_raise(ValueError('boom'))
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
        )
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        assert plot_data_service.get(layer_id).state == LayerState.ERROR
        fake_plotting_controller.reset()

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()

        assert plot_data_service.get(layer_id).state == LayerState.ERROR
        assert not fake_plotting_controller.created_plotters


class TestSyncJobStatesMultiWorkflow:
    """Run-state gating for layers fed by several workflows (correlations)."""

    @pytest.fixture
    def two_workflow_layer(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        workflow_id_2,
        workflow_spec_2,
    ):
        from ess.livedata.dashboard.data_roles import PRIMARY

        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        commit_workflow_for_test(job_orchestrator, workflow_id_2, workflow_spec_2)
        config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=workflow_id,
                    source_names=['source1'],
                    view_name='out_primary',
                ),
                'x_axis': DataSourceConfig(
                    workflow_id=workflow_id_2,
                    source_names=['source_a'],
                    view_name='out_x',
                ),
            },
            plot_name='test_plot',
            params=FakePlotParams(param1='value1'),
        )
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_id = add_cell_with_layer(
            plot_orchestrator, grid_id, DEFAULT_GEOMETRY, config
        )
        return plot_orchestrator.get_cell(cell_id).layers[0].layer_id

    def test_any_workflow_stop_freezes_layer_once(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_id_2,
        plot_data_service,
        two_workflow_layer,
    ):
        layer_id = two_workflow_layer

        job_orchestrator.stop_workflow(workflow_id_2)
        plot_orchestrator.sync_job_states()
        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.STOPPED
        version = state.version

        # Second stop must not produce another transition
        job_orchestrator.stop_workflow(workflow_id)
        plot_orchestrator.sync_job_states()
        assert plot_data_service.get(layer_id).version == version

    def test_reset_only_when_all_workflows_running(
        self,
        plot_orchestrator,
        job_orchestrator,
        workflow_id,
        workflow_spec,
        workflow_id_2,
        workflow_spec_2,
        plot_data_service,
        fake_plotting_controller,
        two_workflow_layer,
    ):
        layer_id = two_workflow_layer
        job_orchestrator.stop_workflow(workflow_id)
        job_orchestrator.stop_workflow(workflow_id_2)
        plot_orchestrator.sync_job_states()
        assert plot_data_service.get(layer_id).state == LayerState.STOPPED
        plotter_count = len(fake_plotting_controller.created_plotters)

        # One of two workflows restarting is not enough
        commit_workflow_for_test(job_orchestrator, workflow_id, workflow_spec)
        plot_orchestrator.sync_job_states()
        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.STOPPED
        assert len(fake_plotting_controller.created_plotters) == plotter_count

        # Both running: presentation resets
        commit_workflow_for_test(job_orchestrator, workflow_id_2, workflow_spec_2)
        plot_orchestrator.sync_job_states()
        state = plot_data_service.get(layer_id)
        assert state.state == LayerState.WAITING_FOR_DATA
        assert len(fake_plotting_controller.created_plotters) == plotter_count + 1


class TestOverlapValidation:
    """Tests for the no-overlap invariant on grid cells."""

    def test_reject_overlapping_cells_raises_on_overlap(self):
        with pytest.raises(ValueError, match='overlaps'):
            reject_overlapping_cells(
                [
                    CellGeometry(row=0, col=0, row_span=1, col_span=1),
                    CellGeometry(row=0, col=0, row_span=1, col_span=2),
                ]
            )

    def test_reject_overlapping_cells_accepts_disjoint(self):
        # Must not raise.
        reject_overlapping_cells(
            [
                CellGeometry(row=0, col=0, row_span=1, col_span=1),
                CellGeometry(row=0, col=1, row_span=2, col_span=1),
                CellGeometry(row=1, col=0, row_span=1, col_span=1),
            ]
        )

    def test_load_skips_grid_with_overlapping_cells(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        workflow_id,
    ):
        """One corrupt persisted grid is dropped; the rest still load.

        Rejecting the whole file would cost the user every other tab over one
        hand-edited grid, so the bad grid alone is skipped.
        """
        from ess.livedata.dashboard.config_store import InMemoryConfigStore

        store = InMemoryConfigStore()

        def make_orchestrator():
            return PlotOrchestrator(
                plotting_controller=fake_plotting_controller,
                job_orchestrator=job_orchestrator,
                data_service=fake_data_service,
                instrument='dummy',
                config_store=store,
                plot_data_service=PlotDataService(),
            )

        # Build and persist two valid single-cell grids.
        orch = make_orchestrator()
        config = make_plot_config(
            workflow_id,
            source_names=['s'],
            output_name='o',
            plot_name='p',
            params=FakePlotParams(),
        )
        for title in ('Corrupted', 'Intact'):
            grid_id = orch.add_grid(title=title, nrows=2, ncols=2)
            add_cell_with_layer(
                orch,
                grid_id,
                CellGeometry(row=0, col=0, row_span=1, col_span=1),
                config,
            )

        # Corrupt the first grid with a duplicate (overlapping) cell.
        data = copy.deepcopy(store['plot_grids'])
        cells = data['grids'][0]['cells']
        cells.append(copy.deepcopy(cells[0]))
        store['plot_grids'] = data

        reloaded = make_orchestrator()
        titles = [reloaded.get_grid(gid).title for gid in reloaded.get_all_grids()]
        assert titles == ['Intact']


class CountingConfigStore(dict):
    """Config store recording how many writes it received."""

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def __setitem__(self, key, value) -> None:
        self.writes += 1
        super().__setitem__(key, value)


class TestPersistenceCoalescing:
    """A write serializes the whole layout, so bursts must collapse into one."""

    DEBOUNCE = 0.02

    def _make_orchestrator(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
        config_store,
    ):
        return PlotOrchestrator(
            plotting_controller=fake_plotting_controller,
            job_orchestrator=job_orchestrator,
            data_service=fake_data_service,
            instrument='dummy',
            plot_data_service=plot_data_service,
            config_store=config_store,
            persist_debounce=self.DEBOUNCE,
        )

    async def _burst(self, orch, store, n: int) -> None:
        before = store.writes
        for i in range(n):
            orch.add_grid(title=f'Grid {i}', nrows=1, ncols=1)
        # Deferred: none of the mutations has reached the store yet.
        assert store.writes == before
        await asyncio.sleep(self.DEBOUNCE * 5)

    def test_a_burst_of_mutations_costs_one_write(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        store = CountingConfigStore()

        async def scenario() -> None:
            orch = self._make_orchestrator(
                job_orchestrator,
                fake_plotting_controller,
                fake_data_service,
                plot_data_service,
                store,
            )
            await self._burst(orch, store, n=5)

        asyncio.run(scenario())

        assert store.writes == 1
        assert len(store['plot_grids']['grids']) == 5

    def test_a_later_burst_gets_its_own_write(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """The window closes; it does not swallow everything that follows."""
        store = CountingConfigStore()

        async def scenario() -> None:
            orch = self._make_orchestrator(
                job_orchestrator,
                fake_plotting_controller,
                fake_data_service,
                plot_data_service,
                store,
            )
            await self._burst(orch, store, n=2)
            await self._burst(orch, store, n=2)

        asyncio.run(scenario())

        assert store.writes == 2
        assert len(store['plot_grids']['grids']) == 4

    def test_shutdown_writes_the_pending_layout(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """Teardown empties the model, so anything pending must land first."""
        store = CountingConfigStore()

        async def scenario() -> None:
            orch = self._make_orchestrator(
                job_orchestrator,
                fake_plotting_controller,
                fake_data_service,
                plot_data_service,
                store,
            )
            orch.add_grid(title='Grid', nrows=1, ncols=1)
            orch.shutdown()

        asyncio.run(scenario())

        assert len(store['plot_grids']['grids']) == 1

    def test_without_a_running_loop_the_write_is_immediate(
        self,
        job_orchestrator,
        fake_plotting_controller,
        fake_data_service,
        plot_data_service,
    ):
        """Screenshot runs and tests build layouts with no loop to defer onto."""
        store = CountingConfigStore()
        orch = self._make_orchestrator(
            job_orchestrator,
            fake_plotting_controller,
            fake_data_service,
            plot_data_service,
            store,
        )

        orch.add_grid(title='Grid', nrows=1, ncols=1)

        assert len(store['plot_grids']['grids']) == 1
