# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Integration tests for the session's plot-grid widgets and reconcile pass.

Everything here needs the real service chain and real Panel widgets: the tab
strip, widget build/dispose mechanism, toolbars, modals, data flush, and the
wake gate. *Policy* — which cells a session should hold a widget for, and what
a widget must be rebuilt from — is not decided here but in
:mod:`ess.livedata.dashboard.cell_plan`, and is tested with plain data in
``tests/dashboard/cell_plan_test.py``. Add materialization or rebuild rules
there; this file only checks that the pass carries them out.
"""

import holoviews as hv
import panel as pn
import pytest
from bokeh.document import Document
from bokeh.models import Spacer

from ess.livedata.config.workflow_spec import WorkflowId
from ess.livedata.dashboard.data_service import DataService
from ess.livedata.dashboard.notification_queue import NotificationQueue
from ess.livedata.dashboard.plot_orchestrator import (
    CellGeometry,
    CellId,
    GridId,
    PlotOrchestrator,
)
from ess.livedata.dashboard.session_registry import SessionId, SessionRegistry
from ess.livedata.dashboard.session_updater import SessionUpdater
from ess.livedata.dashboard.theme import THEMES
from ess.livedata.dashboard.widgets.plot_grid_tabs import PlotGridTabs
from ess.livedata.dashboard.widgets.reload_button import ReloadButton
from ess.livedata.dashboard.widgets.workflow_status_widget import (
    WorkflowStatusListWidget,
)
from tests.helpers.panel_ui import click_tool
from tests.helpers.plot_fakes import CurvePresenter, FakePlotter, ViewerToken

hv.extension('bokeh')


_GEO = CellGeometry(row=0, col=0, row_span=1, col_span=1)


def _tick(*widgets: PlotGridTabs) -> None:
    """Drive one poll pass for each widget, as SessionUpdater's ticks do.

    Unconditional: whether the *gate* would have let the pass run is a
    separate question, asserted where it is the subject (see
    ``TestWakeGateContract``) instead of silently riding on every test.
    """
    for widget in widgets:
        widget._poll_for_plot_updates()


class TestPlotGridTabsInitialization:
    """Tests for PlotGridTabs initialization."""

    def test_creates_panel_tabs_widget(self, plot_grid_tabs):
        """Test that widget creates a Panel Tabs object."""
        assert isinstance(plot_grid_tabs.tabs, pn.Tabs)

    def test_starts_with_two_tabs_when_no_grids(self, plot_grid_tabs):
        """Test that widget starts with two static tabs when no grids exist."""
        # Should have exactly two tabs (Workflows and Manage Plots)
        assert len(plot_grid_tabs.tabs) == 2

    def test_initializes_from_existing_grids(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        session_updater,
    ):
        """Test that widget creates tabs for existing grids."""
        # Add grids before creating widget
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)

        # Create widget
        widget = PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=session_updater,
        )

        # Should have 4 tabs: Workflows + Manage + 2 grids
        assert len(widget.tabs) == 4

    @pytest.mark.parametrize('theme', THEMES.values(), ids=lambda t: t.name)
    def test_theme_places_the_tab_strip(
        self,
        theme,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        session_updater,
    ):
        """The theme, not the widget, decides which edge the tab strip sits on.

        Every theme is checked, including the default one: a widget that ignored
        the argument and hardcoded the default would still satisfy a test that
        only ever passes the default. The strip's CSS is written against one
        edge (Bokeh and Panel both select tabs per side), so a placement that is
        not honored renders unstyled tabs rather than failing.
        """
        widget = PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=session_updater,
            theme=theme,
        )

        assert widget.tabs.tabs_location == theme.tabs_location

    # Tab indices below: Workflows (0) and Manage Plots (1) precede the grids;
    # the fixtures pass no system status widget.
    @pytest.fixture
    def make_tabs(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        session_updater,
    ):
        def make(**kwargs) -> PlotGridTabs:
            return PlotGridTabs(
                plot_orchestrator=plot_orchestrator,
                workflow_registry=workflow_registry,
                plotting_controller=plotting_controller,
                workflow_status_widget=workflow_status_widget,
                plot_data_service=plot_data_service,
                session_updater=session_updater,
                **kwargs,
            )

        return make

    def test_initial_tab_opens_named_grid(self, plot_orchestrator, make_tabs):
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        plot_orchestrator.add_grid(title='Grid 2', nrows=2, ncols=2)

        widget = make_tabs(initial_tab='Grid 2')

        assert widget.active_tab_index == 3

    def test_initial_tab_opens_named_static_tab(self, plot_orchestrator, make_tabs):
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)

        widget = make_tabs(initial_tab='Manage Plots')

        assert widget.active_tab_index == 1

    def test_initial_tab_skips_disabled_grids(self, plot_orchestrator, make_tabs):
        hidden = plot_orchestrator.add_grid(title='Hidden', nrows=2, ncols=2)
        plot_orchestrator.add_grid(title='Shown', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(hidden, enabled=False)

        widget = make_tabs(initial_tab='Shown')

        assert widget.active_tab_index == 2

    def test_unknown_initial_tab_opens_default(self, plot_orchestrator, make_tabs):
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)

        widget = make_tabs(initial_tab='Removed meanwhile')

        assert widget.active_tab_index == 0

    def test_new_grid_appears_on_poll(self, plot_orchestrator, plot_grid_tabs):
        """A grid added after construction appears as a tab on the next poll."""
        plot_orchestrator.add_grid(title='New Grid', nrows=3, ncols=3)
        _tick(plot_grid_tabs)

        # Should now have 3 tabs: Workflows + Manage + New Grid
        assert len(plot_grid_tabs.tabs) == 3


class TestGridTabManagement:
    """Tests for adding and removing grid tabs (driven by polling)."""

    def test_add_grid_adds_tab_on_poll(self, plot_orchestrator, plot_grid_tabs):
        """Test that creating a grid adds a new tab after a poll."""
        initial_count = len(plot_grid_tabs.tabs)

        plot_orchestrator.add_grid(title='Test Grid', nrows=4, ncols=4)
        _tick(plot_grid_tabs)

        # Should have one more tab
        assert len(plot_grid_tabs.tabs) == initial_count + 1

    def test_grid_created_directly_does_not_switch_tab(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A grid created directly on the orchestrator (no local flag) appears
        but does not steal focus -- the "other session" view."""
        plot_orchestrator.add_grid(title='Other Session Grid', nrows=3, ncols=3)
        _tick(plot_grid_tabs)

        # Tab exists but active is unchanged (still Workflows at index 0).
        assert len(plot_grid_tabs.tabs) == 3
        assert plot_grid_tabs.tabs.active == 0

    def test_local_grid_creation_switches_to_new_tab(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A grid created via this session's manager focuses its tab on poll."""
        plot_grid_tabs._grid_manager._on_add_grid(None)
        _tick(plot_grid_tabs)

        # Active tab should be the newly created grid (Workflows=0, Manage=1,
        # grid=2).
        assert plot_grid_tabs.tabs.active == 2

    def test_remove_grid_removes_tab_on_poll(self, plot_orchestrator, plot_grid_tabs):
        """Test that removing a grid removes its tab after a poll."""
        grid_id = plot_orchestrator.add_grid(title='To Remove', nrows=3, ncols=3)
        _tick(plot_grid_tabs)
        assert len(plot_grid_tabs.tabs) == 3  # Workflows + Manage + Grid

        plot_orchestrator.remove_grid(grid_id)
        _tick(plot_grid_tabs)

        # Should only have two static tabs left (Workflows + Manage)
        assert len(plot_grid_tabs.tabs) == 2

    def test_removing_grid_updates_correctly(self, plot_orchestrator, plot_grid_tabs):
        """Test that removing a grid from the middle works correctly."""
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        grid_id_2 = plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)
        plot_orchestrator.add_grid(title='Grid 3', nrows=4, ncols=4)
        _tick(plot_grid_tabs)

        # Remove middle grid
        plot_orchestrator.remove_grid(grid_id_2)
        _tick(plot_grid_tabs)

        # Should have Workflows + Manage + 2 remaining grids
        assert len(plot_grid_tabs.tabs) == 4

    def _make_widget(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        job_service,
        job_orchestrator,
        plot_data_service,
        session_id,
    ):
        registry = SessionRegistry()
        session_updater = SessionUpdater(
            session_id=SessionId(session_id),
            session_registry=registry,
            notification_queue=NotificationQueue(),
        )
        workflow_status_widget = WorkflowStatusListWidget(
            orchestrator=job_orchestrator,
            job_service=job_service,
        )
        return PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=session_updater,
        )

    def test_multiple_widget_instances_stay_synchronized(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        job_service,
        job_orchestrator,
        plot_data_service,
    ):
        """Two widgets sharing an orchestrator both reconcile on their polls."""
        widget1 = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            job_service,
            job_orchestrator,
            plot_data_service,
            'session-1',
        )
        widget2 = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            job_service,
            job_orchestrator,
            plot_data_service,
            'session-2',
        )

        # Add grid via orchestrator
        grid_id = plot_orchestrator.add_grid(title='Shared Grid', nrows=3, ncols=3)
        _tick(widget1, widget2)

        # Both widgets should have the new tab
        assert len(widget1.tabs) == 3  # Workflows + Manage + Shared Grid
        assert len(widget2.tabs) == 3

        # Remove grid
        plot_orchestrator.remove_grid(grid_id)
        _tick(widget1, widget2)

        # Both widgets should reflect removal
        assert len(widget1.tabs) == 2  # Workflows + Manage
        assert len(widget2.tabs) == 2

    def test_local_creation_focuses_only_creating_session(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        job_service,
        job_orchestrator,
        plot_data_service,
    ):
        """Headline cross-session regression: a grid created via session A's
        local manager path focuses the tab in A only; B gains the tab but its
        active tab is unchanged. On the pre-change push code this failed because
        ``_on_grid_created`` set ``tabs.active`` in every session."""
        widget_a = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            job_service,
            job_orchestrator,
            plot_data_service,
            'session-a',
        )
        widget_b = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            job_service,
            job_orchestrator,
            plot_data_service,
            'session-b',
        )
        assert widget_a.tabs.active == 0
        assert widget_b.tabs.active == 0

        # A creates a grid through its own manager (local path sets A's pending
        # focus); B never learns it was local.
        widget_a._grid_manager._on_add_grid(None)
        _tick(widget_a, widget_b)

        # Both gained the tab.
        assert len(widget_a.tabs) == 3
        assert len(widget_b.tabs) == 3
        # A focused the new grid; B's active tab is unchanged.
        assert widget_a.tabs.active == 2
        assert widget_b.tabs.active == 0

    def test_replace_grid_keeps_position_without_stealing_focus(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        job_service,
        job_orchestrator,
        plot_data_service,
    ):
        """replace_grid keeps the tab position; a non-creating session viewing
        the replaced grid stays on that position and is not thrown elsewhere."""
        widget_b = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            job_service,
            job_orchestrator,
            plot_data_service,
            'session-b',
        )
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _tick(widget_b)
        # B views the grid tab (index 2: Workflows, Manage, G).
        widget_b.tabs.active = 2

        # Another session replaces the grid; B carries no local focus flag.
        plot_orchestrator.replace_grid(grid_id, 'G2', nrows=3, ncols=3)
        _tick(widget_b)

        static = widget_b._static_tabs_count
        assert widget_b.tabs._names[static:] == ['G2']
        # Same position; focus not stolen to a static tab.
        assert widget_b.tabs.active == 2


class TestManageTab:
    """Tests for the Manage tab functionality."""

    def test_manage_tab_count_stable_when_grids_added(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Test that adding grids doesn't remove or duplicate the Manage tab."""
        initial_count = len(plot_grid_tabs.tabs)
        plot_orchestrator.add_grid(title='Grid 1', nrows=2, ncols=2)
        _tick(plot_grid_tabs)
        # Should have exactly one more tab
        assert len(plot_grid_tabs.tabs) == initial_count + 1

        plot_orchestrator.add_grid(title='Grid 2', nrows=3, ncols=3)
        _tick(plot_grid_tabs)
        # Should have exactly one more tab again
        assert len(plot_grid_tabs.tabs) == initial_count + 2


def _register_active_layer(plot_orchestrator, plot_data_service, plot_grid_tabs):
    """Register a layer with an active viewer token held by the session.

    Returns the layer id. Used to assert tier-2 sever releases the token.
    """
    from uuid import uuid4

    from ess.livedata.dashboard.plot_data_service import LayerId
    from ess.livedata.dashboard.session_layer import SessionLayer

    layer_id = LayerId(uuid4())
    plot_data_service.job_started(layer_id, object())
    session_layer = SessionLayer(layer_id=layer_id)
    plot_grid_tabs._session_layers[layer_id] = session_layer
    plot_orchestrator.activate_layer(layer_id, session_layer, True)
    return layer_id


class TestShutdown:
    """Tests for widget shutdown and cleanup."""

    def test_sever_releases_viewer_tokens(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """Tier-2 sever releases the session's viewer/interest tokens and drops
        its session-layer records. There is no lifecycle subscription to sever:
        topology changes stop being observed once polling stops."""
        layer_id = _register_active_layer(
            plot_orchestrator, plot_data_service, plot_grid_tabs
        )
        assert plot_data_service.has_viewers(layer_id)

        plot_grid_tabs.sever()

        assert not plot_data_service.has_viewers(layer_id)
        assert plot_grid_tabs._session_layers == {}

    def test_sever_is_idempotent(self, plot_grid_tabs):
        """Test that tier-2 sever can be called multiple times."""
        plot_grid_tabs.sever()
        plot_grid_tabs.sever()  # Should not raise

    def test_dispose_widgets_is_idempotent(self, plot_grid_tabs):
        """Test that tier-1 dispose_widgets can be called multiple times."""
        plot_grid_tabs.dispose_widgets()
        plot_grid_tabs.dispose_widgets()  # Should not raise


class _FakeDocument:
    """Captures next-tick callbacks scheduled by the reaper path."""

    def __init__(self):
        self.next_tick_callbacks = []

    def add_next_tick_callback(self, callback):
        self.next_tick_callbacks.append(callback)


class _FakeCallback:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class TestReaperTeardown:
    """#955: stale-session reaper severs shared state without touching the
    Bokeh document on the reaper thread."""

    def _make_widget(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        registry,
        document,
    ):
        updater = SessionUpdater(
            session_id=SessionId('stale-session'),
            session_registry=registry,
            notification_queue=NotificationQueue(),
            document=document,
        )
        callback = _FakeCallback()
        updater.set_periodic_callback(callback)
        widget = PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=updater,
        )
        return widget, callback

    def test_reaper_severs_shared_state_without_touching_document(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
    ):
        registry = SessionRegistry(stale_timeout_seconds=-1.0)
        document = _FakeDocument()
        widget, callback = self._make_widget(
            plot_orchestrator,
            workflow_registry,
            plotting_controller,
            workflow_status_widget,
            plot_data_service,
            registry,
            document,
        )
        # Hold an active viewer token so we can observe tier-2 release it.
        layer_id = _register_active_layer(plot_orchestrator, plot_data_service, widget)
        assert plot_data_service.has_viewers(layer_id)

        cleaned = registry.cleanup_stale_sessions()

        assert SessionId('stale-session') in cleaned
        # Tier 2 ran inline on the reaper thread: the session's viewer token was
        # released and its session-layer records cleared. There is no lifecycle
        # subscription to sever under polling.
        assert not plot_data_service.has_viewers(layer_id)
        assert widget._session_layers == {}
        # Tier 1 was NOT run on the reaper thread: the periodic callback is not
        # stopped here, it is scheduled onto the session's IOLoop instead.
        assert not callback.stopped
        assert len(document.next_tick_callbacks) == 1


class TestComposeMixedLayers:
    """Composition of cells mixing dynamic and static (overlay) layers."""

    def test_static_layer_does_not_break_autoscale_controller(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        """A static overlay layer must not be fed to the autoscale controller.

        Static plotters are not ``Plotter`` subclasses and lack
        ``AUTOSCALE_AXES``; mixing one with a dynamic layer previously raised
        ``AttributeError`` while building the cell's ``CellAutoscaleController``.
        """
        from uuid import uuid4

        import holoviews as hv

        from ess.livedata.config.workflow_spec import WorkflowId
        from ess.livedata.dashboard.data_roles import PRIMARY
        from ess.livedata.dashboard.plot_data_service import LayerId
        from ess.livedata.dashboard.plot_orchestrator import (
            DataSourceConfig,
            Layer,
            PlotCell,
            PlotConfig,
        )
        from ess.livedata.dashboard.plot_params import TimeWindowParams
        from ess.livedata.dashboard.session_layer import SessionLayer
        from ess.livedata.dashboard.static_plots import (
            LinesCoordinates,
            LinesPlotter,
            VLinesParams,
        )
        from ess.livedata.dashboard.widgets.plot_grid_tabs import CellId

        wf = WorkflowId(instrument='test', name='wf', version=1)
        dynamic_config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=wf, source_names=['s1'], view_name='result'
                )
            },
            plot_name='lines',
            params=TimeWindowParams(),
        )
        static_config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=wf, source_names=[], view_name='guides'
                )
            },
            plot_name='vlines',
            params=TimeWindowParams(),
        )
        assert static_config.is_static()

        dynamic_layer = Layer(layer_id=LayerId(uuid4()), config=dynamic_config)
        static_layer = Layer(layer_id=LayerId(uuid4()), config=static_config)
        cell = PlotCell(geometry=_GEO, layers=[dynamic_layer, static_layer])

        dynamic_plotter = FakePlotter(presenter_cls=CurvePresenter)
        dynamic_plotter.compute(hv.Curve([1, 2, 3]))
        static_plotter = LinesPlotter.vlines(
            VLinesParams(geometry=LinesCoordinates(positions='10, 20'))
        )
        static_plotter.compute({})

        for layer, plotter in (
            (dynamic_layer, dynamic_plotter),
            (static_layer, static_plotter),
        ):
            plot_data_service.job_started(layer.layer_id, plotter)
            plot_data_service.data_arrived(layer.layer_id)
            state = plot_data_service.get(layer.layer_id)
            session_layer = SessionLayer(layer_id=layer.layer_id)
            session_layer.ensure_components(state)
            plot_grid_tabs._session_layers[layer.layer_id] = session_layer

        cell_id = CellId(uuid4())
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_widget = plot_grid_tabs._build_cell(cell_id, cell, grid_id)

        assert cell_widget.has_plot
        # The dynamic layer still drives autoscale; controller was built.
        assert cell_widget.autoscale_controller is not None


class TestComposeCellLegend:
    """Legend placement on a cell that fuses several layers into one figure."""

    @staticmethod
    def _add_line_layer(plot_grid_tabs, plot_data_service, *, output: str, position):
        import uuid

        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey, WorkflowId
        from ess.livedata.dashboard.data_roles import PRIMARY
        from ess.livedata.dashboard.plot_data_service import LayerId
        from ess.livedata.dashboard.plot_orchestrator import (
            DataSourceConfig,
            Layer,
            PlotConfig,
        )
        from ess.livedata.dashboard.plot_params import (
            LegendParams,
            PlotParams1d,
        )
        from ess.livedata.dashboard.plots import LinePlotter
        from ess.livedata.dashboard.session_layer import SessionLayer

        wf = WorkflowId(instrument='test', name='wf', version=1)
        params = PlotParams1d(legend=LegendParams(position=position))
        config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=wf, source_names=['bank0'], view_name=output
                )
            },
            plot_name='lines',
            params=params,
        )
        layer = Layer(layer_id=LayerId(uuid.uuid4()), config=config)

        plotter = LinePlotter.from_params(params)
        key = DataKey(workflow_id=wf, source_name='bank0', output_name=output)
        data = sc.DataArray(
            sc.array(dims=['x'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={'x': sc.array(dims=['x'], values=[10.0, 20.0, 30.0], unit='m')},
        )
        plotter.compute({PRIMARY: {key: data}})

        plot_data_service.job_started(layer.layer_id, plotter)
        plot_data_service.data_arrived(layer.layer_id)
        state = plot_data_service.get(layer.layer_id)
        session_layer = SessionLayer(layer_id=layer.layer_id)
        session_layer.ensure_components(state)
        plot_grid_tabs._session_layers[layer.layer_id] = session_layer
        return layer

    def _figure(self, plot_grid_tabs, plot_orchestrator, layers):
        from uuid import uuid4

        from holoviews.plotting.bokeh import BokehRenderer

        from ess.livedata.dashboard.plot_orchestrator import PlotCell
        from ess.livedata.dashboard.widgets.plot_grid_tabs import CellId

        cell = PlotCell(geometry=_GEO, layers=layers)
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_widget = plot_grid_tabs._build_cell(CellId(uuid4()), cell, grid_id)
        assert cell_widget.has_plot
        return BokehRenderer.instance().get_plot(cell_widget._plot).state

    def test_fused_layers_keep_the_legend_beside_the_plot(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        """Collating drops the layers' own legend opts, so the cell re-applies."""
        from ess.livedata.dashboard.plot_params import LegendPosition

        layers = [
            self._add_line_layer(
                plot_grid_tabs,
                plot_data_service,
                output=output,
                position=LegendPosition.right,
            )
            for output in ('counts', 'errors')
        ]
        figure = self._figure(plot_grid_tabs, plot_orchestrator, layers)

        (legend,) = figure.legend
        assert legend in figure.right

    def test_fused_layers_can_drop_the_legend(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        from ess.livedata.dashboard.plot_params import LegendPosition

        layers = [
            self._add_line_layer(
                plot_grid_tabs,
                plot_data_service,
                output=output,
                position=LegendPosition.hidden,
            )
            for output in ('counts', 'errors')
        ]
        figure = self._figure(plot_grid_tabs, plot_orchestrator, layers)

        assert not any(legend.items for legend in figure.legend)

    def test_fused_layers_keep_the_legend_inside_by_default(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        from ess.livedata.dashboard.plot_params import LegendPosition

        layers = [
            self._add_line_layer(
                plot_grid_tabs,
                plot_data_service,
                output=output,
                position=LegendPosition.top_right,
            )
            for output in ('counts', 'errors')
        ]
        figure = self._figure(plot_grid_tabs, plot_orchestrator, layers)

        (legend,) = figure.legend
        assert legend.location == 'top_right'
        assert legend not in figure.right


class TestFigureToolbars:
    """The session's checkbox shows or hides the toolbar of every figure.

    A hidden toolbar keeps its tools, which stay reachable from the figure's
    right-click menu.
    """

    @staticmethod
    def _config(workflow_id: WorkflowId, combine_mode):
        from dataclasses import replace

        from ess.livedata.dashboard.plot_params import LayoutParams
        from ess.livedata.dashboard.plotter_registry import plotter_registry

        return replace(
            _workflow_plot_config(workflow_id),
            params=plotter_registry.get_spec('lines').params(
                layout=LayoutParams(combine_mode=combine_mode)
            ),
        )

    @pytest.fixture(params=['overlay', 'layout'])
    def shown_cell(
        self,
        request,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ) -> CellId:
        """A visible cell with data, one figure or a layout-mode layer."""
        from ess.livedata.dashboard.plot_params import CombineMode

        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=1, ncols=1)
        cell_id = plot_orchestrator.add_cell(grid_id, _GEO)
        plot_orchestrator.add_layer(
            cell_id, self._config(workflow_id, CombineMode(request.param))
        )
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        _show_grid(plot_grid_tabs, grid_id)
        return cell_id

    @staticmethod
    def _rendered(tabs: PlotGridTabs, cell_id: CellId):
        """The rendered figure, or the grid holding a layout's shared toolbar."""
        from bokeh.models import GridPlot, Plot

        root = tabs._cells[cell_id].view.get_root()
        (grid_or_figure,) = list(root.select({'type': GridPlot})) or list(
            root.select({'type': Plot})
        )
        return grid_or_figure

    def test_toolbars_are_shown_by_default(self, plot_grid_tabs, shown_cell):
        assert plot_grid_tabs.figure_toolbar_toggle.value
        assert self._rendered(plot_grid_tabs, shown_cell).toolbar_location is not None

    def test_unchecking_hides_the_toolbar_but_keeps_the_tools(
        self, plot_grid_tabs, shown_cell
    ):
        plot_grid_tabs.figure_toolbar_toggle.value = False

        rendered = self._rendered(plot_grid_tabs, shown_cell)
        assert rendered.toolbar_location is None
        assert rendered.toolbar.tools

    def test_rechecking_shows_the_toolbar_again(self, plot_grid_tabs, shown_cell):
        plot_grid_tabs.figure_toolbar_toggle.value = False
        plot_grid_tabs.figure_toolbar_toggle.value = True

        assert self._rendered(plot_grid_tabs, shown_cell).toolbar_location is not None

    def test_toggle_rebuilds_the_shown_cell(self, plot_grid_tabs, shown_cell):
        before = plot_grid_tabs._cells[shown_cell]

        plot_grid_tabs.figure_toolbar_toggle.value = False

        assert plot_grid_tabs._cells[shown_cell] is not before


class TestComposeTableLayer:
    """Composition of a cell containing a table layer.

    Tables render as a DataTable widget, not a plain Bokeh figure, so they
    cannot be fused via ``hv.Overlay``. Such a layer is forbidden from sharing a
    cell with other layers (enforced in ``PlotOrchestrator``); the cell widget
    therefore only ever renders a table as the sole layer.
    """

    @staticmethod
    def _add_table_layer(plot_grid_tabs, plot_data_service, *, output: str):
        import uuid

        import holoviews as hv
        import scipp as sc

        from ess.livedata.config.workflow_spec import (
            DataKey,
            WorkflowId,
        )
        from ess.livedata.dashboard.data_roles import PRIMARY
        from ess.livedata.dashboard.plot_data_service import LayerId
        from ess.livedata.dashboard.plot_orchestrator import (
            DataSourceConfig,
            Layer,
            PlotConfig,
        )
        from ess.livedata.dashboard.plot_params import PlotParamsTable
        from ess.livedata.dashboard.session_layer import SessionLayer
        from ess.livedata.dashboard.table_plotter import TablePlotter

        wf = WorkflowId(instrument='test', name='wf', version=1)
        config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=wf, source_names=['bank0'], view_name=output
                )
            },
            plot_name='table',
            params=PlotParamsTable(),
        )
        layer = Layer(layer_id=LayerId(uuid.uuid4()), config=config)

        plotter = TablePlotter.from_params(PlotParamsTable())
        key = DataKey(
            workflow_id=wf,
            source_name='bank0',
            output_name=output,
        )
        plotter.compute({PRIMARY: {key: sc.DataArray(sc.scalar(1.0, unit='counts'))}})
        assert isinstance(plotter.get_cached_state(), hv.Table)

        plot_data_service.job_started(layer.layer_id, plotter)
        plot_data_service.data_arrived(layer.layer_id)
        state = plot_data_service.get(layer.layer_id)
        session_layer = SessionLayer(layer_id=layer.layer_id)
        session_layer.ensure_components(state)
        plot_grid_tabs._session_layers[layer.layer_id] = session_layer
        return layer

    def test_single_table_layer_is_not_a_layout(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        from uuid import uuid4

        import holoviews as hv

        from ess.livedata.dashboard.plot_orchestrator import PlotCell
        from ess.livedata.dashboard.widgets.plot_grid_tabs import CellId

        layer = self._add_table_layer(
            plot_grid_tabs, plot_data_service, output='counts'
        )
        cell = PlotCell(
            geometry=_GEO,
            layers=[layer],
        )
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        cell_widget = plot_grid_tabs._build_cell(CellId(uuid4()), cell, grid_id)

        assert cell_widget.has_plot
        assert not isinstance(cell_widget._plot, hv.Layout)


class TestDisabledGridTabs:
    """Tests for disabled grid handling in PlotGridTabs."""

    def test_disabled_grid_not_shown_on_init(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        session_updater,
    ):
        """Disabled grids are not added as tabs during initialization."""
        plot_orchestrator.add_grid(title='Visible', nrows=2, ncols=2)
        grid_id = plot_orchestrator.add_grid(title='Hidden', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)

        widget = PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=session_updater,
        )

        # 2 static tabs + 1 visible grid = 3
        assert len(widget.tabs) == 3
        assert 'Visible' in widget.tabs._names
        assert 'Hidden' not in widget.tabs._names

    def test_disabling_grid_removes_tab(self, plot_orchestrator, plot_grid_tabs):
        """Disabling a grid removes its tab."""
        grid_id = plot_orchestrator.add_grid(title='Will Hide', nrows=2, ncols=2)
        _tick(plot_grid_tabs)
        tabs_before = len(plot_grid_tabs.tabs)

        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        _tick(plot_grid_tabs)

        assert len(plot_grid_tabs.tabs) == tabs_before - 1

    def test_re_enabling_grid_adds_tab_back(self, plot_orchestrator, plot_grid_tabs):
        """Re-enabling a disabled grid adds its tab back."""
        grid_id = plot_orchestrator.add_grid(title='Toggle', nrows=2, ncols=2)
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        _tick(plot_grid_tabs)
        tabs_after_disable = len(plot_grid_tabs.tabs)

        plot_orchestrator.set_grid_enabled(grid_id, enabled=True)
        _tick(plot_grid_tabs)

        assert len(plot_grid_tabs.tabs) == tabs_after_disable + 1

    def test_poll_skips_disabled_grids(self, plot_orchestrator, plot_grid_tabs):
        """Polling skips disabled grids and cleans up their session layers."""
        from uuid import uuid4

        from ess.livedata.dashboard.plot_data_service import LayerId
        from ess.livedata.dashboard.session_layer import SessionLayer

        grid_id = plot_orchestrator.add_grid(title='Will Disable', nrows=2, ncols=2)

        # Simulate a session layer that was created while the grid was active
        fake_layer_id = LayerId(uuid4())
        plot_grid_tabs._session_layers[fake_layer_id] = SessionLayer(
            layer_id=fake_layer_id
        )

        # Disable the grid — poll should not visit it, so session layer
        # becomes orphaned and gets cleaned up
        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        plot_grid_tabs._poll_for_plot_updates()

        assert fake_layer_id not in plot_grid_tabs._session_layers

    def test_reorder_updates_tab_order(self, plot_orchestrator, plot_grid_tabs):
        """Moving a grid updates tab order."""
        plot_orchestrator.add_grid(title='Alpha', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='Beta', nrows=2, ncols=2)

        plot_orchestrator.move_grid(id_b, -1)
        _tick(plot_grid_tabs)

        static = plot_grid_tabs._static_tabs_count
        grid_titles = plot_grid_tabs.tabs._names[static:]
        assert grid_titles == ['Beta', 'Alpha']

    def test_active_grid_id_resolves_correctly_with_first_grid_disabled(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Active tab maps to the right grid when the first grid is disabled.

        A disabled grid preceding enabled ones must not skew the tab->grid
        mapping: it has no tab, so the first visible grid tab is the first
        *enabled* grid, not the first entry in ``_grid_widgets``.
        """
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)
        id_c = plot_orchestrator.add_grid(title='C', nrows=2, ncols=2)

        plot_orchestrator.set_grid_enabled(id_a, enabled=False)
        _tick(plot_grid_tabs)

        static = plot_grid_tabs._static_tabs_count
        # Two visible grid tabs: B then C.
        assert plot_grid_tabs.tabs._names[static:] == ['B', 'C']

        plot_grid_tabs.tabs.active = static
        assert plot_grid_tabs._get_active_grid_id() == id_b

        plot_grid_tabs.tabs.active = static + 1
        assert plot_grid_tabs._get_active_grid_id() == id_c

    def test_active_grid_id_resolves_correctly_with_middle_grid_disabled(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Active tab maps to the right grid when a middle grid is disabled."""
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        id_b = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)
        id_c = plot_orchestrator.add_grid(title='C', nrows=2, ncols=2)

        plot_orchestrator.set_grid_enabled(id_b, enabled=False)
        _tick(plot_grid_tabs)

        static = plot_grid_tabs._static_tabs_count
        assert plot_grid_tabs.tabs._names[static:] == ['A', 'C']

        plot_grid_tabs.tabs.active = static
        assert plot_grid_tabs._get_active_grid_id() == id_a

        plot_grid_tabs.tabs.active = static + 1
        assert plot_grid_tabs._get_active_grid_id() == id_c

    def test_removing_grid_after_disabled_grid_removes_right_tab(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Removing an enabled grid preceded by a disabled one pops its tab.

        With the first grid disabled, the positional tab index of a later grid
        differs from its index in ``_grid_widgets``; removal must pop the tab
        that actually belongs to the removed grid.
        """
        id_a = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)
        id_c = plot_orchestrator.add_grid(title='C', nrows=2, ncols=2)

        plot_orchestrator.set_grid_enabled(id_a, enabled=False)
        _tick(plot_grid_tabs)

        static = plot_grid_tabs._static_tabs_count
        assert plot_grid_tabs.tabs._names[static:] == ['B', 'C']

        plot_orchestrator.remove_grid(id_c)
        _tick(plot_grid_tabs)

        # C's tab is gone; B remains.
        assert plot_grid_tabs.tabs._names[static:] == ['B']


def _show_grid(plot_grid_tabs: PlotGridTabs, grid_id: GridId) -> None:
    """Switch to the grid's tab and run the pass the switch requests."""
    tabbed = plot_grid_tabs._tabbed_grid_ids()
    plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count + (
        tabbed.index(grid_id)
    )
    _tick(plot_grid_tabs)


def _built_at_materialization(
    plot_grid_tabs: PlotGridTabs, cell_id: CellId, index: int
) -> list[bool]:
    """Record whether the cell is built at each materialization of tab ``index``.

    Panel builds the models of the active tab on each ``objects`` change (see
    ``TestRevealOrdering``), so this records, at each such change while
    ``index`` is active, whether the cell was in the grid in time.
    """
    built: list[bool] = []

    def record(_) -> None:
        if plot_grid_tabs.tabs.active == index:
            built.append(cell_id in plot_grid_tabs._cells)

    plot_grid_tabs.tabs.param.watch(record, 'objects')
    return built


_TOPOLOGY_CHANGES = {
    'grid-added': lambda orch, ids: orch.add_grid(title='New', nrows=1, ncols=1),
    'earlier-grid-removed': lambda orch, ids: orch.remove_grid(ids['X']),
    'earlier-grid-disabled': lambda orch, ids: orch.set_grid_enabled(
        ids['X'], enabled=False
    ),
    'later-grid-removed': lambda orch, ids: orch.remove_grid(ids['Y']),
    'later-grid-disabled': lambda orch, ids: orch.set_grid_enabled(
        ids['Y'], enabled=False
    ),
    'grids-reordered': lambda orch, ids: orch.move_grid(ids['B'], -1),
}
# Replacing a grid gives it a new id and so a new tab: the one change that
# shows a new title, and one that cannot keep the grid's models.
_TITLE_CHANGES = {
    **_TOPOLOGY_CHANGES,
    'grid-replaced': lambda orch, ids: orch.replace_grid(
        ids['A'], 'Replaced', nrows=1, ncols=1
    ),
}


class TestGridTabsKeepModels:
    """A grid that keeps its tab across a topology change keeps its models.

    Building a grid's Bokeh models means building every figure in it, so a
    grid that is popped and re-appended pays a full rebuild on its next
    reveal. A tab that stays in the list must keep its models.
    """

    @pytest.fixture
    def rendered(self, plot_orchestrator, plot_grid_tabs):
        """Grids X, A, B, Y; B and then A viewed, so both hold models."""
        ids = {
            title: plot_orchestrator.add_grid(title=title, nrows=1, ncols=1)
            for title in ('X', 'A', 'B', 'Y')
        }
        _add_static_cell(plot_orchestrator, ids['A'], _GEO)
        _add_static_cell(plot_orchestrator, ids['B'], _GEO)
        _tick(plot_grid_tabs)
        root = plot_grid_tabs.tabs.get_root(Document())
        models = {}
        for title in ('B', 'A'):
            _show_grid(plot_grid_tabs, ids[title])
            models[title] = self._active_child(plot_grid_tabs, root)
        return ids, root, models

    @staticmethod
    def _active_child(plot_grid_tabs: PlotGridTabs, root):
        return root.tabs[plot_grid_tabs.tabs.active].child

    @pytest.mark.parametrize(
        'change', _TOPOLOGY_CHANGES.values(), ids=_TOPOLOGY_CHANGES
    )
    def test_shown_and_hidden_grids_keep_their_models(
        self, plot_orchestrator, plot_grid_tabs, rendered, change
    ):
        ids, root, models = rendered

        change(plot_orchestrator, ids)
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._get_active_grid_id() == ids['A']
        assert self._active_child(plot_grid_tabs, root) is models['A']
        _show_grid(plot_grid_tabs, ids['B'])
        assert self._active_child(plot_grid_tabs, root) is models['B']

    @pytest.mark.parametrize('change', _TITLE_CHANGES.values(), ids=_TITLE_CHANGES)
    def test_rendered_titles_follow_the_topology(
        self, plot_orchestrator, plot_grid_tabs, rendered, change
    ):
        ids, root, _ = rendered

        change(plot_orchestrator, ids)
        _tick(plot_grid_tabs)

        static = plot_grid_tabs._static_tabs_count
        expected = [
            config.title
            for config in plot_orchestrator.get_all_grids().values()
            if config.enabled
        ]
        assert [panel.title for panel in root.tabs[static:]] == expected


class TestHiddenTabsStayInDocument:
    """The last grid stays in the document while a tab without plots is shown.

    Taking it out makes the browser discard its views and build them again on
    return, although the server still has the models. Two grids are never kept:
    the browser lays out hidden ones too, on every change of the structure.
    """

    WORKFLOWS, MANAGE = 0, 1

    @pytest.fixture
    def grids(self, plot_orchestrator, plot_grid_tabs) -> dict[str, GridId]:
        grids = {
            title: plot_orchestrator.add_grid(title=title, nrows=1, ncols=1)
            for title in ('A', 'B')
        }
        for grid_id in grids.values():
            _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        return grids

    @pytest.fixture
    def root(self, plot_grid_tabs, grids):
        return plot_grid_tabs.tabs.get_root(Document())

    @staticmethod
    def _in_document(root) -> set[str]:
        return {tab.title for tab in root.tabs if not isinstance(tab.child, Spacer)}

    def test_tab_never_shown_has_no_content(self, root):
        assert self._in_document(root) == {'Workflows'}

    def test_grid_stays_while_static_tabs_are_shown(self, plot_grid_tabs, grids, root):
        _show_grid(plot_grid_tabs, grids['A'])
        child = root.tabs[root.active].child

        plot_grid_tabs.tabs.active = self.WORKFLOWS
        plot_grid_tabs.tabs.active = self.MANAGE
        assert child in [tab.child for tab in root.tabs]

        tabs_before = list(root.tabs)
        _show_grid(plot_grid_tabs, grids['A'])
        assert root.tabs == tabs_before
        assert root.tabs[root.active].child is child

    @pytest.mark.parametrize('via_static_tab', [False, True])
    def test_opening_another_grid_takes_the_previous_one_out(
        self, plot_grid_tabs, grids, root, via_static_tab
    ):
        _show_grid(plot_grid_tabs, grids['A'])
        if via_static_tab:
            plot_grid_tabs.tabs.active = self.WORKFLOWS

        _show_grid(plot_grid_tabs, grids['B'])

        assert self._in_document(root) == {'Workflows', 'B'}

    def test_grid_that_left_the_document_returns_with_its_models(
        self, plot_grid_tabs, grids, root
    ):
        _show_grid(plot_grid_tabs, grids['A'])
        child = root.tabs[root.active].child
        _show_grid(plot_grid_tabs, grids['B'])

        _show_grid(plot_grid_tabs, grids['A'])

        assert root.tabs[root.active].child is child

    def test_removed_grid_leaves_the_document(
        self, plot_orchestrator, plot_grid_tabs, grids, root
    ):
        _show_grid(plot_grid_tabs, grids['A'])
        plot_grid_tabs.tabs.active = self.WORKFLOWS

        plot_orchestrator.remove_grid(grids['A'])
        _tick(plot_grid_tabs)

        assert self._in_document(root) == {'Workflows'}


_TAB_LOSSES = {
    'removed': lambda orch, grid_id: orch.remove_grid(grid_id),
    'disabled': lambda orch, grid_id: orch.set_grid_enabled(grid_id, enabled=False),
}


class TestActiveGridLosesItsTab:
    """A session whose visible grid loses its tab lands on a valid tab.

    It stays at the grid's position, clamped to the last tab, so the grid that
    followed takes over, else the one before, else Manage Plots.

    Ticks are deferred as with a real document, so the tick the tab switch
    requests does not run inside the reconcile that switched.
    """

    @pytest.fixture
    def plot_grid_tabs(self, deferred_tick_tabs) -> PlotGridTabs:
        return deferred_tick_tabs

    @pytest.fixture
    def ids(self, plot_orchestrator, plot_grid_tabs) -> dict[str, GridId]:
        ids = {
            title: plot_orchestrator.add_grid(title=title, nrows=1, ncols=1)
            for title in ('A', 'B', 'C')
        }
        _tick(plot_grid_tabs)
        return ids

    @pytest.mark.parametrize('lose', _TAB_LOSSES.values(), ids=_TAB_LOSSES)
    def test_last_grid_hands_over_to_the_one_before(
        self, plot_orchestrator, plot_grid_tabs, ids, lose
    ):
        _show_grid(plot_grid_tabs, ids['C'])

        lose(plot_orchestrator, ids['C'])
        _tick(plot_grid_tabs)

        tabs = plot_grid_tabs.tabs
        assert tabs._names[tabs.active] == 'B'

    @pytest.mark.parametrize('lose', _TAB_LOSSES.values(), ids=_TAB_LOSSES)
    def test_middle_grid_hands_over_to_the_one_after(
        self, plot_orchestrator, plot_grid_tabs, ids, lose
    ):
        _show_grid(plot_grid_tabs, ids['B'])

        lose(plot_orchestrator, ids['B'])
        _tick(plot_grid_tabs)

        tabs = plot_grid_tabs.tabs
        assert tabs._names[tabs.active] == 'C'

    @pytest.mark.parametrize('lose', _TAB_LOSSES.values(), ids=_TAB_LOSSES)
    def test_only_grid_hands_over_to_manage_plots(
        self, plot_orchestrator, plot_grid_tabs, ids, lose
    ):
        _show_grid(plot_grid_tabs, ids['C'])
        plot_orchestrator.remove_grid(ids['A'])
        plot_orchestrator.remove_grid(ids['B'])
        _tick(plot_grid_tabs)

        lose(plot_orchestrator, ids['C'])
        _tick(plot_grid_tabs)

        tabs = plot_grid_tabs.tabs
        assert tabs._names[tabs.active] == 'Manage Plots'

    @pytest.mark.parametrize('lose', _TAB_LOSSES.values(), ids=_TAB_LOSSES)
    @pytest.mark.parametrize(
        ('shown', 'taking_over'), [('C', 'B'), ('B', 'C')], ids=['last', 'middle']
    )
    def test_grid_taking_over_is_built_before_it_materializes(
        self, plot_orchestrator, plot_grid_tabs, ids, lose, shown, taking_over
    ):
        """The grid taking over is revealed like on a tab switch.

        In the middle case it takes over the shown grid's index, so ``active``
        does not change, and without care no tab switch runs the reveal hook.
        """
        cell_id = _add_static_cell(plot_orchestrator, ids[taking_over], _GEO)
        _show_grid(plot_grid_tabs, ids[shown])
        assert cell_id not in plot_grid_tabs._cells
        built = _built_at_materialization(
            plot_grid_tabs, cell_id, plot_grid_tabs._static_tabs_count + 1
        )

        lose(plot_orchestrator, ids[shown])
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._get_active_grid_id() == ids[taking_over]
        assert built
        assert all(built)

    def test_focus_on_a_created_grid_wins_over_the_handover(
        self, plot_orchestrator, plot_grid_tabs, ids
    ):
        """With both in one pass, only the created grid is revealed."""
        cell_id = _add_static_cell(plot_orchestrator, ids['C'], _GEO)
        _show_grid(plot_grid_tabs, ids['B'])

        plot_orchestrator.remove_grid(ids['B'])
        plot_grid_tabs._grid_manager._on_add_grid(None)
        _tick(plot_grid_tabs)

        new_id = next(reversed(plot_orchestrator.get_all_grids()))
        assert plot_grid_tabs._get_active_grid_id() == new_id
        assert cell_id not in plot_grid_tabs._cells


# Each shifts the tab of the active grid A; W starts disabled.
_SHIFTS_BEFORE_ACTIVE = {
    'earlier-grid-removed': lambda orch, ids: orch.remove_grid(ids['X']),
    'earlier-grid-disabled': lambda orch, ids: orch.set_grid_enabled(
        ids['X'], enabled=False
    ),
    'earlier-grid-re-enabled': lambda orch, ids: orch.set_grid_enabled(
        ids['W'], enabled=True
    ),
    'earlier-grid-moved-past': lambda orch, ids: orch.move_grid(ids['X'], 1),
}


class TestGridTabsMaterializeOnlyTheShownOne:
    """A topology change builds the models of no tab but the one shown after it.

    A grid that is not shown must not be materialized: for a re-enabled grid
    that kept its cell widgets this is a full figure build, paid in every
    session whose active grid sits behind it.

    Ticks are deferred as with a real document, so the tick a tab switch
    requests does not run inside the reconcile that switched.
    """

    @pytest.fixture
    def plot_grid_tabs(self, deferred_tick_tabs) -> PlotGridTabs:
        return deferred_tick_tabs

    @pytest.fixture
    def built_later(self, plot_orchestrator, plot_grid_tabs):
        """Grids W (disabled), X, A, B, Y with A shown; records built tabs.

        Returns the grid ids and the titles of the tabs that any later update
        of the rendered tab strip carries with new content. Not counted are the
        placeholder ``dynamic=True`` puts in for a tab, and content that was
        there before: the shown tab and those kept since they were last shown.

        This sees every update only because the test runs without the
        ``hold(doc)`` that wraps the pass in production: Bokeh's ``combine``
        mode merges the updates there and would hide an intermediate one.
        """
        ids = {
            title: plot_orchestrator.add_grid(title=title, nrows=1, ncols=1)
            for title in ('W', 'X', 'A', 'B', 'Y')
        }
        plot_orchestrator.set_grid_enabled(ids['W'], enabled=False)
        for grid_id in ids.values():
            _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        root = plot_grid_tabs.tabs.get_root(Document())
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count + 1
        _tick(plot_grid_tabs)
        assert plot_grid_tabs._get_active_grid_id() == ids['A']

        before = [tab.child for tab in root.tabs]
        built: set[str] = set()
        root.on_change(
            'tabs',
            lambda attr, old, new: built.update(
                tab.title
                for tab in new
                if not isinstance(tab.child, Spacer) and tab.child not in before
            ),
        )
        return ids, built

    @pytest.mark.parametrize(
        'change', _SHIFTS_BEFORE_ACTIVE.values(), ids=_SHIFTS_BEFORE_ACTIVE
    )
    def test_shift_in_front_of_the_shown_grid_builds_no_other(
        self, plot_orchestrator, plot_grid_tabs, built_later, change
    ):
        ids, built = built_later

        change(plot_orchestrator, ids)
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._get_active_grid_id() == ids['A']
        assert not built

    def test_index_past_the_old_last_tab(self, plot_orchestrator, plot_grid_tabs):
        """Re-enabling a grid in front of the shown last one grows the index."""
        ids = {
            title: plot_orchestrator.add_grid(title=title, nrows=1, ncols=1)
            for title in ('W', 'A')
        }
        plot_orchestrator.set_grid_enabled(ids['W'], enabled=False)
        _tick(plot_grid_tabs)
        _show_grid(plot_grid_tabs, ids['A'])
        assert plot_grid_tabs.tabs.active == len(plot_grid_tabs.tabs) - 1

        plot_orchestrator.set_grid_enabled(ids['W'], enabled=True)
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._get_active_grid_id() == ids['A']

    def test_created_grid_is_built_before_its_focus_materializes_it(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A grid created here from a template or as a copy holds cells.

        Focusing it must run the reveal hook before Panel builds its models,
        as on a tab switch.
        """
        a_id = plot_orchestrator.add_grid(title='A', nrows=1, ncols=1)
        _tick(plot_grid_tabs)
        _show_grid(plot_grid_tabs, a_id)
        new_id = plot_orchestrator.add_grid(title='N', nrows=1, ncols=1)
        cell_id = _add_static_cell(plot_orchestrator, new_id, _GEO)
        plot_grid_tabs._on_local_grid_created(new_id)
        built = _built_at_materialization(
            plot_grid_tabs, cell_id, plot_grid_tabs._static_tabs_count + 1
        )

        _tick(plot_grid_tabs)

        assert plot_grid_tabs._get_active_grid_id() == new_id
        assert built
        assert all(built)


def _static_plot_config(positions='10, 20'):
    """A static (no-workflow) vlines plot config, computed from params alone."""
    from ess.livedata.config.workflow_spec import WorkflowId
    from ess.livedata.dashboard.data_roles import PRIMARY
    from ess.livedata.dashboard.plot_orchestrator import DataSourceConfig, PlotConfig
    from ess.livedata.dashboard.static_plots import LinesCoordinates, VLinesParams

    return PlotConfig(
        data_sources={
            PRIMARY: DataSourceConfig(
                workflow_id=WorkflowId(instrument='test', name='wf', version=1),
                source_names=[],
                view_name='guides',
            )
        },
        plot_name='vlines',
        params=VLinesParams(geometry=LinesCoordinates(positions=positions)),
    )


def _add_static_cell(plot_orchestrator, grid_id, geometry, *, positions='10, 20'):
    """Add a cell with a single static (no-workflow) vlines layer.

    Static overlays compute from params alone, so they let cell-reconcile tests
    run without workflow data.
    """
    cell_id = plot_orchestrator.add_cell(grid_id, geometry)
    plot_orchestrator.add_layer(cell_id, _static_plot_config(positions))
    return cell_id


# Source and output of the workflow-backed layer below. Shared so the layer's
# subscription and the published data agree on the DataKey -- a mismatch would
# leave the layer without data, silently defeating tests that need it to
# compute.
_WORKFLOW_SOURCE = 'source1'
_WORKFLOW_VIEW = 'result'


def _workflow_plot_config(workflow_id: WorkflowId, *, view: str = _WORKFLOW_VIEW):
    """A workflow-backed lines plot config subscribing to ``view``."""
    from ess.livedata.dashboard.data_roles import PRIMARY
    from ess.livedata.dashboard.plot_orchestrator import DataSourceConfig, PlotConfig
    from ess.livedata.dashboard.plotter_registry import plotter_registry

    return PlotConfig(
        data_sources={
            PRIMARY: DataSourceConfig(
                workflow_id=workflow_id,
                source_names=[_WORKFLOW_SOURCE],
                view_name=view,
            )
        },
        plot_name='lines',
        params=plotter_registry.get_spec('lines').params(),
    )


def _add_workflow_cell(
    plot_orchestrator: PlotOrchestrator,
    grid_id: GridId,
    geometry: CellGeometry,
    workflow_id: WorkflowId,
) -> CellId:
    """Add a cell with a single workflow-backed lines layer.

    Unlike a static overlay, such a layer computes only once data has been
    pulled through its subscription, so it stays un-READY until the first
    viewer activates it.
    """
    cell_id = plot_orchestrator.add_cell(grid_id, geometry)
    plot_orchestrator.add_layer(cell_id, _workflow_plot_config(workflow_id))
    return cell_id


def _publish_layer_data(
    data_service: DataService,
    workflow_id: WorkflowId,
    *,
    view: str = _WORKFLOW_VIEW,
) -> None:
    """Publish one result on the key a ``_add_workflow_cell`` layer subscribes to."""
    import scipp as sc

    from ess.livedata.config.workflow_spec import DataKey

    key = DataKey(
        workflow_id=workflow_id,
        source_name=_WORKFLOW_SOURCE,
        output_name=view,
    )
    data_service[key] = sc.DataArray(
        sc.array(dims=['x'], values=[1.0, 2.0, 3.0]),
        coords={'x': sc.array(dims=['x'], values=[0.0, 1.0, 2.0])},
    )


def _inject_plotter_cell(
    plot_orchestrator: PlotOrchestrator,
    plot_data_service,
    grid_id: GridId,
    plotter,
) -> CellId:
    """Write a cell+layer straight into topology and register the plotter.

    Bypasses workflow subscriptions so the test controls the plotter (and its
    presenter) directly. The orchestrator's layer mappings are left untouched,
    so activation pulls are no-ops and the plotter's cached state is what the
    cell build composes.
    """
    from uuid import uuid4

    from ess.livedata.dashboard.data_roles import PRIMARY
    from ess.livedata.dashboard.plot_data_service import LayerId
    from ess.livedata.dashboard.plot_orchestrator import (
        DataSourceConfig,
        Layer,
        PlotCell,
        PlotConfig,
    )
    from tests.helpers.plot_fakes import EmptyParams

    layer_id = LayerId(uuid4())
    cell_id = CellId(uuid4())
    config = PlotConfig(
        data_sources={
            PRIMARY: DataSourceConfig(
                workflow_id=WorkflowId(instrument='test', name='wf', version=1),
                source_names=['src'],
                view_name='result',
            )
        },
        plot_name='image',
        params=EmptyParams(),
    )
    cell = PlotCell(
        geometry=_GEO,
        layers=[Layer(layer_id=layer_id, config=config)],
    )
    plot_orchestrator.peek_grid(grid_id).cells[cell_id] = cell
    plot_data_service.job_started(layer_id, plotter)
    plot_data_service.data_arrived(layer_id)
    return cell_id


class _FlakyPresenterPlotter(FakePlotter):
    """create_presenter raises on the first call, succeeds afterwards."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.remaining_failures = 1

    def create_presenter(self, *, owner=None):
        if self.remaining_failures:
            self.remaining_failures -= 1
            raise RuntimeError('injected presenter failure')
        return super().create_presenter(owner=owner)


@pytest.fixture
def flushed_layer(
    plot_orchestrator,
    plot_grid_tabs,
    job_orchestrator,
    data_service,
    workflow_id,
):
    """Active-grid workflow cell with one frame flushed and consumed.

    Returns ``(layer_id, presenter)`` with the presenter's pending update
    consumed, the layer READY (so further data bumps no version) and the wake
    gate quiet.
    """
    job_orchestrator.commit_workflow(workflow_id)
    grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
    cell_id = _add_workflow_cell(plot_orchestrator, grid_id, _GEO, workflow_id)
    _publish_layer_data(data_service, workflow_id)
    plot_orchestrator.flush_frames()
    _tick(plot_grid_tabs)
    plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
    layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
    presenter = plot_grid_tabs._session_layers[layer_id].components.presenter

    # Commit a frame while visible and let the pass flush it.
    _publish_layer_data(data_service, workflow_id)
    plot_orchestrator.flush_frames()
    assert presenter.has_pending_update()
    _tick(plot_grid_tabs)
    assert not presenter.has_pending_update()
    assert not plot_grid_tabs._has_pending_work()
    return layer_id, presenter


class TestLayerToolbars:
    """Per-layer toolbars are built when first revealed, not when hidden.

    A hidden Panel component still creates every one of its Bokeh models, and
    the toolbars start collapsed, so building them eagerly charges every
    session for detail most cells never show (#1198).
    """

    def _cell_widget(self, plot_orchestrator, plot_grid_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        # Reveal the grid so its cell is built (the switch runs the pass
        # synchronously in tests).
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        return next(iter(plot_grid_tabs._cells.values()))

    def test_collapsed_cell_builds_no_layer_toolbars(
        self, plot_orchestrator, plot_grid_tabs
    ):
        cell_widget = self._cell_widget(plot_orchestrator, plot_grid_tabs)

        assert cell_widget.layer_time_markups == {}

    def test_revealing_builds_them(self, plot_orchestrator, plot_grid_tabs):
        cell_widget = self._cell_widget(plot_orchestrator, plot_grid_tabs)
        click_tool(cell_widget.view, 'lt-tool-layer-details')

        assert cell_widget.toolbars_shown
        assert len(cell_widget.layer_time_markups) == 1

    def test_hiding_and_revealing_again_keeps_one_set(
        self, plot_orchestrator, plot_grid_tabs
    ):
        cell_widget = self._cell_widget(plot_orchestrator, plot_grid_tabs)
        click_tool(cell_widget.view, 'lt-tool-layer-details')
        panes = dict(cell_widget.layer_time_markups)
        click_tool(cell_widget.view, 'lt-tool-layer-details')
        click_tool(cell_widget.view, 'lt-tool-layer-details')

        assert cell_widget.layer_time_markups == panes

    def test_rebuild_preserves_revealed_toolbars(
        self, plot_orchestrator, plot_grid_tabs
    ):
        cell_widget = self._cell_widget(plot_orchestrator, plot_grid_tabs)
        cell_id = next(iter(plot_grid_tabs._cells))
        click_tool(cell_widget.view, 'lt-tool-layer-details')

        plot_orchestrator.set_cell_title(cell_id, 'renamed')
        _tick(plot_grid_tabs)

        rebuilt = plot_grid_tabs._cells[cell_id]
        assert rebuilt is not cell_widget
        assert rebuilt.toolbars_shown
        assert len(rebuilt.layer_time_markups) == 1


class TestCellDiffer:
    """The differ rules, as the pass applies them to real widgets.

    The rules are generic and policy-free: build what a plan has no widget
    for, rebuild when the build inputs differ, keep what is merely unplanned,
    defer while hidden, and leave the record untouched when a build raises.
    *Which* cells are planned, and which state changes count as an input
    difference, is policy — decided in ``cell_plan.py`` and tested with plain
    data in ``tests/dashboard/cell_plan_test.py``. The remaining rule,
    disposing what left the topology, is covered by ``TestOrphanSweep``, which
    also owns the token and session-layer release that goes with it.
    """

    def test_planned_cell_without_a_widget_is_built(
        self, plot_orchestrator, plot_grid_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)

        assert cell_id not in plot_grid_tabs._cells
        _tick(plot_grid_tabs)
        assert cell_id in plot_grid_tabs._cells

    def test_changed_build_inputs_rebuild_the_widget(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A cell title is one input among many (see ``cell_plan_test.py``);
        what is under test is that a differing input replaces the widget."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        widget_before = plot_grid_tabs._cells[cell_id]

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._cells[cell_id] is not widget_before

    def test_unchanged_build_inputs_keep_the_widget(
        self, plot_orchestrator, plot_grid_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        widget = plot_grid_tabs._cells[cell_id]

        _tick(plot_grid_tabs)

        assert plot_grid_tabs._cells[cell_id] is widget

    def test_unplanned_cell_keeps_its_widget(self, plot_orchestrator, plot_grid_tabs):
        """Disabling a grid drops its cells from the plans but not from the
        topology, so their widgets (and state) survive for the re-enable. Only
        leaving the topology disposes a widget."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        widget = plot_grid_tabs._cells[cell_id]

        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        _tick(plot_grid_tabs)

        assert plot_grid_tabs._cells.get(cell_id) is widget

        plot_orchestrator.set_grid_enabled(grid_id, enabled=True)
        _tick(plot_grid_tabs)
        assert cell_id in plot_grid_tabs._cells

    def test_reveal_builds_the_deferred_cell(self, plot_orchestrator, plot_grid_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        assert cell_id not in plot_grid_tabs._cells

        # The switch runs the pass synchronously in tests (no document).
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count

        assert cell_id in plot_grid_tabs._cells

    def test_input_changes_while_deferred_coalesce_into_one_build(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """#1216: a hidden cell's widget is not rebuilt per input change; the
        reveal compares once and builds once."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        static = plot_grid_tabs._static_tabs_count
        plot_grid_tabs.tabs.active = static
        widget = plot_grid_tabs._cells[cell_id]
        plot_grid_tabs.tabs.active = 0

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)
        plot_orchestrator.set_cell_title(cell_id, 'Renamed again')
        _tick(plot_grid_tabs)
        assert plot_grid_tabs._cells[cell_id] is widget

        plot_grid_tabs.tabs.active = static
        rebuilt = plot_grid_tabs._cells[cell_id]
        assert rebuilt is not widget

        _tick(plot_grid_tabs)
        assert plot_grid_tabs._cells[cell_id] is rebuilt

    def test_reveal_builds_the_deferred_cell_only_once(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        """The reveal's 0->1 activation bumps the layer version mid-pass.

        The build samples its inputs itself, so the widget records the
        post-activation state; recording what the plan saw instead would
        rebuild on the very next pass, discarding an already-rendered widget
        whose plot then stays subscribed to the layer pipe, doubling the
        grid's render cost for the rest of the session.

        Needs a workflow-backed layer: a static overlay is already READY while
        hidden, so its activation bumps nothing.
        """
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_workflow_cell(plot_orchestrator, grid_id, _GEO, workflow_id)
        # Data arrives while no session views the layer: the flush skips it, so
        # it is still WAITING_FOR_DATA when the tab is revealed.
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)

        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        widget = plot_grid_tabs._cells[cell_id]

        _tick(plot_grid_tabs)

        assert plot_grid_tabs._cells[cell_id] is widget


class TestCellActions:
    """User actions on cells, and the cross-session races around them.

    What is under test is the wiring between a click (or another session's
    edit) and the pass: which modals open, what the tab strip does, and which
    session state survives. The build/rebuild decisions the pass then makes
    belong to ``TestCellDiffer``.
    """

    def test_reenabled_grid_keeps_receiving_data(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        plot_data_service,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        """Disable must keep the SessionLayer the kept widget renders through:
        deleting it would bind the widget to a dead pipe with no build input
        changing to force a rebuild, freezing the cell's plot forever."""
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_workflow_cell(plot_orchestrator, grid_id, _GEO, workflow_id)
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        widget = plot_grid_tabs._cells[cell_id]
        components = plot_grid_tabs._session_layers[layer_id].components

        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        _tick(plot_grid_tabs)
        # Token released (no compute while hidden), but the render state the
        # kept widget is bound to survives.
        assert not plot_data_service.has_viewers(layer_id)
        assert plot_grid_tabs._session_layers[layer_id].components is components

        plot_orchestrator.set_grid_enabled(grid_id, enabled=True)
        _tick(plot_grid_tabs)
        # Disabling moved the session off the grid; show it again.
        _show_grid(plot_grid_tabs, grid_id)
        assert plot_grid_tabs._cells[cell_id] is widget

        # New data must still reach the widget's pipe.
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        presenter = plot_grid_tabs._session_layers[layer_id].components.presenter
        assert presenter.has_pending_update()
        _tick(plot_grid_tabs)
        assert not presenter.has_pending_update()

    def test_cell_edit_does_not_churn_tabs(self, plot_orchestrator, plot_grid_tabs):
        """Cell-level changes bump the topology version but must not reassign
        the Tabs entries -- a tab-strip update on every layer edit in every
        session. Grid-level changes still reassign them."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count

        events: list = []
        plot_grid_tabs.tabs.param.watch(events.append, 'objects')

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)
        assert events == []

        plot_orchestrator.add_grid(title='G2', nrows=1, ncols=1)
        _tick(plot_grid_tabs)
        assert events

    def test_reconfigure_vanished_layer_shows_error_not_modal(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A gear click racing a removal in another session (poll window) must
        not raise; no modal opens (an error notification is shown instead)."""
        from uuid import uuid4

        from ess.livedata.dashboard.plot_data_service import LayerId

        plot_grid_tabs._on_reconfigure_layer(LayerId(uuid4()))

        assert plot_grid_tabs._current_modal is None

    def test_empty_cell_click_racing_cross_session_add_opens_no_modal(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """A cell added by another session occupies topology before this
        session's poll inserts its widget; the still-rendered empty cell must
        swallow the two-click gesture instead of opening the wizard on a
        region that cannot be filled (#1219)."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _tick(plot_grid_tabs)
        _add_static_cell(plot_orchestrator, grid_id, _GEO)

        plot_grid = plot_grid_tabs._grid_widgets[grid_id]
        button = plot_grid.panel[0, 0][0]
        button.param.trigger('clicks')
        button.param.trigger('clicks')

        assert plot_grid_tabs._current_modal is None

    def test_add_plot_on_occupied_position_shows_error_not_raise(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Completing the wizard for a position topology already holds must
        show an error, not raise. Occupancy now comes from topology, so the
        grid does not offer such a region; what survives is two sessions in the
        wizard on the same free region at once (#1219)."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _add_static_cell(plot_orchestrator, grid_id, _GEO)

        plot_grid_tabs._add_plot(grid_id, _GEO, _static_plot_config())

        assert len(plot_orchestrator.peek_grid(grid_id).cells) == 1

    # Opening a Modal outside a served document warns; irrelevant here, since
    # what is under test is the poll gate the open/close toggles.
    @pytest.mark.filterwarnings('ignore:To use the Modal:UserWarning')
    def test_cell_properties_modal_suspends_grid_rendering(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """The cell-properties modal must pause the poll like the config modal.

        Its overlay hides the plots, so rendering behind it is wasted work on
        the session's event loop -- which is also what the click that opens the
        next modal has to queue behind (#1174).
        """
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        assert plot_grid_tabs._get_active_grid_id() == grid_id

        plot_grid_tabs._show_cell_properties_modal(cell_id, 'G', has_user_title=False)
        assert plot_grid_tabs._get_active_grid_id() is None

        # Every close path routes through the modal's ``open`` watcher, so
        # dismissing it must hand rendering back.
        plot_grid_tabs._current_modal.modal.open = False
        assert plot_grid_tabs._current_modal is None
        assert plot_grid_tabs._get_active_grid_id() == grid_id


class TestMaterializationWiring:
    """The pass feeds ``desired_cells`` the state its policy is written against.

    The policy itself — hidden-and-unwatched defers, a watched layer pre-warms
    (#1216) — is tested with plain data in ``cell_plan_test.py``. What only the
    real chain can show is that the session's view and *other* sessions' viewer
    tokens actually reach the decision.
    """

    def test_unviewed_hidden_cell_is_not_built(self, plot_orchestrator, plot_grid_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)

        _tick(plot_grid_tabs)

        assert cell_id not in plot_grid_tabs._cells

    def test_cell_viewed_by_another_session_is_built_while_hidden(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id

        token = ViewerToken()
        plot_data_service.set_active(layer_id, token, True)
        _tick(plot_grid_tabs)

        assert cell_id in plot_grid_tabs._cells


class TestRevealOrdering:
    """A revealed grid is populated before Panel materializes its models.

    ``dynamic=True`` builds the tab's Bokeh models from whatever the grid holds
    at the moment of the switch. A grid whose cells were deferred while hidden
    holds only ``PlotGrid``'s empty-cell placeholders, so building the cells
    after the switch materializes those placeholders, patches them away again,
    and shows the user "Click to add plot" over occupied positions in between.
    """

    def test_cells_are_built_before_the_tab_materializes(
        self, plot_orchestrator, plot_grid_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        assert cell_id not in plot_grid_tabs._cells

        # Panel materializes the tab on the ``objects`` trigger inside
        # ``_update_active``, so this records the grid's content at exactly the
        # point the models are built from it.
        built_when_materialized: list[bool] = []
        plot_grid_tabs.tabs.param.watch(
            lambda _: built_when_materialized.append(cell_id in plot_grid_tabs._cells),
            'objects',
        )

        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count

        assert built_when_materialized == [True]


class TestWakeGateContract:
    """Contract of ``_has_pending_work``, the gate registered with SessionUpdater.

    This class is the *only* guard on the gate: everywhere else the tests drive
    the pass unconditionally, so a source the pass renders but the gate misses
    fails here or nowhere. The contract has three parts:

    - quiescence — the gate goes quiet once a pass ran (a stuck-True gate makes
      every housekeeping tick pay the full hold+freeze pass in every session);
    - re-arming — every stamped input (topology, layer version, active grid,
      frame generation) and the wall-clock stall term arms it again;
    - the two deliberate holes — another session's viewer token and a plotter
      gaining cached state without a lifecycle transition are *not* stamped, so
      they wait for the periodic full pass. Asserted so that stamping them (or
      losing the rest) is a visible decision rather than a silent drift.
    """

    def test_gate_quiet_after_pass_and_rearms_per_source(
        self, plot_orchestrator, plot_grid_tabs
    ):
        from ess.livedata.dashboard.widgets.plot_grid_tabs import (
            _FRESHNESS_STALL_INTERVAL_S,
        )

        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

        # Topology change arms the gate; the pass clears it.
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _add_static_cell(plot_orchestrator, grid_id, _GEO)
        assert plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

        # A tab switch wakes synchronously (no document in tests), so the
        # flush must have passed through the gate; quiet again afterwards.
        plot_grid_tabs.tabs.active = 2
        assert plot_grid_tabs._last_active_grid_id == grid_id
        assert not plot_grid_tabs._has_pending_work()

        # Stall aging: with cells on the active grid and no data events, the
        # timer alone re-arms the gate; the pass resets it.
        plot_grid_tabs._last_freshness_update -= _FRESHNESS_STALL_INTERVAL_S
        assert plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

    def _quiescent_active_layer(self, plot_orchestrator, plot_grid_tabs):
        """Put a static layer on the active grid and drive the gate quiet."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = 2
        assert plot_grid_tabs._last_active_grid_id == grid_id
        assert not plot_grid_tabs._has_pending_work()
        return plot_orchestrator.get_cell(cell_id).layers[0].layer_id

    @staticmethod
    def _assert_only_layer_version_term_armed(plot_orchestrator, plot_grid_tabs):
        """Pin that the gate fired on the layer-version term, not by accident.

        Topology and frame generations are the other event-driven terms; if
        either moved too, the assertion on ``_has_pending_work`` would pass
        even with the layer-version term removed.
        """
        assert plot_orchestrator.topology_version() == (
            plot_grid_tabs._last_topology_version
        )
        assert (
            plot_grid_tabs._live_generations(plot_grid_tabs._last_active_grid_id)
            == plot_grid_tabs._last_generations
        )

    def test_job_stopped_rearms_gate(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """Stopping a workflow must arm the gate through the layer-version term.

        Unlike a restart, a stop produces no further frame, so the gate's
        frame-generation term can never cover it: without the layer-version
        term the plots keep their live rendering until the next unconditional
        full pass, i.e. up to _FULL_PASS_INTERVAL_S after the workflow stopped.
        """
        layer_id = self._quiescent_active_layer(plot_orchestrator, plot_grid_tabs)

        plot_data_service.job_stopped(layer_id)

        self._assert_only_layer_version_term_armed(plot_orchestrator, plot_grid_tabs)
        assert plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

    def test_plotter_swap_rearms_gate(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        plot_data_service,
        plotting_controller,
    ):
        """A plotter swap keeps the LayerId, so the cell signature is unchanged
        and only the layer-version term can arm the gate."""
        from ess.livedata.dashboard.static_plots import LinesCoordinates, VLinesParams

        layer_id = self._quiescent_active_layer(plot_orchestrator, plot_grid_tabs)
        plotter = plotting_controller.create_plotter(
            'vlines', params=VLinesParams(geometry=LinesCoordinates(positions='30'))
        )

        plot_data_service.job_started(layer_id, plotter)

        self._assert_only_layer_version_term_armed(plot_orchestrator, plot_grid_tabs)
        assert plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

    def test_new_frame_rearms_gate(
        self,
        plot_grid_tabs,
        plot_orchestrator,
        plot_data_service,
        data_service,
        workflow_id,
        flushed_layer,
    ):
        """A data frame on the visible grid arms the gate through the
        generation term alone: the layer is already READY, so no lifecycle
        transition accompanies the frame and no other term moves."""
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()

        assert plot_orchestrator.topology_version() == (
            plot_grid_tabs._last_topology_version
        )
        assert plot_data_service.version == plot_grid_tabs._last_layer_version
        assert plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

    def test_foreign_viewer_token_does_not_rearm_gate(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """Documented hole: ``has_viewers`` is not stamped, so a watcher
        appearing in another session waits for the periodic full pass. The
        pre-warm build it enables is not lost, only delayed."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        _tick(plot_grid_tabs)
        assert not plot_grid_tabs._has_pending_work()

        # Held in a local: the token is released when it is collected.
        token = ViewerToken()
        plot_data_service.set_active(layer_id, token, True)

        assert not plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert cell_id in plot_grid_tabs._cells

    def test_computed_plot_without_transition_does_not_rearm_gate(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """Documented hole: a plotter gaining cached state bumps no version, so
        ``has_plot`` flipping arms nothing. In practice the pass that computes
        the plot is also the one that renders it."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        plotter = FakePlotter()
        cell_id = _inject_plotter_cell(
            plot_orchestrator, plot_data_service, grid_id, plotter
        )
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        placeholder = plot_grid_tabs._cells[cell_id]
        assert not placeholder.has_plot
        assert not plot_grid_tabs._has_pending_work()

        plotter.compute(hv.Curve([1, 2, 3]))

        assert not plot_grid_tabs._has_pending_work()
        _tick(plot_grid_tabs)
        assert plot_grid_tabs._cells[cell_id].has_plot

    def test_stall_term_quiet_with_no_cells_on_active_grid(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """An elapsed stall interval alone must not arm the gate on a grid with
        no built cells: there is no pill to age, so waking every session's
        empty tab on the stall cadence would be pure overhead."""
        from ess.livedata.dashboard.widgets.plot_grid_tabs import (
            _FRESHNESS_STALL_INTERVAL_S,
        )

        plot_orchestrator.add_grid(title='Empty', nrows=2, ncols=2)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = 2
        assert not plot_grid_tabs._has_pending_work()

        plot_grid_tabs._last_freshness_update -= _FRESHNESS_STALL_INTERVAL_S

        assert not plot_grid_tabs._has_pending_work()


class TestDisposeSeversPipeSubscribers:
    """#1224: a rebuilt or removed cell's rendered plot must unsubscribe from
    the layer pipes. GridSpec slot replacement does not run Panel's pane
    cleanup, so a leaked subscriber renders the layer once more on every pipe
    update, for the rest of the session."""

    @staticmethod
    def _add_dynamic_layer_cell(plot_grid_tabs, plot_data_service):
        """Register a one-layer dynamic cell with live session components."""
        from uuid import uuid4

        from ess.livedata.dashboard.data_roles import PRIMARY
        from ess.livedata.dashboard.plot_data_service import LayerId
        from ess.livedata.dashboard.plot_orchestrator import (
            DataSourceConfig,
            Layer,
            PlotCell,
            PlotConfig,
        )
        from ess.livedata.dashboard.plot_params import TimeWindowParams
        from ess.livedata.dashboard.session_layer import SessionLayer

        wf = WorkflowId(instrument='test', name='wf', version=1)
        config = PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=wf, source_names=['s1'], view_name='result'
                )
            },
            plot_name='lines',
            params=TimeWindowParams(),
        )
        layer = Layer(layer_id=LayerId(uuid4()), config=config)
        cell = PlotCell(
            geometry=_GEO,
            layers=[layer],
        )
        plotter = FakePlotter(presenter_cls=CurvePresenter)
        plotter.compute(hv.Curve([1, 2, 3]))
        plot_data_service.job_started(layer.layer_id, plotter)
        plot_data_service.data_arrived(layer.layer_id)
        state = plot_data_service.get(layer.layer_id)
        session_layer = SessionLayer(layer_id=layer.layer_id)
        session_layer.ensure_components(state)
        plot_grid_tabs._session_layers[layer.layer_id] = session_layer
        return cell, session_layer.components.pipe

    def test_dispose_unsubscribes_rendered_plot(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        from uuid import uuid4

        cell, pipe = self._add_dynamic_layer_cell(plot_grid_tabs, plot_data_service)
        baseline = len(pipe.subscribers)
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        widget = plot_grid_tabs._build_cell(CellId(uuid4()), cell, grid_id)
        widget.view.get_root()
        assert len(pipe.subscribers) > baseline

        widget.dispose()

        assert len(pipe.subscribers) == baseline

    def test_rebuild_while_rendered_does_not_accumulate_subscribers(
        self, plot_grid_tabs, plot_data_service, plot_orchestrator
    ):
        from uuid import uuid4

        cell, pipe = self._add_dynamic_layer_cell(plot_grid_tabs, plot_data_service)
        cell_id = CellId(uuid4())
        grid_id = plot_orchestrator.add_grid(title='Test', nrows=1, ncols=1)
        first = plot_grid_tabs._build_cell(cell_id, cell, grid_id)
        first.view.get_root()
        settled = len(pipe.subscribers)

        second = plot_grid_tabs._build_cell(cell_id, cell, grid_id)
        second.view.get_root()

        assert len(pipe.subscribers) == settled

    # -- Poll-driven variants: the tests above drive _build_cell directly;
    # these route through _poll_for_plot_updates, covering the sweep's and the
    # reconcile's own dispose ordering.

    @staticmethod
    def _revealed_workflow_cell(
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
        *,
        second_view: str | None = None,
    ) -> CellId:
        """Build (via the poll) an active-grid workflow cell with computed data."""
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_workflow_cell(plot_orchestrator, grid_id, _GEO, workflow_id)
        if second_view is not None:
            plot_orchestrator.add_layer(
                cell_id, _workflow_plot_config(workflow_id, view=second_view)
            )
            _publish_layer_data(data_service, workflow_id, view=second_view)
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        # The reveal's 0->1 activation computes the layers, so the build
        # creates real session components (and their pipes).
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        assert plot_grid_tabs._cells[cell_id].has_plot
        return cell_id

    def _layer_pipes(self, plot_orchestrator, plot_grid_tabs, cell_id: CellId):
        return [
            plot_grid_tabs._session_layers[layer.layer_id].components.pipe
            for layer in plot_orchestrator.get_cell(cell_id).layers
        ]

    def test_title_change_rebuild_via_poll_keeps_subscriber_count_flat(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        cell_id = self._revealed_workflow_cell(
            plot_orchestrator,
            plot_grid_tabs,
            job_orchestrator,
            data_service,
            workflow_id,
        )
        (pipe,) = self._layer_pipes(plot_orchestrator, plot_grid_tabs, cell_id)
        plot_grid_tabs._cells[cell_id].view.get_root()
        settled = len(pipe.subscribers)

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)
        plot_grid_tabs._cells[cell_id].view.get_root()

        assert len(pipe.subscribers) == settled

    def test_rebuild_leaves_the_session_dynamicmap_unwrapped(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        """A cell composes over the session's DynamicMap without modifying it.

        ``DynamicMap.opts`` wraps in place by default, so each rebuild would
        stack one more operation on the long-lived session DynamicMap. A
        kdim-carrying DynamicMap (the slicer) fails from the second wrap on.
        """
        cell_id = self._revealed_workflow_cell(
            plot_orchestrator,
            plot_grid_tabs,
            job_orchestrator,
            data_service,
            workflow_id,
        )
        (layer,) = plot_orchestrator.get_cell(cell_id).layers
        dmap = plot_grid_tabs._session_layers[layer.layer_id].components.dmap

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)

        assert dmap.callback.inputs == []

    def test_cell_removal_via_sweep_severs_subscribers(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        cell_id = self._revealed_workflow_cell(
            plot_orchestrator,
            plot_grid_tabs,
            job_orchestrator,
            data_service,
            workflow_id,
        )
        (pipe,) = self._layer_pipes(plot_orchestrator, plot_grid_tabs, cell_id)
        baseline = len(pipe.subscribers)
        plot_grid_tabs._cells[cell_id].view.get_root()
        assert len(pipe.subscribers) > baseline

        plot_orchestrator.remove_cell(cell_id)
        _tick(plot_grid_tabs)

        assert cell_id not in plot_grid_tabs._cells
        assert len(pipe.subscribers) == baseline

    def test_two_layer_rebuild_via_poll_keeps_both_pipes_flat(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        cell_id = self._revealed_workflow_cell(
            plot_orchestrator,
            plot_grid_tabs,
            job_orchestrator,
            data_service,
            workflow_id,
            second_view='result2',
        )
        pipes = self._layer_pipes(plot_orchestrator, plot_grid_tabs, cell_id)
        assert len(pipes) == 2
        plot_grid_tabs._cells[cell_id].view.get_root()
        settled = [len(pipe.subscribers) for pipe in pipes]

        plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)
        plot_grid_tabs._cells[cell_id].view.get_root()

        assert [len(pipe.subscribers) for pipe in pipes] == settled


@pytest.fixture
def deferred_tick_tabs(
    plot_orchestrator,
    workflow_registry,
    plotting_controller,
    workflow_status_widget,
    plot_data_service,
):
    """PlotGridTabs whose requested ticks are deferred, as with a real document.

    The default fixture's updater has no document, so the full tick a tab
    switch requests runs synchronously inside the ``active`` assignment,
    closing the window between the reveal prebuild and the next tick. A fake
    document captures the scheduled tick instead, so tests can observe what
    the prebuild pass alone did and did not do.
    """
    updater = SessionUpdater(
        session_id=SessionId('deferred-session'),
        session_registry=SessionRegistry(),
        notification_queue=NotificationQueue(),
        document=_FakeDocument(),
    )
    return PlotGridTabs(
        plot_orchestrator=plot_orchestrator,
        workflow_registry=workflow_registry,
        plotting_controller=plotting_controller,
        workflow_status_widget=workflow_status_widget,
        plot_data_service=plot_data_service,
        session_updater=updater,
    )


class TestFlushGating:
    """The data push (``update_pipe``) is gated on a committed frame or a tab
    switch; presenter dirty flags alone must not trigger it, so a burst's
    layers repaint in one frame instead of staggered across poll ticks."""

    def test_unchanged_generation_skips_update_pipe(
        self, plot_grid_tabs, plot_data_service, flushed_layer
    ):
        layer_id, presenter = flushed_layer

        # Dirty presenter without a frame commit: exactly what a compute does,
        # minus the frame clock.
        plot_data_service.get(layer_id).plotter.mark_presenters_dirty()
        _tick(plot_grid_tabs)

        assert presenter.has_pending_update()

    def test_tab_switch_flushes_without_generation_change(
        self, plot_grid_tabs, plot_data_service, flushed_layer
    ):
        layer_id, presenter = flushed_layer
        plot_data_service.get(layer_id).plotter.mark_presenters_dirty()

        # Away: the hidden grid's pending update is kept, not dropped.
        plot_grid_tabs.tabs.active = 0
        assert presenter.has_pending_update()

        # Back: the switch flushes the cached state with no new frame involved.
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        assert not presenter.has_pending_update()

    def test_tab_switch_flush_does_not_suppress_next_frame(
        self,
        plot_grid_tabs,
        plot_data_service,
        plot_orchestrator,
        data_service,
        workflow_id,
        flushed_layer,
    ):
        layer_id, presenter = flushed_layer
        plot_data_service.get(layer_id).plotter.mark_presenters_dirty()
        plot_grid_tabs.tabs.active = 0
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        assert not presenter.has_pending_update()

        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        assert presenter.has_pending_update()
        _tick(plot_grid_tabs)

        assert not presenter.has_pending_update()

    def test_one_burst_one_pass_flushes_all_layers(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_ids = [
            _add_workflow_cell(
                plot_orchestrator,
                grid_id,
                CellGeometry(row=0, col=col, row_span=1, col_span=1),
                workflow_id,
            )
            for col in (0, 1)
        ]
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        presenters = [
            plot_grid_tabs._session_layers[
                plot_orchestrator.get_cell(cell_id).layers[0].layer_id
            ].components.presenter
            for cell_id in cell_ids
        ]

        # Both layers subscribe to the same key: one publish is one burst,
        # flushed as one committed frame.
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        assert all(p.has_pending_update() for p in presenters)
        _tick(plot_grid_tabs)

        assert not any(p.has_pending_update() for p in presenters)


_X = (0.0, 1.0, 2.0)


class TestLayoutModeShapeChange:
    """A layout-mode layer keeps rendering when its items change (#1301).

    A DynamicMap returning ``hv.Layout`` accepts only frames with the item
    count and item types of the frame it was first rendered with, so a source
    whose data arrives after the cell was built must not freeze the cell.
    """

    @staticmethod
    def _config(workflow_id: WorkflowId):
        from ess.livedata.dashboard.data_roles import PRIMARY
        from ess.livedata.dashboard.plot_orchestrator import (
            DataSourceConfig,
            PlotConfig,
        )
        from ess.livedata.dashboard.plot_params import CombineMode, LayoutParams
        from ess.livedata.dashboard.plotter_registry import plotter_registry

        params = plotter_registry.get_spec('lines').params(
            layout=LayoutParams(combine_mode=CombineMode.layout)
        )
        return PlotConfig(
            data_sources={
                PRIMARY: DataSourceConfig(
                    workflow_id=workflow_id,
                    source_names=['a', 'b'],
                    view_name=_WORKFLOW_VIEW,
                )
            },
            plot_name='lines',
            params=params,
        )

    @staticmethod
    def _publish(
        data_service: DataService,
        workflow_id: WorkflowId,
        source_name: str,
        values: list[float],
        *,
        variances: list[float] | None = None,
    ) -> None:
        import scipp as sc

        from ess.livedata.config.workflow_spec import DataKey

        key = DataKey(
            workflow_id=workflow_id, source_name=source_name, output_name=_WORKFLOW_VIEW
        )
        data_service[key] = sc.DataArray(
            sc.array(dims=['x'], values=values, variances=variances),
            coords={'x': sc.array(dims=['x'], values=list(_X))},
        )

    @pytest.fixture
    def displayed_columns(
        self,
        plot_orchestrator,
        plot_grid_tabs,
        job_orchestrator,
        data_service,
        workflow_id,
    ):
        """Visible layout-mode cell rendered with source ``a`` only.

        Returns a callable giving the values of every column the session
        displays. A browser renders a cell widget once; a rebuilt widget is a
        new rendering, so each widget's root is created on first sight only.
        """
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = plot_orchestrator.add_cell(grid_id, _GEO)
        plot_orchestrator.add_layer(cell_id, self._config(workflow_id))
        self._publish(data_service, workflow_id, 'a', [1.0, 2.0, 3.0])
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        # Keyed by id, holding the widget so the id cannot be reused.
        roots = {}

        def displayed() -> set[tuple[float, ...]]:
            from bokeh.models import ColumnDataSource

            widget = plot_grid_tabs._cells[cell_id]
            if id(widget) not in roots:
                roots[id(widget)] = (widget, widget.view.get_root())
            root = roots[id(widget)][1]
            # Every rendered column, so the x coordinate is among them.
            return {
                tuple(float(v) for v in column)
                for source in root.select({'type': ColumnDataSource})
                for column in source.data.values()
                if len(column)
            }

        assert displayed() == {_X, (1.0, 2.0, 3.0)}
        return displayed

    def test_source_arriving_later_is_displayed(
        self,
        displayed_columns,
        plot_orchestrator,
        plot_grid_tabs,
        data_service,
        workflow_id,
    ):
        self._publish(data_service, workflow_id, 'b', [7.0, 8.0, 9.0])
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)

        assert displayed_columns() == {_X, (1.0, 2.0, 3.0), (7.0, 8.0, 9.0)}

    def test_updates_keep_arriving_after_the_change(
        self,
        displayed_columns,
        plot_orchestrator,
        plot_grid_tabs,
        data_service,
        workflow_id,
    ):
        self._publish(data_service, workflow_id, 'b', [7.0, 8.0, 9.0])
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)
        displayed_columns()  # the browser renders the rebuilt cell
        self._publish(data_service, workflow_id, 'a', [4.0, 5.0, 6.0])
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)

        assert displayed_columns() == {_X, (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)}

    def test_source_gaining_error_bars_is_displayed(
        self,
        displayed_columns,
        plot_orchestrator,
        plot_grid_tabs,
        data_service,
        workflow_id,
    ):
        self._publish(
            data_service, workflow_id, 'a', [4.0, 5.0, 6.0], variances=[1.0] * 3
        )
        plot_orchestrator.flush_frames()
        _tick(plot_grid_tabs)

        assert (4.0, 5.0, 6.0) in displayed_columns()


class TestGridUpdates:
    """A pass shows all its cell changes with one update of the rendered grid.

    Panel and Bokeh walk the whole document on every update of a grid, so one
    update per cell made a workflow restart take seconds.
    """

    @pytest.fixture
    def rendered(self, plot_orchestrator, plot_grid_tabs):
        """A shown 1x3 grid with two cells; returns ids and children updates."""
        grid_id = plot_orchestrator.add_grid(title='G', nrows=1, ncols=3)
        cell_ids = [
            _add_static_cell(
                plot_orchestrator,
                grid_id,
                CellGeometry(row=0, col=col, row_span=1, col_span=1),
            )
            for col in range(2)
        ]
        _tick(plot_grid_tabs)
        root = plot_grid_tabs.tabs.get_root(Document())
        _show_grid(plot_grid_tabs, grid_id)
        updates = []
        root.tabs[root.active].child.on_change(
            'children', lambda attr, old, new: updates.append(new)
        )
        return grid_id, cell_ids, updates

    def test_rebuilding_several_cells_updates_the_grid_once(
        self, plot_orchestrator, plot_grid_tabs, rendered
    ):
        _, cell_ids, updates = rendered

        for cell_id in cell_ids:
            plot_orchestrator.set_cell_title(cell_id, 'Renamed')
        _tick(plot_grid_tabs)

        assert len(updates) == 1
        assert len(updates[0]) == 3

    def test_adding_and_removing_cells_updates_the_grid_once(
        self, plot_orchestrator, plot_grid_tabs, rendered
    ):
        grid_id, cell_ids, updates = rendered

        plot_orchestrator.remove_cell(cell_ids[0])
        _add_static_cell(
            plot_orchestrator,
            grid_id,
            CellGeometry(row=0, col=2, row_span=1, col_span=1),
        )
        _tick(plot_grid_tabs)

        assert len(updates) == 1
        assert len(updates[0]) == 3

    def test_pass_without_cell_changes_leaves_the_grid_alone(
        self, plot_grid_tabs, rendered
    ):
        *_, updates = rendered

        _tick(plot_grid_tabs)

        assert updates == []


class TestOrphanSweep:
    """The poll's sweep of cells that vanished from topology."""

    def _revealed_static_cell(self, plot_orchestrator, plot_grid_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        _tick(plot_grid_tabs)
        plot_grid_tabs.tabs.active = plot_grid_tabs._static_tabs_count
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        return grid_id, cell_id, layer_id

    def test_removed_cell_releases_viewer_and_session_records(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """Removing a cell ends this session's viewer interest in its layer.

        Note the orchestrator's own cleanup (``PlotDataService.remove``)
        already dropped the viewers entry before any poll runs; the sweep
        then clears the session-layer record and disposes the widget.
        """
        _grid_id, cell_id, layer_id = self._revealed_static_cell(
            plot_orchestrator, plot_grid_tabs
        )
        assert plot_data_service.has_viewers(layer_id)

        plot_orchestrator.remove_cell(cell_id)
        # Dropped by remove_cell's cleanup, not the (yet-to-run) sweep.
        assert not plot_data_service.has_viewers(layer_id)
        _tick(plot_grid_tabs)

        assert not plot_data_service.has_viewers(layer_id)
        assert layer_id not in plot_grid_tabs._session_layers
        assert cell_id not in plot_grid_tabs._cells

    def test_sweep_deactivates_layer_that_left_topology(
        self, plot_orchestrator, plot_grid_tabs, plot_data_service
    ):
        """The sweep itself releases the session's token, not just its dicts.

        Removing the cell behind the orchestrator's back leaves the
        PlotDataService viewer entry intact, so what ends the interest here is
        the orphan sweep's ``activate_layer(..., False)``. No version moves,
        so the pass is driven directly.
        """
        grid_id, cell_id, layer_id = self._revealed_static_cell(
            plot_orchestrator, plot_grid_tabs
        )
        assert plot_data_service.has_viewers(layer_id)

        del plot_orchestrator.peek_grid(grid_id).cells[cell_id]
        assert plot_data_service.has_viewers(layer_id)
        plot_grid_tabs._poll_for_plot_updates()

        assert not plot_data_service.has_viewers(layer_id)
        assert layer_id not in plot_grid_tabs._session_layers
        assert cell_id not in plot_grid_tabs._cells

    def test_grid_removal_sweeps_and_disposes_cells(
        self, plot_orchestrator, plot_grid_tabs
    ):
        """Removing a whole grid sweeps its cells although their grid widget
        is already gone (the ``plot_grid is None`` branch)."""
        grid_id, cell_id, layer_id = self._revealed_static_cell(
            plot_orchestrator, plot_grid_tabs
        )

        plot_orchestrator.remove_grid(grid_id)
        _tick(plot_grid_tabs)

        assert cell_id not in plot_grid_tabs._cells
        assert grid_id not in plot_grid_tabs._grid_widgets
        assert layer_id not in plot_grid_tabs._session_layers
        assert len(plot_grid_tabs.tabs) == 2


class TestRevealPass:
    """Semantics of the pass run by ``_prebuild_revealed_grid``."""

    def test_reveal_defers_topology_reconcile_to_next_tick(
        self, plot_orchestrator, deferred_tick_tabs
    ):
        """The reveal pass must not touch the tab strip it runs inside of;
        leaving the topology version unrecorded hands the reconcile to the
        next tick."""
        plot_orchestrator.add_grid(title='First', nrows=2, ncols=2)
        _tick(deferred_tick_tabs)
        static = deferred_tick_tabs._static_tabs_count
        plot_orchestrator.add_grid(title='Second', nrows=2, ncols=2)

        deferred_tick_tabs.tabs.active = static

        assert 'Second' not in deferred_tick_tabs.tabs._names
        assert deferred_tick_tabs._has_pending_work()
        _tick(deferred_tick_tabs)
        assert 'Second' in deferred_tick_tabs.tabs._names

    def test_reveal_survives_a_cell_that_cannot_be_built(
        self, plot_orchestrator, plot_data_service, deferred_tick_tabs
    ):
        """A failing cell build must not abort the reveal, which would leave
        the tab blank for the rest of the session. The cell reports its own
        failure instead (see plot_grid_tabs_build_failure_test)."""
        plotter = _FlakyPresenterPlotter(cached_state=hv.Curve([1, 2, 3]))
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _inject_plotter_cell(
            plot_orchestrator, plot_data_service, grid_id, plotter
        )
        _tick(deferred_tick_tabs)
        assert cell_id not in deferred_tick_tabs._cells

        deferred_tick_tabs.tabs.active = deferred_tick_tabs._static_tabs_count

        assert cell_id in deferred_tick_tabs._cells
        assert not deferred_tick_tabs._cells[cell_id].has_plot


class _MidPassBumpPlotter(FakePlotter):
    """create_presenter bumps another layer's version once, mid-pass.

    Simulates the ingestion thread landing a lifecycle transition while the
    poll pass is between its version snapshot and its cell builds.
    """

    def __init__(self, service, victim_layer_id, **kwargs) -> None:
        super().__init__(**kwargs)
        self._service = service
        self._victim = victim_layer_id
        self._bumped = False

    def create_presenter(self, *, owner=None):
        if not self._bumped:
            self._bumped = True
            self._service.job_started(
                self._victim, FakePlotter(cached_state=hv.Curve([0]))
            )
        return super().create_presenter(owner=owner)


class TestLateVersionRecording:
    """The pass records the layer version it snapshotted at its start, so a
    bump landing mid-pass leaves the gate armed for a settling second pass."""

    def test_mid_pass_version_bump_is_not_absorbed(
        self, plot_orchestrator, plot_data_service, deferred_tick_tabs
    ):
        from uuid import uuid4

        from ess.livedata.dashboard.plot_data_service import LayerId

        victim_layer = LayerId(uuid4())
        plotter = _MidPassBumpPlotter(
            plot_data_service, victim_layer, cached_state=hv.Curve([1, 2, 3])
        )
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _inject_plotter_cell(
            plot_orchestrator, plot_data_service, grid_id, plotter
        )
        _tick(deferred_tick_tabs)

        # The reveal pass builds the cell; the bump lands during the build.
        deferred_tick_tabs.tabs.active = deferred_tick_tabs._static_tabs_count
        assert cell_id in deferred_tick_tabs._cells

        # Only the layer-version term is armed: topology and the active-grid
        # frame generation were recorded by the completed pass.
        assert plot_orchestrator.topology_version() == (
            deferred_tick_tabs._last_topology_version
        )
        assert (
            deferred_tick_tabs._live_generations(
                deferred_tick_tabs._last_active_grid_id
            )
            == deferred_tick_tabs._last_generations
        )
        assert plot_data_service.version != deferred_tick_tabs._last_layer_version
        assert deferred_tick_tabs._has_pending_work()

        _tick(deferred_tick_tabs)
        assert not deferred_tick_tabs._has_pending_work()


class TestPhoneLayout:
    """The phone layout previews all grids in one tab and opens one plot.

    Only the open plot is built and computed, and only while the tab is on
    screen, as for the cells of a visible grid tab.
    """

    @pytest.fixture
    def phone_tabs(
        self,
        plot_orchestrator,
        workflow_registry,
        plotting_controller,
        workflow_status_widget,
        plot_data_service,
        session_updater,
    ) -> PlotGridTabs:
        return PlotGridTabs(
            plot_orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            plotting_controller=plotting_controller,
            workflow_status_widget=workflow_status_widget,
            plot_data_service=plot_data_service,
            session_updater=session_updater,
            phone=True,
        )

    @staticmethod
    def _show_plots_tab(tabs: PlotGridTabs) -> None:
        tabs.tabs.active = tabs.tabs._names.index('Plots')

    @staticmethod
    def _shows(tabs: PlotGridTabs, cell_id: CellId) -> bool:
        view = tabs._cells[cell_id].view
        return any(obj is view for obj in tabs._plot_overview.panel.select())

    def test_grids_get_no_tabs(self, plot_orchestrator, phone_tabs):
        plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        _tick(phone_tabs)

        assert phone_tabs.tabs._names == ['Workflows', 'Manage Plots', 'Plots']

    def test_unopened_cell_is_not_built(self, plot_orchestrator, phone_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)

        assert cell_id not in phone_tabs._cells

    def test_opening_builds_and_shows_the_plot(
        self, plot_orchestrator, plot_data_service, phone_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)

        phone_tabs._grid_widgets[grid_id].tap(cell_id)
        _tick(phone_tabs)

        assert self._shows(phone_tabs, cell_id)
        assert layer_id in plot_data_service.viewed_layers()

    def test_opening_a_plot_closes_the_open_one(
        self, plot_orchestrator, plot_data_service, phone_tabs
    ):
        first_grid = plot_orchestrator.add_grid(title='A', nrows=2, ncols=2)
        second_grid = plot_orchestrator.add_grid(title='B', nrows=2, ncols=2)
        first = _add_static_cell(plot_orchestrator, first_grid, _GEO)
        second = _add_static_cell(plot_orchestrator, second_grid, _GEO)
        first_layer = plot_orchestrator.get_cell(first).layers[0].layer_id
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        phone_tabs._grid_widgets[first_grid].tap(first)
        _tick(phone_tabs)
        phone_tabs._plot_overview.close()

        phone_tabs._grid_widgets[second_grid].tap(second)
        _tick(phone_tabs)

        assert not self._shows(phone_tabs, first)
        assert self._shows(phone_tabs, second)
        assert first_layer not in plot_data_service.viewed_layers()

    def test_open_plot_sleeps_while_another_tab_is_shown(
        self, plot_orchestrator, plot_data_service, phone_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        phone_tabs._grid_widgets[grid_id].tap(cell_id)
        _tick(phone_tabs)

        phone_tabs.tabs.active = 0
        _tick(phone_tabs)

        assert layer_id not in plot_data_service.viewed_layers()

    def test_closing_releases_the_plot(
        self, plot_orchestrator, plot_data_service, phone_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        self._show_plots_tab(phone_tabs)
        section = phone_tabs._grid_widgets[grid_id]
        _tick(phone_tabs)
        section.tap(cell_id)
        _tick(phone_tabs)

        phone_tabs._plot_overview.close()
        _tick(phone_tabs)

        assert not self._shows(phone_tabs, cell_id)
        assert layer_id not in plot_data_service.viewed_layers()

    def test_removed_cell_leaves_the_list(self, plot_orchestrator, phone_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        section = phone_tabs._grid_widgets[grid_id]
        section.tap(cell_id)
        _tick(phone_tabs)

        plot_orchestrator.remove_cell(cell_id)
        _tick(phone_tabs)

        assert cell_id not in phone_tabs._cells
        assert phone_tabs._overview_shown_cells() == frozenset()

    def test_disabled_grid_is_not_listed_or_rendered(
        self, plot_orchestrator, plot_data_service, phone_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        layer_id = plot_orchestrator.get_cell(cell_id).layers[0].layer_id
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        section = phone_tabs._grid_widgets[grid_id]
        section.tap(cell_id)
        _tick(phone_tabs)

        plot_orchestrator.set_grid_enabled(grid_id, enabled=False)
        _tick(phone_tabs)

        assert section.panel not in phone_tabs._plot_overview.panel.objects
        assert layer_id not in plot_data_service.viewed_layers()

    def test_next_and_previous_step_through_plots_across_grids(
        self, plot_orchestrator, phone_tabs
    ):
        first_grid = plot_orchestrator.add_grid(title='A', nrows=1, ncols=2)
        second_grid = plot_orchestrator.add_grid(title='B', nrows=1, ncols=1)
        right = _add_static_cell(
            plot_orchestrator,
            first_grid,
            CellGeometry(row=0, col=1, row_span=1, col_span=1),
        )
        left = _add_static_cell(plot_orchestrator, first_grid, _GEO)
        other = _add_static_cell(plot_orchestrator, second_grid, _GEO)
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        overview = phone_tabs._plot_overview
        phone_tabs._grid_widgets[first_grid].tap(left)

        opened = []
        for _ in range(3):
            overview.step(1)
            opened.append(overview.open_cell)
        overview.step(-1)

        # Reading order within a grid, then on into the next grid; the last
        # plot has no next.
        assert opened == [
            (first_grid, right),
            (second_grid, other),
            (second_grid, other),
        ]
        assert overview.open_cell == (first_grid, right)

    def test_rotation_rebuilds_the_open_plot(self, plot_orchestrator, phone_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        phone_tabs._grid_widgets[grid_id].tap(cell_id)
        _tick(phone_tabs)
        before = phone_tabs._cells[cell_id]

        phone_tabs._orientation.portrait = not phone_tabs._orientation.portrait

        assert phone_tabs._cells[cell_id] is not before
        assert self._shows(phone_tabs, cell_id)

    def test_rotation_leaves_closed_plots_until_reopened(
        self, plot_orchestrator, phone_tabs
    ):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        closed = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        opened = _add_static_cell(
            plot_orchestrator,
            grid_id,
            CellGeometry(row=1, col=0, row_span=1, col_span=1),
        )
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        section = phone_tabs._grid_widgets[grid_id]
        section.tap(closed)
        _tick(phone_tabs)
        section.tap(opened)
        _tick(phone_tabs)
        closed_before = phone_tabs._cells[closed]

        phone_tabs._orientation.portrait = not phone_tabs._orientation.portrait

        assert phone_tabs._cells[closed] is closed_before
        section.tap(closed)
        _tick(phone_tabs)
        assert phone_tabs._cells[closed] is not closed_before
        assert self._shows(phone_tabs, closed)

    def test_open_plot_keeps_its_toolbar_when_toolbars_are_hidden(
        self,
        plot_orchestrator,
        job_orchestrator,
        data_service,
        workflow_id,
        phone_tabs,
    ):
        """A touch screen has no right-click menu to reach the tools from."""
        from bokeh.models import Plot

        phone_tabs.figure_toolbar_toggle.value = False
        job_orchestrator.commit_workflow(workflow_id)
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_workflow_cell(plot_orchestrator, grid_id, _GEO, workflow_id)
        _publish_layer_data(data_service, workflow_id)
        plot_orchestrator.flush_frames()
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        phone_tabs._grid_widgets[grid_id].tap(cell_id)
        _tick(phone_tabs)

        root = phone_tabs._cells[cell_id].view.get_root()
        (figure,) = root.select({'type': Plot})
        assert figure.toolbar_location is not None

    def test_desktop_session_has_no_phone_widgets(self, plot_grid_tabs):
        assert plot_grid_tabs._plot_overview is None
        assert plot_grid_tabs._orientation is None
        assert not plot_grid_tabs.panel.select(ReloadButton)

    def test_phone_session_can_reload_the_page(self, phone_tabs):
        assert len(phone_tabs.panel.select(ReloadButton)) == 1

    def test_open_plot_offers_no_popout(self, plot_orchestrator, phone_tabs):
        grid_id = plot_orchestrator.add_grid(title='G', nrows=2, ncols=2)
        cell_id = _add_static_cell(plot_orchestrator, grid_id, _GEO)
        self._show_plots_tab(phone_tabs)
        _tick(phone_tabs)
        phone_tabs._grid_widgets[grid_id].tap(cell_id)
        _tick(phone_tabs)

        classes = {
            css_class
            for obj in phone_tabs._cells[cell_id].view.select(pn.widgets.Button)
            for css_class in obj.css_classes
        }
        assert 'lt-tool-pencil' in classes
        assert 'lt-tool-arrows-maximize' not in classes
