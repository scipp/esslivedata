# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
PlotGridTabs - Tabbed interface for managing multiple plot grids.

Provides a Panel Tabs widget that displays multiple PlotGrid instances,
kept in sync with PlotOrchestrator by polling its topology version on each
session's own periodic tick (see ``PlotOrchestrator`` "Threading").

Framework-trap invariants
-------------------------
Each item below encodes a measured Panel/Bokeh failure mode. They are easy to
drop in a refactor and hard or impossible to cover with unit tests, so any
change to this module must re-check the list; the inline ``IMPORTANT:``
comments at the enforcement sites carry the details.

- **Lazy tabs**: ``dynamic=True`` on the Tabs widget is what keeps tabs that
  were never shown from materializing Bokeh models; without it any content
  change freezes the UI for seconds (enforced in ``__init__``). The static tabs
  and the last grid stay in the document while hidden, so going to Workflows
  and back does not rebuild the grid in the browser; two grids never do
  (``_BatchedTabs``). Two rules follow: content must not be updated while
  hidden, and markup rewritten periodically on a static tab must use
  ``LiveMarkup``, because the layout pass that a ``pn.pane.HTML`` write causes
  covers the hidden grid too.
- **Batching**: every update touching more than one widget runs inside
  ``batched_update()`` / ``pn.io.hold()`` — the poll pass via
  ``SessionUpdater``, tab switches via ``_BatchedTabs``, tab rebuilds via
  ``_reconcile_grid_tabs``. Neither covers the walk over the whole document
  that Panel does per update of a ``GridSpec``; the pass therefore collects its
  cell changes into one update per grid (``_batched_grids``).
- **Tabs assigned, never popped**: a topology change assigns all grid tabs in
  one ``objects`` update, so a grid that stays keeps its Bokeh models. Popping
  and re-appending makes Panel clean up every grid, which then rebuilds all
  its figures on its next reveal (~50 ms per layer), and severs the pop-out
  of any of its cells, which never renders again (see ``plot_popout``,
  holoviews#6988). A reused tab also keeps the title it was built with, so
  changing a grid's title in place would need a new tab. Panel materializes
  the tab at ``active`` while it processes ``objects``, before the reveal
  hook can run. So an index that keeps the same grid shown is assigned in
  one batch with ``objects`` (assigned afterwards, it builds whichever grid
  shifted into the old position); an index that reveals a different grid --
  the created grid a local creation focuses, or the one taking over from a
  grid that lost its tab -- is a plain switch afterwards, with no tab active
  during the assignment (see "Reveal ordering"; enforced in
  ``_reconcile_grid_tabs`` and ``_reconcile_topology``).
- **Modal container parenting**: the modal container is created once, lives
  at the top level wrapping the Tabs (never per tab — Panel components have
  one parent), and the outer Column is created once in ``__init__`` so the
  container's parent is stable across ``panel`` accesses.
- **Reveal ordering**: a revealed tab's cells are built *before* Panel
  materializes the tab's models (``_BatchedTabs.on_activate`` →
  ``_prebuild_revealed_grid``); building after costs a throwaway round of
  placeholder models and repaints.
- **Disposal ordering and completeness**: ``CellWidget.dispose()`` must
  break the Bokeh toolbar reference cycles and sever the rendered plots'
  pipe subscriptions, and must run *before* the replacement widget renders —
  holoviews severs all weak plot-refresh subscribers on the touched streams,
  so ordering carries the correctness (#1224, enforced in ``_build_cell``).
- **Wake-before-load guard**: ``SessionUpdater`` defers wake registration
  until the browser session is loaded; ticking earlier touches a document
  with no websocket.
- **Markup-pane reveal**: markup panes built after page load stay invisible
  without the ``LivedataDesign`` stylesheet-latch override (#1154,
  ``dashboard/design.py``); this module's freshness pills and time labels
  rely on it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import NamedTuple

import panel as pn
import param
import structlog
from bokeh.models import Spacer

from ess.livedata.config.workflow_spec import WorkflowId, WorkflowSpec

from ..batched_update import batched_update
from ..cell_plan import SessionView, cell_build_inputs, desired_cells
from ..notifications import show_error
from ..plot_data_service import PlotDataService
from ..plot_orchestrator import (
    CellGeometry,
    CellId,
    GridId,
    LayerId,
    PlotCell,
    PlotConfig,
    PlotGridConfig,
    PlotOrchestrator,
)
from ..plots import TimeBounds
from ..session_layer import SessionLayer
from ..session_updater import SessionUpdater
from ..theme import DEFAULT_THEME, Theme
from .cell import CellDeps, CellWidget
from .cell_properties_modal import CellPropertiesModal
from .icons import get_icon_data_uri
from .modal_escape_closer import ModalEscapeCloser
from .orientation_reporter import OrientationReporter
from .plot_config_modal import PlotConfigModal
from .plot_grid import PlotGrid
from .plot_grid_manager import PlotGridManager
from .plot_overview import PlotOverview, PlotOverviewSection
from .plot_popout import PlotPopoutManager
from .plot_widgets import derive_cell_title
from .reload_button import ReloadButton
from .styles import PhoneLayout

logger = structlog.get_logger(__name__)

# Cadence for advancing the freshness pill while no new data arrives. Between
# data frames the pill only ages a stalled stream, which carries no new
# information, so we refresh it at most this often rather than every poll tick.
# Kept comfortably above the backend's ~1 s publish cadence so that for a
# healthy stream each data flush resets the timer before it fires: the stall
# path then never triggers and the pill updates once per frame, avoiding a
# beat between the flush and the timer that would double-update the age.
_FRESHNESS_STALL_INTERVAL_S = 2.0


class _PassStamps(NamedTuple):
    """Versioned inputs of one reconcile pass, compared for equality only.

    Read as one value at gate time (:meth:`PlotGridTabs._input_stamps`) and
    recorded field-by-field as the pass completes each concern; named fields
    keep the two sites from pairing values positionally.
    """

    topology_version: int | None
    layer_version: int
    active_grid_id: GridId | None
    generations: Mapping[GridId | None, int]


# Phone layout: the static tabs show only their icon, and there are no grid
# tabs (see ``plot_overview``), so the strip is a narrow rail of icon buttons. The
# label text is hidden with a zero font size, so the icon is sized in pixels
# rather than in ``em``. Sized for a fingertip. The padding around the tab
# content is reduced too, since a phone has no width to spare; the selector is
# the one the theme pads the content with (``theme.py``). The tab rules name the
# strip side for the same reason: the theme's tab rules do, and would outrank
# them otherwise.
_PHONE_TAB_CSS = f"""
    :host(.bk-left) > :not(.bk-header):not(style):not(link) {{
        padding: {PhoneLayout.TAB_CONTENT_PADDING}px !important;
    }}
    :host(.bk-left) .bk-header .bk-tab,
    :host(.bk-above) .bk-header .bk-tab {{
        font-size: 0 !important;
        min-width: 0 !important;
        padding: {PhoneLayout.TAB_PADDING}px 10px !important;
    }}
    .bk-header .bk-tab::before {{
        width: {PhoneLayout.TAB_ICON}px !important;
        height: {PhoneLayout.TAB_ICON}px !important;
        margin-right: 0 !important;
    }}
"""


def _phone_reload_button(theme: Theme) -> ReloadButton:
    """Reload button for the phone layout, in the empty end of the tab strip.

    Sized and placed like one more tab (see ``_PHONE_TAB_CSS`` and the theme's
    tab strip CSS): in a left rail below the last tab, in a strip along the
    top after it, at the right edge. Only the icon is drawn, on the strip's own
    background, so it does not read as a tab.
    """
    inset = f'{theme.strip_inset}px'
    if theme.tabs_location == 'left':
        corner = {'left': inset, 'bottom': inset}
    else:
        corner = {'right': inset, 'top': f'{PhoneLayout.TOP_BAND}px'}
    return ReloadButton(
        width=PhoneLayout.TAB_SIZE,
        height=PhoneLayout.TAB_SIZE,
        sizing_mode='fixed',
        styles={'position': 'fixed', **corner},
        stylesheets=[f'button {{ color: {theme.strip_icon_color}; }}'],
    )


def _tab_stylesheet(icons: Sequence[str], theme: Theme) -> str:
    """CSS distinguishing the fixed leading tabs from the plot-grid tabs.

    Bokeh renders a tab label as plain text, so an icon cannot be part of the
    title; it is painted on a ``::before`` pseudo-element selected by tab
    position (the static tabs are always the first ones). ``mask-image`` rather
    than ``background-image`` makes the icon take the tab's ``currentColor``, so
    it follows the label through the active/inactive color change for free.

    Parameters
    ----------
    icons:
        Icon name per static tab, in tab order.
    theme:
        Supplies the strip palette, which depends on where the strip sits.
    """
    masks = '\n'.join(
        f"""
        .bk-tab:nth-child({position})::before {{
            mask-image: url("{uri}");
            -webkit-mask-image: url("{uri}");
        }}"""
        for position, uri in enumerate(
            (get_icon_data_uri(icon, color=None) for icon in icons), start=1
        )
    )
    return f"""
        .bk-tab:nth-child(-n+{len(icons)}) {{
            font-weight: bold;
        }}
        .bk-tab:nth-child(-n+{len(icons)})::before {{
            content: '';
            display: inline-block;
            width: 1.15em;
            height: 1.15em;
            margin-right: 0.4em;
            vertical-align: -0.22em;
            background-color: currentColor;
            mask-size: contain;
            mask-repeat: no-repeat;
            mask-position: center;
            -webkit-mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            -webkit-mask-position: center;
        }}
        {masks}
        {theme.tab_strip_css}
        """


#: URL query parameter naming the active tab by its title.
TAB_QUERY_PARAM = 'tab'

_TAB_URL_JS = f"""
const tab = cb_obj.tabs[cb_obj.active];
if (tab !== undefined) {{
  const url = new URL(window.location.href);
  url.searchParams.set('{TAB_QUERY_PARAM}', tab.title);
  window.history.replaceState(window.history.state, '', url);
}}
"""


class _BatchedTabs(pn.Tabs):
    """Tabs that batch each switch, and keep the last grid in the page.

    With ``dynamic=True``, Panel takes a tab out of the document when it is
    hidden, so the browser discards all its views and builds and lays them out
    again on the next reveal: ~0.5 s for a grid of plots. Panel does keep the
    tab's models on the server, so here these tabs stay in the document, once
    they were shown:

    - The first ``n_light`` tabs, which hold no grid of plots. At most, the phone's
      Plots tab holds one plot.
    - The grid shown last, for as long as one of the light tabs is shown.

    There are never two grids in the document. BokehJS lays out the whole page,
    hidden tabs included, whenever a tab enters or leaves the document or a cell
    is rebuilt. With one hidden grid, opening another took twice as long as
    without, and with two hidden grids four times. Hiding them with CSS
    (``display: none``, ``content-visibility: hidden``) does not avoid that.

    With ``dynamic=True``, switching tabs triggers a synchronous cascade
    (``_update_active`` → ``param.trigger('objects')`` → nested
    ``_apply_update`` calls) that independently serializes PATCH-DOC
    messages and recomputes the Bokeh model graph for each step.

    Wrapping the cascade in :func:`batched_update` collapses N
    dispatches/recomputes into 1 each.

    See https://github.com/holoviz/panel/issues/8461.

    ``on_activate`` is the hook for populating the tab about to be revealed. It
    runs *before* the cascade, which is the only point where a change to the
    tab's content still lands in the same materialization: Panel registers
    ``_update_active`` in its own constructor, so any ``active`` watcher added
    afterwards necessarily runs once the models already exist and can only
    patch them a second time.
    """

    # Declared so param treats the assignment as a known attribute rather than
    # warning about setting a non-parameter on a Parameterized.
    on_activate: Callable[[], None] | None = None

    #: Number of leading tabs that hold no grid of plots.
    n_light: int = 0

    def _get_objects(self, model, old_objects, doc, root, comm=None):
        panels = self._panels[root.ref['id']]
        in_document = {
            key: panel
            for key, panel in panels.items()
            if not isinstance(panel.child, Spacer)
        }
        new_models, old_models = super()._get_objects(
            model, old_objects, doc, root, comm
        )
        n_kept = len(self) if self.active < self.n_light else self.n_light
        for i, tab in enumerate(self.objects[:n_kept]):
            panel = in_document.get(id(tab))
            if i == self.active or panel is None:
                continue
            # Panel has just replaced it by a placeholder; undo that.
            panels[id(tab)] = new_models[i] = panel
            old_models.append(panel.child)
        return new_models, old_models

    def _update_active(self, *events) -> None:
        with batched_update():
            if self.on_activate is not None and any(
                event.name == 'dynamic' or (self.dynamic and event.name == 'active')
                for event in events
            ):
                self.on_activate()
            super()._update_active(*events)


class PlotGridTabs:
    """
    Tabbed widget for managing multiple plot grids.

    Displays static tabs for Workflows and Manage Plots,
    followed by one tab per plot grid.
    Each instance polls the orchestrator's topology version on its own periodic
    tick and reconciles tabs and cells independently, so cross-session changes
    are picked up under this session's document lock rather than pushed.

    Parameters
    ----------
    plot_orchestrator
        The orchestrator managing plot grid configurations. Templates are
        retrieved from the orchestrator via get_available_templates().
    workflow_registry
        Registry of available workflows and their specifications.
    plotting_controller
        Controller for determining available plotters from workflow specs.
    workflow_status_widget
        Widget for displaying workflow status and controls.
    system_status_widget
        Optional widget for displaying system status (sessions and backend workers).
    plot_data_service
        Shared service for plot data with version tracking.
    session_updater
        This session's updater for periodic callbacks.
    theme
        Shell appearance, determining where the tab strip sits and how it is
        colored.
    phone
        Use the phone layout: icon-only tabs, and a single "Plots" tab
        previewing all grids, from which one cell at a time is opened, in place
        of one tab per grid (see ``plot_overview``).
    figure_toolbars
        Initial state of :attr:`figure_toolbar_toggle`.
    initial_tab
        Title of the tab to open, from the ``tab`` URL query parameter that
        this widget keeps in sync with the active tab. Grid titles need not be
        unique; the first match wins. An unknown title opens the default tab.
        The URL is rewritten only when the active tab index changes, so it
        keeps the old title if the active grid is renamed from another session.
    """

    def __init__(
        self,
        plot_orchestrator: PlotOrchestrator,
        workflow_registry: Mapping[WorkflowId, WorkflowSpec],
        plotting_controller,
        workflow_status_widget,
        system_status_widget=None,
        *,
        plot_data_service: PlotDataService,
        session_updater: SessionUpdater,
        theme: Theme = DEFAULT_THEME,
        phone: bool = False,
        figure_toolbars: bool = True,
        initial_tab: str | None = None,
    ) -> None:
        self._orchestrator = plot_orchestrator
        self._workflow_registry = dict(workflow_registry)
        self._plotting_controller = plotting_controller
        self._plot_data_service = plot_data_service

        # Track grid widgets (insertion order determines tab position). In the
        # phone layout a grid is a section of the Plots tab's overview instead.
        self._grid_widgets: dict[GridId, PlotGrid | PlotOverviewSection] = {}
        # Phone layout only: the Plots tab, and the cells it showed at the
        # last completed pass. Opening or closing a plot changes what is
        # visible without moving shared state, like a tab switch.
        self._plot_overview = (
            PlotOverview(
                title_of=self._cell_title,
                on_open_changed=lambda: self._session_updater.request_tick(full=True),
            )
            if phone
            else None
        )
        self._last_overview_shown: frozenset[CellId] = frozenset()

        # Per-session layer state: version tracking and optional render
        # components. Owned by the poll loop; read by CellWidgets when composing
        # plots (shared via CellDeps).
        self._session_layers: dict[LayerId, SessionLayer] = {}

        # Per-session cell widgets, keyed by CellId — the applied state the
        # differ compares plans against. Each widget owns its titlebar,
        # per-layer toolbars, content, autoscale controller, and the panes
        # updated in place by the poll loop (freshness pill, layer time
        # labels), and records the grid it lives in and the build inputs it
        # was constructed from. Rebuilt when the current inputs differ;
        # disposed when the cell leaves the topology.
        self._cells: dict[CellId, CellWidget] = {}

        # Topology-version stamp gating the tab reconcile.
        self._last_topology_version: int | None = None
        # Tab-level fingerprint of the topology (grid ids and enabled, in
        # order; a grid's title changes only with its id, see
        # ``replace_grid``). Cell/layer changes bump the topology version too,
        # but must not reassign the Tabs entries (a tab-strip update for
        # nothing); the reassignment runs only when this changes.
        self._tab_composition: tuple[tuple[GridId, bool], ...] | None = None
        # Set by the local grid-creation callback; the creating session's next
        # poll focuses this grid's tab. Never shared across sessions.
        self._pending_focus_grid_id: GridId | None = None

        # Gate state for coalescing plot-data flushes (see _poll_for_plot_updates).
        # The data push runs only when a new data-burst frame is ready or the
        # visible tab changed. Keyed by grid, because this session may render
        # more than one at a time: the visible grid, plus the grid of every
        # cell held live by a pop-out window. Empty forces a flush on the
        # first poll.
        self._last_generations: dict[GridId | None, int] = {}
        self._last_active_grid_id: GridId | None = None
        # Aggregate PlotDataService version observed by the last completed poll
        # pass. Per-layer lifecycle changes (plotter swap on job restart, the
        # STOPPED transition on job stop) bump no topology version and, for a
        # stop, produce no further frame, so this is their only cheap signal.
        # -1 forces a pass on the first poll.
        self._last_layer_version: int = -1
        # Wall-clock (monotonic) of the last freshness-pill refresh, throttling
        # the stall-aging path between data frames.
        self._last_freshness_update: float = 0.0

        # Phone layout only: the window's orientation decides which side of a
        # plot gets its color bar. It is a build input of the planned cells,
        # so a rotation needs only a pass, which rebuilds them.
        self._orientation = OrientationReporter() if phone else None
        if self._orientation is not None:
            self._orientation.param.watch(
                lambda _: self._session_updater.request_tick(full=True), 'portrait'
            )
        # Like the orientation, whether figures show their toolbar is a build
        # input of the planned cells, so a toggle needs only a pass.
        self._figure_toolbar_toggle = pn.widgets.Checkbox(
            label='Show plot toolbars', value=figure_toolbars
        )
        self._figure_toolbar_toggle.param.watch(
            lambda _: self._session_updater.request_tick(full=True), 'value'
        )

        # Shared dependencies handed to every CellWidget. Built once; the
        # callbacks route modal interactions back here (modal container lives
        # at this level). Created after the dependencies above are set.
        self._cell_deps = CellDeps(
            orchestrator=plot_orchestrator,
            workflow_registry=self._workflow_registry,
            plot_data_service=plot_data_service,
            session_layers=self._session_layers,
            on_edit_title=self._show_cell_properties_modal,
            on_reconfigure_layer=self._on_reconfigure_layer,
            # A floating window has no room on a phone, where the open plot
            # fills the screen anyway.
            on_popout=None if phone else self._show_popout,
            compact_figures=phone,
        )

        # Floating pop-out windows, one per cell at most. Kept out of
        # ``_current_modal``: that field gates the poll loop's data flush, and
        # a pop-out must keep updating.
        self._popouts = PlotPopoutManager(
            on_window_change=self._on_popout_window_change,
            header_color=theme.floating_header_background,
        )

        # The manager reports locally-initiated grid creations so this session
        # (only) focuses the new tab on its next poll; other sessions merely
        # gain the tab.
        self._grid_manager = PlotGridManager(
            orchestrator=plot_orchestrator,
            workflow_registry=workflow_registry,
            on_local_grid_created=self._on_local_grid_created,
        )

        # Fixed tabs, in order, ahead of the variable number of grid tabs. Each
        # carries an icon so the two groups are distinguishable at a glance;
        # grid tabs deliberately carry none, making a bare label the mark of a
        # user-created grid.
        static_tabs = [('Workflows', 'workflow', workflow_status_widget.panel())]
        if system_status_widget is not None:
            static_tabs.append(
                ('System Status', 'activity', system_status_widget.panel())
            )
        static_tabs.append(('Manage Plots', 'layout-grid', self._grid_manager.panel))
        if self._plot_overview is not None:
            static_tabs.append(('Plots', 'chart-line', self._plot_overview.panel))

        # Main tabs widget.
        # IMPORTANT: dynamic=True is critical for performance. Without it, Panel
        # renders ALL tabs simultaneously, causing severe UI lag (3-5 seconds) when
        # any tab content changes (e.g., updating grid preview). We even observe causes
        # of near-total UI freezes when there are many active plots. With dynamic=True,
        # a tab is rendered on-demand when first selected. _BatchedTabs keeps
        # some hidden tabs in the document, and wraps each tab switch in hold+freeze
        # so the resulting model-graph updates are dispatched in a single batch.
        self._tabs = _BatchedTabs(
            sizing_mode='stretch_both',
            dynamic=True,
            tabs_location=theme.tabs_location,
            stylesheets=[
                _tab_stylesheet([icon for _, icon, _ in static_tabs], theme),
                *([_PHONE_TAB_CSS] if phone else []),
            ],
        )

        # Modal container for plot configuration
        # IMPORTANT: Use height=0 to ensure the modal is in the component tree
        # (required for rendering) but doesn't compete for vertical space.
        # The modal itself renders as an overlay when shown.
        # This container must be at the TOP LEVEL (wrapping Tabs), not inside
        # individual grid tabs. Panel components can only have one parent, so
        # adding the same container to multiple tabs would break rendering.
        self._modal_container = pn.Row(height=0, sizing_mode='stretch_width')
        self._current_modal: PlotConfigModal | CellPropertiesModal | None = None

        # Create main widget - tabs with zero-height modal container
        # IMPORTANT: Create the widget once in __init__ (not in the panel property)
        # to give modal_container a stable parent. If we created a new Column on
        # each .panel access, the modal_container would be reparented repeatedly,
        # breaking its connection to the component tree.
        self._widget = pn.Column(
            self._tabs,
            self._modal_container,
            self._popouts.container,
            ModalEscapeCloser(),
            *([self._orientation] if self._orientation is not None else []),
            *([_phone_reload_button(theme)] if phone else []),
            sizing_mode='stretch_both',
        )

        for title, _, panel in static_tabs:
            self._tabs.append((title, panel))

        # Store static tabs count for use as offset in grid tab index calculations
        self._static_tabs_count = len(self._tabs)
        self._tabs.n_light = self._static_tabs_count
        self._plots_tab_index = self._static_tabs_count - 1 if phone else None

        # Build grid tabs from current topology and record the version so the
        # first poll does not rebuild everything again (cells are populated on
        # the first poll). Mirrors WorkflowStatusWidget's init-to-current pattern.
        self._reconcile_topology()
        self._last_topology_version = self._orchestrator.topology_version()

        # Wired only now: during the construction above a tab switch cannot
        # happen, and the pass the hook runs expects a fully built instance.
        self._tabs.on_activate = self._prebuild_revealed_grid

        # Register the poll pass; the predicate lets wake ticks skip it (and
        # the batched hold+freeze) when nothing visible changed.
        session_updater.register_custom_handler(
            self._poll_for_plot_updates, has_work=self._has_pending_work
        )
        # A tab switch changes what the poll pass must flush but bumps no
        # shared version, so request an immediate in-session tick rather than
        # waiting for the housekeeping cadence.
        self._session_updater = session_updater

        # Open the tab named in the URL. After the reveal hook is wired, so a
        # grid opened this way is populated before it is first rendered, and
        # before the tick-requesting watcher, which must not schedule a tick
        # before the browser has attached.
        if initial_tab is not None:
            titles = [title for title, _, _ in static_tabs] + [
                self._orchestrator.peek_grid(grid_id).title
                for grid_id in self._tabbed_grid_ids()
            ]
            if initial_tab in titles:
                self._tabs.active = titles.index(initial_tab)
        # Mirror the active tab into the URL, so a reload (or a reaped session
        # resuming from the paused page) reopens it. ``replaceState`` adds no
        # history entry: the back button would not switch tabs.
        self._tabs.jscallback(active=_TAB_URL_JS)
        self._tabs.param.watch(self._on_active_tab_changed, 'active')

        # Two-tier teardown, run on both the clean disconnect
        # (``on_session_destroyed``) and the stale-session reaper paths. Tier 2
        # (``sever``) releases shared orchestrator state and must run even when
        # the reaper's IOLoop tick never fires; tier 1 (``dispose_widgets``)
        # mutates Bokeh document state and is marshalled onto the session's
        # IOLoop. See issue #955 and ADR 0007.
        session_updater.register_cleanup_handler(self.sever)
        session_updater.register_document_teardown_handler(self.dispose_widgets)

    def _create_grid_widget(
        self, grid_id: GridId, grid_config: PlotGridConfig
    ) -> PlotGrid | PlotOverviewSection:
        """Create the widget for a grid this session has none for yet.

        A ``PlotGrid`` for a grid tab, or in the phone layout a section of the
        Plots tab. Cells are populated by the poll's cell reconcile, not here.
        """
        if self._plot_overview is not None:
            section = self._plot_overview.section(grid_id, grid_config.title)
            section.sync(grid_config)
            return section

        def grid_callback(geometry: CellGeometry) -> None:
            self._on_plot_requested(grid_id, geometry)

        def occupied_geometries() -> tuple[CellGeometry, ...]:
            config = self._orchestrator.peek_grid(grid_id)
            if config is None:
                return ()
            return tuple(cell.geometry for cell in config.cells.values())

        return PlotGrid(
            nrows=grid_config.nrows,
            ncols=grid_config.ncols,
            plot_request_callback=grid_callback,
            occupied_geometries=occupied_geometries,
        )

    def _cell_title(self, cell: PlotCell) -> str:
        """The title a cell's widget shows: user-defined, else derived."""
        if cell.user_title is not None:
            return cell.user_title
        return derive_cell_title(
            cell,
            self._workflow_registry,
            get_source_title=self._orchestrator.get_source_title,
        )

    def _overview_shown_cells(self) -> frozenset[CellId]:
        """The plot open in the phone layout's Plots tab, while it is visible.

        Like a grid tab, the Plots tab shows nothing while a modal covers it or
        another tab is up. A plot of a disabled grid or of a removed cell is
        not shown, even before the Plots tab has caught up with topology.
        """
        if self._plot_overview is None:
            return frozenset()
        open_cell = self._plot_overview.open_cell
        if (
            open_cell is None
            or self._current_modal is not None
            or self._tabs.active != self._plots_tab_index
        ):
            return frozenset()
        grid_id, cell_id = open_cell
        grid_config = self._orchestrator.peek_grid(grid_id)
        if grid_config is None or not grid_config.enabled:
            return frozenset()
        if cell_id not in grid_config.cells:
            return frozenset()
        return frozenset({cell_id})

    def _rendered_cells(self) -> frozenset[CellId]:
        """Cells this session renders outside the visible grid tab.

        Those behind a showing pop-out window, and in the phone layout the one
        open in the Plots tab.
        """
        return self._popouts.live_cells() | self._overview_shown_cells()

    def _tabbed_grid_ids(self) -> list[GridId]:
        """GridIds that currently have a tab, in tab order.

        Disabled grids keep a widget in ``_grid_widgets`` (preserving state
        across re-enable) but have no tab. Positional lookups between a Bokeh
        tab index and a GridId must go through this list, never through
        ``_grid_widgets`` directly, or a disabled grid preceding an enabled one
        skews the mapping. Membership is read from the live tabs -- the grid
        panels actually appended -- so it stays correct even mid-removal, when
        the orchestrator has already dropped the grid being removed.
        """
        panel_to_grid = {
            id(grid.panel): grid_id for grid_id, grid in self._grid_widgets.items()
        }
        tabbed: list[GridId] = []
        for tab in self._tabs[self._static_tabs_count :]:
            grid_id = panel_to_grid.get(id(tab))
            if grid_id is not None:
                tabbed.append(grid_id)
        return tabbed

    def _get_active_grid_id(self) -> GridId | None:
        """Return the GridId of the currently visible grid tab, or None.

        The tab widget contains static tabs (Workflows, Manage Plots, ...)
        followed by dynamic grid tabs. Subtracting the static tab count from the
        active tab index maps to a grid position. When a static tab is selected
        the result is negative, which the bounds check rejects.

        Returns None while any modal is open: the modal overlay obscures the
        plots, so rendering would be wasted. Dirty flags are preserved and the
        first poll after the modal closes pushes the latest cached state.
        """
        if self._current_modal is not None:
            return None
        grid_idx = self._tabs.active - self._static_tabs_count
        tabbed = self._tabbed_grid_ids()
        if 0 <= grid_idx < len(tabbed):
            return tabbed[grid_idx]
        return None

    def _on_local_grid_created(self, grid_id: GridId) -> None:
        """Record a grid this session just created so its tab is focused.

        Called by ``PlotGridManager`` on the three local creation paths. The
        creating session's next poll activates the new grid's tab; other
        sessions gain the tab without a focus change. This is the only mechanism
        that moves ``tabs.active`` on grid creation -- there is no shared focus
        signal.
        """
        self._pending_focus_grid_id = grid_id

    def _reconcile_topology(self) -> None:
        """Assign grid tabs to match orchestrator topology, preserving focus.

        Runs on this session's thread (constructor or poll). The tab assignment
        runs only when the tab-level composition (grid ids, enabled, order)
        changed -- cell/layer edits bump the topology version too but must not
        touch the Tabs. For an assignment: captures the active grid by identity
        first (bypassing ``_get_active_grid_id``'s modal guard, which would
        misreport "no active grid" while a modal is open) and assigns all grid
        tabs together with the index that keeps it active. If the active grid
        lost its tab, a plain tab switch afterwards reveals the grid taking
        over its position; a pending local-creation focus instead switches to
        the created grid. Cells are reconciled separately by the poll loop.
        """
        all_grids = self._orchestrator.get_all_grids()
        composition = tuple(
            (grid_id, config.enabled) for grid_id, config in all_grids.items()
        )
        # The tab a plain switch reveals after the assignment, if any.
        reveal: int | None = None
        if composition != self._tab_composition:
            # Capture the active grid by identity before the assignment
            # reorders tabs. None while a static tab is active.
            active_before = self._tabs.active
            tabbed = self._tabbed_grid_ids()
            idx = active_before - self._static_tabs_count
            active_grid_id = tabbed[idx] if 0 <= idx < len(tabbed) else None

            self._reconcile_grid_tabs(all_grids, active_grid_id)

            if active_grid_id is not None and (
                active_grid_id not in self._tabbed_grid_ids()
            ):
                # The active grid was removed, disabled or replaced: stay at
                # its position, now held by its replacement or the grid that
                # followed it, clamped to the last tab -- the grid that
                # preceded it, or Manage Plots once no grid is left.
                reveal = min(active_before, len(self._tabs) - 1)

            # Recorded only after the assignment succeeded: an exception above
            # leaves the memo stale, so the next pass runs the assignment
            # again (Panel processes an ``objects`` list equal to the current
            # one like any other) instead of skipping a half-applied
            # composition.
            self._tab_composition = composition

        # A locally-created grid overrides the handover and focuses its tab,
        # so the grid taking over is never revealed only to be hidden again.
        # Cleared unconditionally: if the grid vanished again before this poll,
        # the focus intent is dead.
        if self._pending_focus_grid_id is not None:
            tabbed = self._tabbed_grid_ids()
            if self._pending_focus_grid_id in tabbed:
                reveal = self._static_tabs_count + tabbed.index(
                    self._pending_focus_grid_id
                )
            self._pending_focus_grid_id = None

        # A plain switch, not part of the assignment: the switch runs the
        # reveal hook before Panel materializes the tab (see "Tabs assigned,
        # never popped" in the module docstring).
        if reveal is not None:
            self._tabs.active = reveal

    def _reconcile_grid_tabs(
        self,
        all_grids: dict[GridId, PlotGridConfig],
        active_grid_id: GridId | None,
    ) -> None:
        """Assign grid tabs to match orchestrator state (order, enabled).

        Parameters
        ----------
        all_grids:
            The orchestrator's grids, in order.
        active_grid_id:
            The grid whose tab is active, kept active across the assignment.
            None while a static tab is active.
        """
        # Widget map in orchestrator order, reusing existing widgets.
        grid_widgets: dict[GridId, PlotGrid | PlotOverviewSection] = {}
        grid_tabs: list[tuple[str, pn.viewable.Viewable]] = []
        tabbed: list[GridId] = []
        with pn.io.hold():
            for grid_id, grid_config in all_grids.items():
                widget = self._grid_widgets.get(grid_id)
                if not grid_config.enabled:
                    # Disabled grids are hidden from tabs but we keep the
                    # widget reference so re-enabling doesn't lose state
                    if widget is not None:
                        grid_widgets[grid_id] = widget
                    continue
                if widget is None:
                    widget = self._create_grid_widget(grid_id, grid_config)
                grid_widgets[grid_id] = widget
                if isinstance(widget, PlotGrid):
                    # Not wrapped with the modal container: that lives once at
                    # the top level, wrapping the whole Tabs widget.
                    grid_tabs.append((grid_config.title, widget.panel))
                    tabbed.append(grid_id)

            # Before the tabs: the reveal hook that a change of ``active`` runs
            # maps tabs to grids through this map. A failure in the assignment
            # leaves the composition memo stale, and the retried pass reuses
            # the widgets created here.
            self._grid_widgets = grid_widgets

            if self._plot_overview is not None:
                self._plot_overview.set_listed(
                    [gid for gid, config in all_grids.items() if config.enabled]
                )
                return

            if active_grid_id in tabbed:
                active = self._static_tabs_count + tabbed.index(active_grid_id)
            elif active_grid_id is not None:
                # The active grid lost its tab. With no tab active, the
                # assignment materializes none; the caller reveals the grid
                # taking over with a plain switch afterwards.
                active = -1
            else:
                # A static tab is active, which no assignment moves.
                active = self._tabs.active

            # IMPORTANT: assign all grid tabs in one ``objects`` update; never
            # pop and re-append them. Panel cleans up every pane that leaves
            # the list, discarding its Bokeh models, so a popped grid builds
            # all its figures from scratch on its next reveal (~50 ms per
            # layer). In one update, Panel reuses the models of every pane in
            # both the old and the new list, so a grid that stays keeps its
            # figures, as on a plain tab switch. Panel also keeps such a tab's
            # title, so a title changed in place would never show; a grid's
            # title changes only with its id (``replace_grid``), which makes a
            # new tab.
            # IMPORTANT: assign ``active`` in the same batch. Panel decides
            # which tab to materialize from ``active`` while it processes
            # ``objects``; with the index assigned afterwards, the grid that
            # moved into the active grid's old position would be built (its
            # full figures, for a re-enabled grid that kept its cells), only to
            # be hidden again.
            with param.parameterized.batch_call_watchers(self._tabs):
                self._tabs[self._static_tabs_count :] = grid_tabs
                if active != self._tabs.active:
                    # Panel resizes the bounds to the new tab count only once
                    # the batch dispatches, after ``active`` is validated:
                    # without this, an index past the old last tab raises a
                    # ValueError.
                    self._tabs.param.active.bounds = (-1, len(self._tabs) - 1)
                    self._tabs.active = active

    def _add_plot(
        self, grid_id: GridId, geometry: CellGeometry, plot_config: PlotConfig
    ) -> None:
        """Commit a configured plot to the orchestrator, surfacing races."""
        try:
            cell_id = self._orchestrator.add_cell(grid_id, geometry)
            self._orchestrator.add_layer(cell_id, plot_config)
        except KeyError:
            # The grid vanished while the modal was open (removed or
            # replaced by another session).
            show_error('Cannot add plot: the grid was removed.')
        except ValueError:
            # The position was free when the wizard opened and is occupied now.
            # ``PlotGrid`` reads occupancy from topology, so it no longer offers
            # a region topology already holds; what remains is two sessions in
            # the wizard on the same free region at once, which no occupancy
            # check can prevent -- whoever commits second lands here.
            show_error('Cannot add plot: that position is already occupied.')

    def _on_plot_requested(self, grid_id: GridId, geometry: CellGeometry) -> None:
        """
        Handle plot request from PlotGrid.

        Shows the PlotConfigModal to configure the plot, then adds it
        to the orchestrator on success.

        Parameters
        ----------
        grid_id
            ID of the grid where the plot was requested.
        geometry
            Cell geometry of the selected region.
        """
        self._show_config_modal(
            on_success=lambda cfg: self._add_plot(grid_id, geometry, cfg)
        )

    def _on_reconfigure_layer(self, layer_id: LayerId) -> None:
        """
        Handle layer reconfiguration request from gear button.

        Shows the PlotConfigModal with existing configuration, then updates
        the layer in the orchestrator on success.

        Parameters
        ----------
        layer_id
            ID of the layer to reconfigure.
        """

        def on_success(plot_config: PlotConfig) -> None:
            """Handle successful layer reconfiguration."""
            try:
                self._orchestrator.update_layer_config(layer_id, plot_config)
            except KeyError:
                # The layer vanished while the modal was open (removed by
                # another session).
                show_error('Cannot apply changes: the plot was removed.')
            except ValueError as e:
                show_error(str(e))

        try:
            current_config = self._orchestrator.get_layer_config(layer_id)
        except KeyError:
            # Gear click raced a removal in another session within the poll
            # window; the widget disappears on the next poll.
            show_error('The plot was removed.')
            return
        self._show_config_modal(on_success=on_success, initial_config=current_config)

    def _on_add_layer(self, cell_id: CellId) -> None:
        """
        Handle add layer request from the cell-properties modal.

        Shows the PlotConfigModal to configure the new layer, then adds it
        to the cell in the orchestrator on success.

        Parameters
        ----------
        cell_id
            ID of the cell to add the layer to.
        """

        def on_success(plot_config: PlotConfig) -> None:
            """Handle successful layer configuration."""
            try:
                self._orchestrator.add_layer(cell_id, plot_config)
            except KeyError:
                # The cell vanished while the modal was open (removed by
                # another session).
                show_error('Cannot add layer: the cell was removed.')
            except ValueError as e:
                show_error(str(e))

        self._show_config_modal(on_success=on_success)

    def _show_config_modal(
        self,
        *,
        on_success: Callable[[PlotConfig], None],
        initial_config: PlotConfig | None = None,
    ) -> None:
        """
        Show the plot configuration modal.

        Parameters
        ----------
        on_success
            Callback to invoke when configuration is successfully completed.
        initial_config
            Optional initial configuration for editing an existing plot.
        """

        def wrapped_on_success(plot_config: PlotConfig) -> None:
            """Wrap success callback to include cleanup."""
            on_success(plot_config)
            self._cleanup_modal()

        # Create and show modal
        self._current_modal = PlotConfigModal(
            workflow_registry=self._workflow_registry,
            plotting_controller=self._plotting_controller,
            success_callback=wrapped_on_success,
            cancel_callback=self._cleanup_modal,
            initial_config=initial_config,
            instrument_config=self._orchestrator.instrument_config,
        )

        # Add modal to container so it renders
        self._modal_container.clear()
        self._modal_container.append(self._current_modal.modal)
        self._current_modal.show()

    def _cleanup_modal(self) -> None:
        """Clean up modal state after completion or cancellation."""
        self._current_modal = None
        self._modal_container.clear()
        # Closing the modal un-hides the grid (``_get_active_grid_id`` reports
        # None while one is open), which is a visibility change like a tab
        # switch: no shared state moved, so request the tick explicitly.
        self._session_updater.request_tick(full=True)

    def _show_cell_properties_modal(
        self, cell_id: CellId, current_title: str, has_user_title: bool
    ) -> None:
        """
        Show the cell-properties modal (rename, add layer, remove layers).

        Parameters
        ----------
        cell_id
            ID of the cell to edit.
        current_title
            The currently displayed title (user-defined or derived).
        has_user_title
            Whether ``current_title`` is user-defined; if not, the input starts
            empty so the placeholder hints at the derived fallback.
        """
        self._current_modal = CellPropertiesModal(
            orchestrator=self._orchestrator,
            workflow_registry=self._workflow_registry,
            plotting_controller=self._plotting_controller,
            cell_id=cell_id,
            current_title=current_title,
            has_user_title=has_user_title,
            on_add_layer=self._on_add_layer,
            on_close=self._cleanup_modal,
        )
        self._modal_container.clear()
        self._modal_container.append(self._current_modal.modal)
        self._current_modal.show()

    def _show_popout(self, cell_id: CellId) -> None:
        """Open the cell's plot in a floating window (see ``plot_popout``).

        Needs no repair pass of its own: the extra pane simply subscribes to
        the layer pipes the cell already renders from, and the button that got
        us here lives in a titlebar, so the cell is on the visible tab and
        already live.
        """
        cell_widget = self._cells.get(cell_id)
        if cell_widget is not None:
            self._popouts.open(cell_id, cell_widget)

    def _on_popout_window_change(self, cell_id: CellId, status: str) -> None:
        """Handle a pop-out window's own controls: close, minimize, restore.

        None of these move shared state, so no version-gated predicate can see
        them; ask for a pass explicitly, exactly as a tab switch does. A
        restored window that did not get one would sit frozen at whatever it
        showed when it was minimized until the next unconditional full pass.
        """
        if status == 'closed':
            self._close_popout(cell_id)
        self._session_updater.request_tick(full=True)

    def _close_popout(self, cell_id: CellId) -> None:
        """Close a cell's pop-out window and re-render the cell behind it.

        Removing the window runs Panel's pane cleanup, which unsubscribes
        *every* plot on the cell's layer pipes -- the grid cell's included,
        because HoloViews' owner filter is defeated upstream (holoviews#6988,
        see :meth:`CellWidget.dispose`). Rebuilding the cell is what puts a
        live plot back in the grid; there is no finer-grained sever available.

        A cell with no widget, or one that left the topology, needs no repair:
        the sweep disposes it on this same pass.
        """
        if self._popouts.status_of(cell_id) is None:
            return
        self._popouts.close(cell_id)
        cell_widget = self._cells.get(cell_id)
        if cell_widget is None:
            return
        grid_config = self._orchestrator.peek_grid(cell_widget.grid_id)
        if grid_config is None or cell_id not in grid_config.cells:
            return
        self._insert_cell(
            cell_id,
            grid_config.cells[cell_id],
            cell_widget.grid_id,
            portrait=cell_widget.build_inputs.portrait,
        )

    def _insert_cell(
        self,
        cell_id: CellId,
        cell: PlotCell,
        grid_id: GridId,
        *,
        portrait: bool | None,
    ) -> None:
        """Build a cell's widget and place it in its grid."""
        widget = self._build_cell(cell_id, cell, grid_id, portrait=portrait)
        self._grid_widgets[grid_id].insert_widget_at(cell.geometry, widget.view)

    @contextmanager
    def _batched_grids(self) -> Iterator[None]:
        """Show the cell changes made inside with one update per grid.

        See :meth:`PlotGrid.batch`. An overview section shows one cell at a time,
        so it has nothing to batch.
        """
        with ExitStack() as stack:
            for section in self._grid_widgets.values():
                if isinstance(section, PlotGrid):
                    stack.enter_context(section.batch())
            yield

    def _build_cell(
        self,
        cell_id: CellId,
        cell: PlotCell,
        grid_id: GridId,
        *,
        portrait: bool | None = None,
    ) -> CellWidget:
        """Build (or rebuild) the session widget for a cell.

        Samples the build inputs immediately before constructing the widget
        and records them on it: a lifecycle transition landing mid-build then
        shows up as an input difference on the next pass instead of being
        absorbed unrendered. Preserves the per-layer toolbar visibility toggle
        across rebuilds and disposes the displaced widget (breaking its
        autoscale reference cycle and severing its pipe subscriptions) before
        the replacement renders — ordering #1224 relies on.

        A pop-out window renders the displaced widget's pane, so it is rebound
        to the new widget rather than left behind. The window itself survives:
        a rebuild follows things the user did elsewhere (a rename, a job
        restart), and having the floating view vanish -- or jump back to its
        default size and position, which is all a replacement window could do
        (see :meth:`PlotPopoutManager.rebind`) -- would read as a fault.

        ``portrait`` is the orientation to lay the figure out for, recorded
        with the build inputs (see :class:`~..cell_plan.CellBuildInputs`).
        """
        previous = self._cells.get(cell_id)
        toolbars_visible = previous.toolbars_shown if previous is not None else False
        cell_widget = CellWidget(
            cell_id,
            cell,
            self._cell_deps,
            toolbars_visible=toolbars_visible,
            grid_id=grid_id,
            build_inputs=cell_build_inputs(
                cell,
                self._plot_data_service.get,
                portrait=portrait,
                figure_toolbars=self._figure_toolbar_toggle.value,
            ),
        )
        self._cells[cell_id] = cell_widget
        if previous is not None:
            previous.dispose()
        # After the sever above, never before: the window's new pane
        # subscribes to the same pipes the disposal clears.
        self._popouts.rebind(cell_id, cell_widget)
        return cell_widget

    def _prebuild_revealed_grid(self) -> None:
        """Populate a grid tab before its Bokeh models are materialized.

        Hidden grids defer their cell builds (see
        :meth:`_poll_for_plot_updates`), so at the moment a grid tab is
        revealed its ``PlotGrid`` still holds nothing but the empty-cell
        placeholders it was created with. Materializing that state and building
        the cells afterwards costs a throwaway round of placeholder models —
        constructed, serialized, laid out by the browser, then discarded — and
        shows the user a grid of "Click to add plot" buttons over positions that
        are in fact occupied.

        Running the pass here instead puts the cells in the grid first, so the
        materialization that follows is of the real content and the whole reveal
        is a single patch.

        The topology reconcile is skipped: it may reassign the tabs we are
        currently inside a watcher of, and the tab structure is by
        definition current at this point. A topology change pending from another
        session is picked up by the tick :meth:`_on_active_tab_changed`
        requests.

        Failures are logged and swallowed: this runs on the tab-switch path,
        which nothing else guards, and letting the exception escape would abort
        the materialization that follows and leave the tab blank for the rest of
        the session. Swallowing it degrades to the deferred build -- the tick
        :meth:`_on_active_tab_changed` requests runs the same pass, guarded by
        :class:`SessionUpdater`.
        """
        grid_id = self._get_active_grid_id()
        if grid_id is None or grid_id == self._last_active_grid_id:
            return
        try:
            self._poll_for_plot_updates(reconcile_topology=False)
        except Exception:
            logger.exception("Failed to pre-build revealed grid %s", grid_id)

    def _on_active_tab_changed(self, event) -> None:
        # Full tick: a tab switch changes what is visible without changing any
        # shared state, so handlers that skipped work while their tab was
        # hidden (status badges, timing text) have nothing to report to their
        # predicates yet would render content frozen since the tab was last
        # shown.
        self._session_updater.request_tick(full=True)

    def _input_stamps(self) -> _PassStamps:
        """The pass's input versions and view, as one comparable stamp.

        The stamp components are exactly the values the pass records when it
        completes — an input added to the pass must join :class:`_PassStamps`,
        this read, and the end-of-pass recording, and nothing else.

        Two pass inputs are deliberately *not* stamped, so a change in them
        alone waits for the 5 s unconditional full pass: another session's
        viewer tokens (``has_viewers`` — bounds how long a hidden cell's
        pre-warm build lags the watcher's appearance) and a plotter gaining
        cached state without a lifecycle transition (``has_plot`` for STOPPED
        retained data — in practice revealed by the same pass that computes
        it). Both are cheap no-ops when nothing else changed.
        """
        active_grid_id = self._get_active_grid_id()
        return _PassStamps(
            topology_version=self._orchestrator.topology_version(),
            layer_version=self._plot_data_service.version,
            active_grid_id=active_grid_id,
            generations=self._live_generations(active_grid_id),
        )

    def _live_generations(
        self, active_grid_id: GridId | None
    ) -> dict[GridId | None, int]:
        """Frame generations of the grids this session currently renders.

        The visible grid, plus the grid of every cell whose pop-out window is
        on screen: a pop-out floats above whatever tab is shown, so its cell
        goes on rendering wherever it sits. Scoping generations per grid keeps
        data arriving for a grid nobody here is looking at from waking this
        session; with no pop-out showing, this is the visible grid alone and
        the gate is exactly what it was before pop-outs existed.

        The clock is per grid, so a pop-out buys wakes for every frame of the
        grid behind it -- committed whenever any session keeps any of that
        grid's cells computing -- not just for its own cell. Those extra
        passes flush nothing and are bounded by the frame rate; a per-cell
        clock is not worth carrying for that.
        """
        live_grids = {active_grid_id} | {
            widget.grid_id
            for cell_id in self._rendered_cells()
            if (widget := self._cells.get(cell_id)) is not None
        }
        return {
            grid_id: self._orchestrator.frame_generation(grid_id)
            for grid_id in live_grids
        }

    def _has_pending_work(self) -> bool:
        """Gated-tick gate: True when the next pass would do visible work.

        Work is pending exactly when the input stamps differ from those the
        last completed pass recorded, plus one genuinely time-based term: a
        stalled stream ages its freshness pill by wall clock, because the
        absence of events sends no wakes. With healthy data the per-frame
        flush resets the timer before the stall interval elapses and the term
        stays False.
        """
        recorded = _PassStamps(
            topology_version=self._last_topology_version,
            layer_version=self._last_layer_version,
            active_grid_id=self._last_active_grid_id,
            generations=self._last_generations,
        )
        if self._input_stamps() != recorded:
            return True
        return (
            time.monotonic() - self._last_freshness_update
            >= _FRESHNESS_STALL_INTERVAL_S
            and any(
                widget.grid_id == self._last_active_grid_id
                or cell_id in self._last_overview_shown
                for cell_id, widget in self._cells.items()
            )
        )

    def _poll_for_plot_updates(self, *, reconcile_topology: bool = True) -> None:
        """
        Reconcile this session's widgets with shared state and push plot data.

        Called from SessionUpdater's wake and housekeeping ticks (inside
        hold+freeze), gated by :meth:`_has_pending_work`. After the tab
        reconcile, the pass has a strict read → decide → act shape:

        1. *Tokens*: hold viewer tokens on the layers this session renders --
           the visible grid's, plus those of any cell held live by a pop-out
           window -- and release the rest. The first token on a layer computes
           its plot synchronously, so the plans computed next see fresh state
           and a reveal renders on its own pass.
        2. *Decide*: :func:`~..cell_plan.desired_cells` maps topology, layer
           snapshots, and this session's view to a target plan per cell —
           including whether this session should hold a built widget at all
           (``materialize``) and the inputs it must be built from.
        3. *Flush*: pending plot data is pushed to the figures this session
           renders, gated per grid on a new data-burst frame for *that* grid
           (or a tab switch), so one burst repaints in one frame and a frame
           for a pop-out's grid cannot push the visible grid's half-built
           burst. Hidden tabs get no data, although they may still be in the
           document; their presenters keep their dirty flag and the tab
           switch's own pass sends the latest cached state. It runs ahead
           of the widget surgery below, which cannot then stand between a
           frame and the session's layers (#1276).
        4. *Act*: cells that left the topology are disposed; materialized
           plans whose inputs differ from what the applied widget records are
           rebuilt. A cell that is desired but not materialized — a hidden
           grid nobody watches — is *deferred*: any number of input changes
           coalesce into zero builds (#1216), and the input comparison builds
           it exactly once on reveal or when a watcher appears. A build that
           fails renders its error in place and records its inputs like any
           other, so it is not retried until they change. Freshness pills age
           on flush, rebuild, or the wall-clock stall cadence, and only for
           the visible grid -- a pop-out shows the plot alone, with no pill to
           age.

        A hidden grid with no pop-out over it therefore does no display work
        at all between switches. Its layers are deactivated, so unless another
        session is viewing them they do not even compute, though their buffers
        keep filling. What the user sees on returning to the tab is the latest
        state, computed on the switch, not a five-second-old rendering. That
        reveal pass is :meth:`_prebuild_revealed_grid`, which runs ahead of the
        tab's materialization so the deferred cells are in the grid before its
        models are built.

        Parameters
        ----------
        reconcile_topology:
            Whether to rebuild the grid tabs on a topology-version change. False
            from the reveal hook, which is already inside the tab machinery; the
            version stays unrecorded so the next tick reconciles.
        """
        # Snapshot before reading any layer state, and record it only once the
        # pass completes (below). The ingestion thread bumps this counter while
        # the pass runs, so reading it at the end would also absorb transitions
        # that landed mid-pass and were never rendered, closing the gate on them
        # until the next unconditional full pass. Recording late likewise leaves
        # the gate armed when an exception escapes mid-pass, so the next tick
        # retries.
        layer_version = self._plot_data_service.version

        # Reconcile grid tabs only when the shared topology changed. Runs on
        # this session's thread and document lock, not pushed cross-session.
        # The stamp is recorded only after the reconcile succeeded, like every
        # other stamp: an exception leaves it unrecorded, so the next tick
        # retries instead of silently dropping the topology change.
        version = self._orchestrator.topology_version()
        if reconcile_topology and version != self._last_topology_version:
            self._reconcile_topology()
            self._grid_manager.on_topology_changed()
            self._last_topology_version = version

        active_grid_id = self._get_active_grid_id()

        # Live view of the topology for the grids this session has widgets
        # for; peeked, not copied — read-only by contract.
        grids = {}
        for grid_id in self._grid_widgets:
            grid_config = self._orchestrator.peek_grid(grid_id)
            if grid_config is not None:
                grids[grid_id] = grid_config

        # An overview section must know the grid's cells before any is built
        # into it: building is what opening a cell asks for.
        for grid_id, grid_config in grids.items():
            section = self._grid_widgets[grid_id]
            if isinstance(section, PlotOverviewSection):
                section.sync(grid_config)

        # A disabled grid's layers lose their viewers below, so a pop-out over
        # one of its cells would float on frozen with no cue. Close it first,
        # before the live set is read; the cell widget itself is kept for a
        # re-enable.
        for grid_config in grids.values():
            if not grid_config.enabled:
                for cell_id in grid_config.cells:
                    self._close_popout(cell_id)

        # Flush a grid's plot data only when a new data-burst frame is ready
        # for *that* grid (so all its layers from one burst repaint in a
        # single frame, never staggered across poll ticks) or when it just
        # became the visible tab (newly shown cells must render their latest
        # data without waiting for the next frame). Staleness is per grid and
        # not one flag: a presenter holds pending data as soon as the
        # ingestion thread builds its layer, before the grid's frame commits,
        # so a shared flag would let a frame for a pop-out's grid push the
        # visible grid's half-built burst, or the reverse.
        live_cells = self._rendered_cells()
        overview_shown = self._overview_shown_cells()
        generations = self._live_generations(active_grid_id)
        stale_grids = {
            grid_id
            for grid_id, generation in generations.items()
            if generation != self._last_generations.get(grid_id)
        }
        if active_grid_id != self._last_active_grid_id:
            stale_grids.add(active_grid_id)
        # A cell opened in the Plots tab is newly shown, like a revealed tab.
        for cell_id in overview_shown - self._last_overview_shown:
            if (widget := self._cells.get(cell_id)) is not None:
                stale_grids.add(widget.grid_id)

        # 1 · Tokens. The 0→1 transition computes the layer synchronously so
        # the plans below see fresh snapshots and cached state on this same
        # pass. This is the one policy the pass applies before deciding —
        # tokens follow what this session renders — and it must stay in step
        # with desired_cells' rule; it cannot live there because the plans
        # must be computed from post-activation snapshots. Disabled grids'
        # layers release their token but keep their SessionLayer: the kept
        # widgets stay bound to its pipe, so deleting it would leave a
        # re-enabled grid rendering through dead components with no build
        # input changing to force a rebuild.
        seen_layer_ids: set[LayerId] = set()
        for grid_id, grid_config in grids.items():
            grid_visible = grid_config.enabled and grid_id == active_grid_id
            for cell_id, cell in grid_config.cells.items():
                # A cell whose pop-out is showing keeps computing while the
                # user works in another tab; the window renders it either way.
                # Minimized, it shows nothing and sleeps with its grid.
                is_active = grid_visible or cell_id in live_cells
                for layer in cell.layers:
                    layer_id = layer.layer_id
                    seen_layer_ids.add(layer_id)
                    if self._plot_data_service.get(layer_id) is None:
                        # Should not happen: layers are registered before
                        # widgets are notified. Skip but log for debugging.
                        logger.warning(
                            "Layer %s has no state in PlotDataService during poll",
                            layer_id,
                        )
                        continue
                    session_layer = self._session_layers.get(layer_id)
                    if session_layer is None:
                        session_layer = SessionLayer(layer_id=layer_id)
                        self._session_layers[layer_id] = session_layer
                    self._orchestrator.activate_layer(
                        layer_id, session_layer, is_active
                    )

        # Clean up orphaned session layers (removed from orchestrator).
        # Per-cell widget state (freshness/time panes, autoscale) is swept on
        # cell rebuild or removal, so only the global layer registry needs
        # explicit cleanup.
        for layer_id in list(self._session_layers.keys()):
            if layer_id not in seen_layer_ids:
                self._orchestrator.activate_layer(
                    layer_id, self._session_layers[layer_id], False
                )
                del self._session_layers[layer_id]

        # 2 · Decide. Runs after the token maintenance above so the viewed
        # set no longer counts this session's own released tokens; read once
        # rather than lock-per-layer.
        viewed = self._plot_data_service.viewed_layers()
        portrait = None if self._orientation is None else self._orientation.portrait
        plans = desired_cells(
            grids,
            self._plot_data_service.get,
            SessionView(
                active_grid_id=active_grid_id,
                live_cell_ids=live_cells,
                portrait=portrait,
                figure_toolbars=self._figure_toolbar_toggle.value,
            ),
            viewed.__contains__,
        )

        # 3 · Flush pending data to the figures this session renders: the
        # visible grid's cells, plus any cell a pop-out window keeps on
        # screen, and only for a grid whose frame generation moved. Pipes are
        # session state, independent of the widgets rendering them, and this is
        # the only push of data into a session's pipes in the codebase — so it
        # runs before the widget surgery below rather than behind it, where a
        # cell disposal or build could starve every layer of the session at
        # once (#1276). A layer whose components are created by a build below
        # keeps its pending update; its fresh pipe already carries the same
        # cached state, so nothing is missed.
        for cell_id, plan in plans.items():
            rendered = plan.grid_id == active_grid_id or cell_id in live_cells
            if not (rendered and plan.grid_id in stale_grids):
                continue
            for layer_input in plan.inputs.layers:
                session_layer = self._session_layers.get(layer_input.layer_id)
                if session_layer is not None:
                    session_layer.update_pipe()

        # 4 · Act. First sweep cells that vanished from topology (cell or grid
        # removed). Membership is checked against the orchestrator directly,
        # not the ``grids`` view above, so the sweep stays correct even if a
        # reentrant tick observes ``_grid_widgets`` mid-rebuild. A cell on a
        # merely disabled grid still exists in topology and is kept so its
        # widget (and state) survives a re-enable. Remove the widget from its
        # grid (if the grid still exists) and dispose it.
        rebuilt = False
        with self._batched_grids():
            for cell_id in list(self._cells):
                cell_widget = self._cells[cell_id]
                grid_config = self._orchestrator.peek_grid(cell_widget.grid_id)
                if grid_config is not None and cell_id in grid_config.cells:
                    continue
                del self._cells[cell_id]
                # The widget is disposed below, which severs the window's pane
                # along with the grid cell's; nothing is left to repair.
                self._popouts.close(cell_id)
                plot_grid = self._grid_widgets.get(cell_widget.grid_id)
                if plot_grid is not None:
                    plot_grid.remove_widget_at(cell_widget.geometry)
                cell_widget.dispose()

            # Then build the plans whose inputs differ from what the applied
            # widget was built from. Built and inserted synchronously: the pass
            # holds the document lock, so a pn.state.execute here would run
            # inline anyway rather than defer. The build samples its inputs again
            # (see _build_cell), so a transition landing between plan and build is
            # recorded honestly. A build that fails renders the failure instead of
            # raising (see CellWidget), so one broken cell costs one cell.
            for cell_id, plan in plans.items():
                applied = self._cells.get(cell_id)
                if applied is not None and applied.build_inputs == plan.inputs:
                    continue
                self._insert_cell(
                    cell_id,
                    grids[plan.grid_id].cells[cell_id],
                    plan.grid_id,
                    portrait=plan.inputs.portrait,
                )
                rebuilt = True

        # Sample the per-layer time bounds driving the titlebar freshness pill
        # (merged) and the per-layer time-range panes. Bounds are read from the
        # plan snapshots, i.e. after activation: the 0→1 transition is what
        # computes a revealed layer's first frame, and with it the bounds.
        # Only the visible grid's cells and the cell open in the phone layout's
        # Plots tab show those panes -- a pop-out renders the plot alone.
        active_cell_bounds: dict[CellId, dict[LayerId, TimeBounds | None]] = {}
        for cell_id, plan in plans.items():
            if plan.grid_id != active_grid_id and cell_id not in overview_shown:
                continue
            per_layer: dict[LayerId, TimeBounds | None] = {}
            for layer_input in plan.inputs.layers:
                snapshot = layer_input.snapshot
                per_layer[layer_input.layer_id] = (
                    snapshot.plotter.time_bounds
                    if snapshot is not None and snapshot.plotter is not None
                    else None
                )
            active_cell_bounds[cell_id] = per_layer

        # Refresh the freshness/lag indicator for active-grid cells. Runs after
        # rebuilds so cells recreated this poll update their fresh pane handle.
        # The pill refreshes in step with the data flush (so it reads the actual
        # lag of the frame just shown) and otherwise only on the slow stall
        # cadence -- ticking it every poll just animates aging with no new info.
        # The per-layer time/lag row only changes on a new frame, so it tracks
        # the data flush too.
        #
        # A rebuild is due as well: a rebuilt cell carries brand-new, blank
        # panes, so without this it would show no age and no time range until
        # the next frame or stall tick, however good the data behind it is.
        # Frames for a pop-out's grid do not count: they reach no pill, and
        # letting them reset the timer would keep deferring the aging of a
        # visible grid whose own stream stalled.
        now_mono = time.monotonic()
        stalled = now_mono - self._last_freshness_update
        active_flushed = any(
            plan.grid_id in stale_grids
            for cell_id, plan in plans.items()
            if cell_id in active_cell_bounds
        )
        freshness_due = (
            active_flushed or rebuilt or stalled >= _FRESHNESS_STALL_INTERVAL_S
        )
        # Only start the stall interval over when there was something to update:
        # a pass over a hidden or empty grid would otherwise consume the very
        # interval a rebuild landing just after it depends on.
        if freshness_due and active_cell_bounds:
            self._last_freshness_update = now_mono
        for cell_id, per_layer in active_cell_bounds.items():
            cell_widget = self._cells.get(cell_id)
            if cell_widget is None:
                continue
            if freshness_due:
                cell_widget.update_freshness(per_layer)
            if active_flushed or rebuilt:
                for layer_id, bounds in per_layer.items():
                    cell_widget.update_layer_time(layer_id, bounds)

        # Record gate state for the next poll. Every stale grid was flushed
        # above and every other one records the generation it already had, so
        # the read can be recorded wholesale -- a tab change piggybacking on an
        # unchanged generation cannot suppress the next genuine frame. (An
        # exception escaping the pass skips this, leaving the gate armed.)
        self._last_generations = generations
        self._last_active_grid_id = active_grid_id
        self._last_overview_shown = overview_shown
        self._last_layer_version = layer_version

    def sever(self) -> None:
        """Release shared orchestrator state held by this session (tier 2).

        Releases the session's viewer/interest tokens so hidden layers stop
        computing. Touches only shared orchestrator state, not the Bokeh
        document, so it is safe to call from the background stale-session reaper
        thread and must run there regardless of whether tier-1 teardown
        (:meth:`dispose_widgets`) ever runs. Idempotent.

        There is no lifecycle subscription to unsubscribe: topology changes are
        observed by polling, which stops when the session's periodic callback
        stops.
        """
        for layer_id, session_layer in list(self._session_layers.items()):
            self._orchestrator.activate_layer(layer_id, session_layer, False)
        self._session_layers.clear()

    def dispose_widgets(self) -> None:
        """Dispose session-bound widgets (tier 1).

        Disposes cell widgets and closes any open pop-out windows, breaking
        Bokeh-tool reference cycles. Mutates Bokeh document state, so it must
        run on the session's IOLoop. Idempotent.
        """
        self._popouts.close_all()
        for cell_widget in self._cells.values():
            cell_widget.dispose()
        self._cells.clear()

    @property
    def panel(self) -> pn.Column:
        """Get the Panel viewable object for this widget."""
        return self._widget

    @property
    def figure_toolbar_toggle(self) -> pn.widgets.Checkbox:
        """Checkbox showing or hiding this session's figure toolbars.

        A hidden toolbar's tools stay reachable from the figure's right-click
        menu. Has no effect in the phone layout, whose figures keep their
        toolbar inside the plot (see ``CellDeps.compact_figures``).
        """
        return self._figure_toolbar_toggle

    @property
    def active_tab_index(self) -> int:
        """Index of the currently active tab."""
        return self._tabs.active

    @property
    def tabs(self) -> pn.Tabs:
        """Get the Tabs widget containing grid tabs."""
        return self._tabs
