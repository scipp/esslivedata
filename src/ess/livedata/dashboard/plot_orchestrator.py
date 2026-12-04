# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
PlotOrchestrator - Manages plot grid configurations and plot lifecycle.

Coordinates plot creation and management across multiple plot grids:
- Configuration staging and persistence
- Plot grid lifecycle (create, remove)
- Plot cell management (add, remove)
- Static plot creation at add-layer time; run-state driven via polling
- Grid template loading and parsing
"""

from __future__ import annotations

import asyncio
import copy
import threading
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import pydantic
import structlog

from ess.livedata.config.grid_template import GridSpec
from ess.livedata.config.spectral_coords import SpectralAxis
from ess.livedata.config.workflow_spec import (
    DataKey,
    JobNumber,
    Temporality,
    Windowing,
    WorkflowId,
    WorkflowSpec,
)

from .config_store import ConfigStore
from .data_roles import PRIMARY
from .data_service import DataService
from .frame_clock import FrameClock
from .plot_data_service import LayerId, LayerSnapshot, LayerState, PlotDataService
from .plot_params import SpectralAxisMixin, SpectralAxisSelection, WindowModeMixin
from .plot_topology import (
    CellGeometry,
    CellId,
    DataSourceConfig,
    GridId,
    Layer,
    PlotCell,
    PlotConfig,
    PlotGridConfig,
    reject_overlapping_cells,
)
from .plotting_controller import PlottingController
from .roi_selection import roi_label, select_roi

if TYPE_CHECKING:
    from ess.livedata.config import Instrument

    from .job_orchestrator import JobConfig


class JobOrchestratorProtocol(Protocol):
    """Protocol for JobOrchestrator interface needed by PlotOrchestrator."""

    def get_workflow_registry(self) -> Mapping[WorkflowId, WorkflowSpec]:
        """Get the workflow registry containing all managed workflows."""
        ...

    def get_active_job_number(self, workflow_id: WorkflowId) -> JobNumber | None:
        """Get the job_number of the currently active job, if any."""
        ...

    def get_active_config(self, workflow_id: WorkflowId) -> Mapping[str, JobConfig]:
        """Get the config of the active job per source, empty if none runs."""
        ...

    def get_staged_config(self, workflow_id: WorkflowId) -> Mapping[str, JobConfig]:
        """Get the config the next start of the workflow runs, per source."""
        ...


@dataclass(frozen=True)
class ResolvedDataSource:
    """A data source with its output view resolved to a backend field name.

    Produced by :func:`_build_resolved_data_sources` from a
    :class:`DataSourceConfig`: ``output_name`` carries the backend pydantic
    field name selected for the current window mode and spectral axis, ready
    to key a :class:`DataKey`, and ``temporality`` what that field's messages
    mean.
    Runtime-only — never persisted.
    """

    workflow_id: WorkflowId
    source_names: list[str]
    output_name: str
    temporality: Temporality | None = None


def _windowing_for_role(role: str, params: pydantic.BaseModel) -> Windowing:
    """Return the windowing wanted by a data role.

    The primary role follows the user-selected window mode; correlation
    axes always want per-update data.
    """
    if role != PRIMARY:
        return 'per_update'
    return params.windowing() if isinstance(params, WindowModeMixin) else 'per_update'


def _spectral_axis_selection(params: pydantic.BaseModel) -> SpectralAxisSelection:
    """Return the spectral-axis selection applying to every data role of a plot.

    Unlike the windowing, correlation axes follow the plot's selection too: a
    plot switched to wavelength shows each of its sources along wavelength, and
    an axis source that does not depend on a spectral axis ignores it. With
    ``'auto'``, each role resolves against the jobs of its own sources.
    """
    if isinstance(params, SpectralAxisMixin):
        return params.spectral_axis.axis
    return 'auto'


def _resolve_spectral_axis(
    selection: SpectralAxisSelection,
    spec: WorkflowSpec,
    job_params: Mapping[str, Mapping[str, Any]],
    source_names: Sequence[str],
) -> SpectralAxis:
    """Resolve a plot's spectral-axis selection for one data source.

    ``'auto'`` resolves to the first axis that the jobs of all the source names
    publish, in the order of their coordinate mode: time of arrival in modes
    ``'toa'`` and ``'both'``, wavelength in mode ``'wavelength'``. It falls back
    to time of arrival if no source name has a job config with a coordinate
    mode, or if their jobs share no axis.

    Parameters
    ----------
    selection:
        The plot's selection.
    spec:
        Spec of the data source's workflow.
    job_params:
        Params of the workflow's jobs, by source name.
    source_names:
        Source names of the data source.
    """
    if selection != 'auto':
        return SpectralAxis(selection)
    published = [
        axes
        for name in source_names
        if name in job_params
        and (axes := spec.published_spectral_axes(job_params[name]))
    ]
    if not published:
        return SpectralAxis.toa
    first, *others = published
    return next(
        (axis for axis in first if all(axis in axes for axes in others)),
        SpectralAxis.toa,
    )


def _build_resolved_data_sources(
    config: PlotConfig,
    registry: Mapping[WorkflowId, WorkflowSpec],
    job_params: Callable[[WorkflowId], Mapping[str, Mapping[str, Any]]],
) -> dict[str, ResolvedDataSource]:
    """Resolve ``config.data_sources`` view names to backend field names.

    Falls back to the view name verbatim when the data source's workflow is
    not in the registry (lets a layer whose workflow has not been seen yet
    still set up a pipeline, keyed by whatever name it was given); its
    temporality is unknown in that case.

    ``job_params`` returns the params of a workflow's jobs by source name, which
    resolve an ``'auto'`` spectral axis (see :func:`_resolve_spectral_axis`).
    """
    resolved: dict[str, ResolvedDataSource] = {}
    selection = _spectral_axis_selection(config.params)
    for role, ds in config.data_sources.items():
        spec = registry.get(ds.workflow_id)
        if spec is None:
            output_name, temporality = ds.view_name, None
        else:
            spectral_axis = _resolve_spectral_axis(
                selection, spec, job_params(ds.workflow_id), ds.source_names
            )
            output_name = spec.field_for(
                ds.view_name, _windowing_for_role(role, config.params), spectral_axis
            )
            # An unknown view resolves to its own name, which need not be a field.
            temporality = (
                spec.outputs.temporality(output_name)
                if output_name in spec.outputs.model_fields
                else None
            )
        resolved[role] = ResolvedDataSource(
            workflow_id=ds.workflow_id,
            source_names=ds.source_names,
            output_name=output_name,
            temporality=temporality,
        )
    return resolved


def _build_subscription_keys(
    data_sources: dict[str, ResolvedDataSource],
) -> tuple[dict[str, list[DataKey]], dict[DataKey, Temporality | None]]:
    """Build stable DataKeys grouped by role, plus what each key's data means.

    Keys carry no job identity — they are fully determined by the plot
    config. The temporality map is minted in the same pass, so the two cannot
    disagree about which keys exist.
    """
    keys_by_role: dict[str, list[DataKey]] = {}
    temporality: dict[DataKey, Temporality | None] = {}
    for role, ds in data_sources.items():
        keys = [
            DataKey(
                workflow_id=ds.workflow_id,
                source_name=sn,
                output_name=ds.output_name,
            )
            for sn in ds.source_names
        ]
        keys_by_role[role] = keys
        temporality.update(dict.fromkeys(keys, ds.temporality))
    return keys_by_role, temporality


def _serialize_data_source(ds: DataSourceConfig) -> dict[str, Any]:
    """Serialize a data source, writing ``roi`` only for a layer of one ROI."""
    result: dict[str, Any] = {
        'workflow_id': str(ds.workflow_id),
        'source_names': ds.source_names,
        'view_name': ds.view_name,
    }
    if ds.roi is not None:
        result['roi'] = ds.roi
    return result


@dataclass
class _LayerJobTracker:
    """Last-observed run-state of the workflows feeding a layer.

    ``sync_job_states`` compares the polled job numbers against
    ``job_numbers`` to detect generation changes (→ re-resolve and reset
    presentation) and stops (→ STOPPED). ``workflow_ids`` is deduplicated: a
    workflow shared by several roles contributes one entry. ``resolved`` holds
    the fields the layer subscribes to, which depend on the jobs' params when
    the spectral axis is ``'auto'``.
    """

    workflow_ids: tuple[WorkflowId, ...]
    job_numbers: tuple[JobNumber | None, ...]
    resolved: dict[str, ResolvedDataSource]


_PERSIST_DEBOUNCE_S = 1.0
"""Window over which mutations are coalesced into a single store write.

Writing the store serializes the whole dashboard layout, at roughly a
millisecond per KiB, on the loop that serves every session. Mutations that
arrive as a burst -- an ROI dragged across a plot emits one per gesture -- must
therefore not each pay for a write. Short enough that a crash loses at most a
second of layout changes, which the user can see and redo.
"""


class PlotOrchestrator:
    """Manages plot grid configurations and plot lifecycle.

    Threading
    ---------
    The topology mappings (``_grids``, ``_cell_to_grid``, ``_layer_to_cell``)
    are shared across all browser sessions. They are mutated only on the single
    Tornado/Bokeh IOLoop thread (all UI callbacks and per-session polls run
    there): the IOLoop thread is the sole topology *writer*. The only other
    thread touching topology is the ``orchestrator-update`` thread, which
    *reads* it during ingestion (``_grid_of_layer``, ``_pull_and_build``,
    ``get_layer_config`` via ``_reset_layer_presentation``).

    ``_topology_lock`` (an ``RLock``) makes those cross-thread reads see a
    consistent multi-dict snapshot. Writers hold it only around the dict
    mutations themselves -- never across file I/O (``_flush_persist``),
    pipeline setup, ``plotter.compute``, or ``DataService`` unregistration --
    so ingestion latency never couples to those. Deletes are leaf-first
    (``_layer_to_cell`` before ``_cell_to_grid`` before ``_grids``) and inserts
    root-first, so a reader that races a mutation fails at the first hop with a
    ``KeyError`` that all read paths tolerate. Lock order is
    ``_topology_lock`` before ``_dirty_lock``, never the reverse.

    Widgets do not receive pushed lifecycle notifications. Each mutator bumps
    ``_topology_version``; each session's poll compares it against its last
    seen value and reconciles on its own IOLoop tick and document lock (ADR
    0007). ``topology_version()`` needs no lock: the bump and every poll read
    happen on the same IOLoop thread, and an int read is atomic regardless.
    """

    def __init__(
        self,
        *,
        plotting_controller: PlottingController,
        job_orchestrator: JobOrchestratorProtocol,
        data_service: DataService,
        instrument: str,
        plot_data_service: PlotDataService,
        config_store: ConfigStore | None = None,
        raw_templates: Sequence[dict[str, Any]] = (),
        instrument_config: Instrument | None = None,
        frame_clock: FrameClock | None = None,
        on_change: Callable[[], None] | None = None,
        persist_debounce: float = _PERSIST_DEBOUNCE_S,
    ) -> None:
        """
        Initialize the plot orchestrator.

        Parameters
        ----------
        plotting_controller
            Controller for creating plots.
        job_orchestrator
            Orchestrator for subscribing to workflow availability.
        data_service
            DataService for monitoring data arrival.
        instrument
            Name of the instrument (e.g., 'dummy', 'dream').
        plot_data_service
            Service for storing plot state for multi-session support.
        config_store
            Optional store for persisting plot grid configurations across sessions.
        raw_templates
            Raw grid template dicts loaded from YAML files. These are parsed
            during initialization and made available via get_available_templates().
        instrument_config
            Optional instrument configuration for source metadata lookup.
        frame_clock
            Shared counter advanced when a visible layer is recomputed, letting
            per-session poll loops coalesce synchronized plot flushes. A private
            instance is created if none is provided.
        on_change
            Called after every topology-version bump, e.g. to wake sessions so
            grid/cell changes render without waiting for the next poll.
        persist_debounce
            Seconds over which mutations are coalesced into one store write.
        """
        self._plotting_controller = plotting_controller
        self._job_orchestrator = job_orchestrator
        self._data_service = data_service
        self._instrument = instrument
        self._instrument_config = instrument_config
        self._config_store = config_store
        # Suppresses per-mutation persistence during composite lifecycle
        # operations (startup replay, shutdown). See ``_suppress_persist``.
        # Read/written only on the IOLoop thread, the sole topology writer,
        # so it needs no lock.
        self._persist_suppressed = False
        # Debounce state for ``_persist_to_store``. Like ``_persist_suppressed``
        # these are touched only on the IOLoop thread and need no lock.
        self._persist_debounce = persist_debounce
        self._persist_pending = False
        self._persist_scheduled = False
        self._plot_data_service = plot_data_service
        self._frame_clock = frame_clock or FrameClock()
        self._on_change = on_change
        self._logger = structlog.get_logger()

        self._grids: dict[GridId, PlotGridConfig] = {}
        self._cell_to_grid: dict[CellId, GridId] = {}
        self._layer_jobs: dict[LayerId, _LayerJobTracker] = {}
        self._layer_to_cell: dict[LayerId, CellId] = {}
        # Bumped by every topology mutator on the IOLoop thread; polled by each
        # session's widgets to detect grid/cell changes (see class docstring).
        self._topology_version: int = 0
        # Guards cross-thread multi-dict reads of the topology mappings; see the
        # class "Threading" docstring for the discipline and lock order.
        self._topology_lock = threading.RLock()
        self._data_subscriptions: dict[LayerId, Any] = {}  # DataSubscriber
        self._layer_resolvers: dict[LayerId, Any] = {}  # LayerId -> TitleResolver
        # Layers whose DataService keys changed since the last flush, bucketed
        # per grid. Filled by ``_mark_layer_dirty`` (any thread ending a
        # DataService transaction), drained by ``flush_frames``.
        self._dirty_layers: dict[GridId, set[LayerId]] = {}
        self._dirty_lock = threading.Lock()

        # Parse templates (requires plotter registry, so must be done here)
        self._templates = self._parse_grid_specs(list(raw_templates))

        # Load persisted configurations
        self._load_from_store()

    def frame_generation(self, grid_id: GridId | None) -> int:
        """Counter advanced once per completed data-burst frame for a grid.

        Returns 0 for ``None`` (e.g. a non-grid tab), so a session showing no
        grid never sees a frame advance. See :class:`FrameClock`.
        """
        if grid_id is None:
            return 0
        return self._frame_clock.generation(grid_id)

    def topology_version(self) -> int:
        """Monotonic counter bumped on every grid/cell/layer topology change.

        Sessions poll this to detect creation, removal, replacement, reorder,
        enable/disable, and cell/layer composition changes, then reconcile
        their widgets. It does *not* advance for pure data flow (frame
        flushes). See the class "Threading" docstring.
        """
        return self._topology_version

    def _bump_topology_version(self) -> None:
        """Advance the topology version. IOLoop-thread only."""
        self._topology_version += 1
        if self._on_change is not None:
            self._on_change()

    @property
    def instrument(self) -> str:
        """The instrument name for this orchestrator."""
        return self._instrument

    @property
    def instrument_config(self) -> Instrument | None:
        """The instrument configuration (if available)."""
        return self._instrument_config

    def get_source_title(self, source_name: str) -> str:
        """Get display title for a source name.

        Falls back to the source name if no instrument config is available
        or no title is defined for the source.
        """
        if self._instrument_config is not None:
            return self._instrument_config.get_source_title(source_name)
        return source_name

    def get_dim_title(self, dim: str) -> str:
        """Get display title for a coord/dim name (axis label).

        Falls back to the dim name itself if no instrument config is available
        or no title is defined for the dim.
        """
        if self._instrument_config is not None:
            return self._instrument_config.get_dim_title(dim)
        return dim

    def add_grid(self, title: str, nrows: int, ncols: int) -> GridId:
        """
        Add a new plot grid.

        Parameters
        ----------
        title
            Display title for the grid.
        nrows
            Number of rows in the grid.
        ncols
            Number of columns in the grid.

        Returns
        -------
        :
            ID of the created grid.
        """
        grid_id = GridId(uuid4())
        grid = PlotGridConfig(title=title, nrows=nrows, ncols=ncols)
        with self._topology_lock:
            self._grids[grid_id] = grid
        self._bump_topology_version()
        self._persist_to_store()
        self._logger.info(
            'Added plot grid %s (%s) with size %dx%d', grid_id, title, nrows, ncols
        )
        return grid_id

    def remove_grid(self, grid_id: GridId) -> None:
        """
        Remove a plot grid and unsubscribe all plots.

        Parameters
        ----------
        grid_id
            ID of the grid to remove.
        """
        if grid_id in self._grids:
            grid = self._grids[grid_id]
            title = grid.title

            # Unsubscribe all layers and clean up mappings
            for cell_id, cell in list(grid.cells.items()):
                self._remove_cell_and_cleanup(grid_id, cell_id, cell)

            with self._topology_lock:
                del self._grids[grid_id]
            self._bump_topology_version()
            self._persist_to_store()
            self._logger.info('Removed plot grid %s (%s)', grid_id, title)

    def move_grid(self, grid_id: GridId, delta: int) -> None:
        """
        Reorder a grid by moving it ``delta`` positions in the grid list.

        Negative delta moves up, positive moves down. No-op if the move
        would place the grid outside the list boundaries.

        Parameters
        ----------
        grid_id
            ID of the grid to move.
        delta
            Number of positions to move (negative=up, positive=down).
        """
        if grid_id not in self._grids:
            return
        keys = list(self._grids.keys())
        current_index = keys.index(grid_id)
        new_index = current_index + delta
        if new_index < 0 or new_index >= len(keys):
            return

        # Rebuild dict in new order
        keys.insert(new_index, keys.pop(current_index))
        with self._topology_lock:
            self._grids = {k: self._grids[k] for k in keys}
        self._bump_topology_version()
        self._persist_to_store()
        self._logger.info('Moved grid %s by %d positions', grid_id, delta)

    def set_grid_enabled(self, grid_id: GridId, *, enabled: bool) -> None:
        """
        Enable or disable a grid.

        Disabled grids remain in the configuration but are hidden from
        the tab bar.

        Parameters
        ----------
        grid_id
            ID of the grid to toggle.
        enabled
            Whether the grid should be visible.
        """
        if grid_id not in self._grids:
            return
        grid = self._grids[grid_id]
        grid.enabled = enabled
        self._persist_to_store()
        self._logger.info('Set grid %s enabled=%s', grid_id, enabled)
        self._bump_topology_version()

    def replace_grid(
        self, grid_id: GridId, title: str, nrows: int, ncols: int
    ) -> GridId:
        """
        Replace a grid with a new empty grid at the same position.

        Tears down all cells/layers of the old grid, then creates a new grid at
        the same position with the given dimensions. The new grid inherits the
        old grid's ``enabled`` state. Bumps the topology version once; sessions
        reconcile the position change on their next poll.

        Parameters
        ----------
        grid_id
            ID of the grid to replace. Must exist.
        title
            Display title for the new grid.
        nrows
            Number of rows in the new grid.
        ncols
            Number of columns in the new grid.

        Returns
        -------
        :
            ID of the newly created grid.

        Raises
        ------
        KeyError
            If ``grid_id`` does not exist.
        """
        old_grid = self._grids[grid_id]
        enabled = old_grid.enabled

        # Find position in ordered dict
        keys = list(self._grids.keys())
        position = keys.index(grid_id)

        # Clean up all cells/layers
        for cell_id, cell in list(old_grid.cells.items()):
            self._remove_cell_and_cleanup(grid_id, cell_id, cell)

        # Create new grid and insert at the same position
        new_grid_id = GridId(uuid4())
        new_grid = PlotGridConfig(
            title=title, nrows=nrows, ncols=ncols, enabled=enabled
        )

        with self._topology_lock:
            del self._grids[grid_id]
            # Rebuild dict with new grid at the original position
            items = list(self._grids.items())
            items.insert(position, (new_grid_id, new_grid))
            self._grids = dict(items)
        self._bump_topology_version()

        self._persist_to_store()
        self._logger.info(
            'Replaced grid %s with %s (%s) at position %d',
            grid_id,
            new_grid_id,
            title,
            position,
        )
        return new_grid_id

    def add_cell(
        self,
        grid_id: GridId,
        geometry: CellGeometry,
        user_title: str | None = None,
    ) -> CellId:
        """
        Add an empty cell to a grid.

        Use :py:meth:`add_layer` to add layers to the cell after creation.

        Parameters
        ----------
        grid_id
            ID of the grid to add the cell to.
        geometry
            Cell geometry (position and size in the grid).
        user_title
            Optional user-defined title for the cell.

        Returns
        -------
        :
            ID of the added cell.

        Raises
        ------
        KeyError
            If the grid does not exist (e.g. removed by another session).
        ValueError
            If the geometry overlaps an existing cell in the grid. Grid cells
            must tile the grid without overlap; overlapping cells would claim
            the same slot for two plots.
        """
        if grid_id not in self._grids:
            raise KeyError(f'Grid {grid_id} no longer exists')
        grid = self._grids[grid_id]
        for existing in grid.cells.values():
            if existing.geometry.overlaps(geometry):
                raise ValueError(
                    f'Cell geometry {geometry} overlaps existing cell '
                    f'{existing.geometry} in grid {grid_id}'
                )
        cell_id = CellId(uuid4())
        cell = PlotCell(geometry=geometry, layers=[], user_title=user_title)
        with self._topology_lock:
            grid.cells[cell_id] = cell
            self._cell_to_grid[cell_id] = grid_id
        self._bump_topology_version()
        return cell_id

    def remove_cell(self, cell_id: CellId) -> None:
        """
        Remove a plot cell (with all its layers) by its unique ID.

        Parameters
        ----------
        cell_id
            ID of the cell to remove.
        """
        if cell_id not in self._cell_to_grid:
            return
        grid_id = self._cell_to_grid[cell_id]
        grid = self._grids[grid_id]
        cell = grid.cells[cell_id]

        self._remove_cell_and_cleanup(grid_id, cell_id, cell)

        self._persist_to_store()
        self._bump_topology_version()

    def set_cell_title(self, cell_id: CellId, title: str | None) -> None:
        """
        Set or clear the user-defined title of a cell.

        Parameters
        ----------
        cell_id
            ID of the cell to rename.
        title
            New user-defined title, or ``None``/empty to clear it and fall back
            to the derived title.
        """
        if cell_id not in self._cell_to_grid:
            return
        grid_id = self._cell_to_grid[cell_id]
        cell = self._grids[grid_id].cells[cell_id]
        cell.user_title = title or None
        self._persist_to_store()
        self._logger.info('Set cell %s title to %r', cell_id, cell.user_title)
        self._bump_topology_version()

    def get_layer_config(self, layer_id: LayerId) -> PlotConfig:
        """
        Get configuration for a layer.

        Parameters
        ----------
        layer_id
            ID of the layer.

        Returns
        -------
        :
            The layer's plot configuration.
        """
        with self._topology_lock:
            cell_id = self._layer_to_cell[layer_id]
            grid_id = self._cell_to_grid[cell_id]
            cell = self._grids[grid_id].cells[cell_id]
            for layer in cell.layers:
                if layer.layer_id == layer_id:
                    return layer.config
        raise KeyError(f'Layer {layer_id} not found in cell {cell_id}')

    def get_cell(self, cell_id: CellId) -> PlotCell:
        """
        Get the configuration for a cell.

        Parameters
        ----------
        cell_id
            ID of the plot cell.

        Returns
        -------
        :
            The plot cell configuration with all layers.
        """
        grid_id = self._cell_to_grid[cell_id]
        return self._grids[grid_id].cells[cell_id]

    def add_layer(self, cell_id: CellId, config: PlotConfig) -> LayerId:
        """
        Add a new layer to an existing cell.

        Parameters
        ----------
        cell_id
            ID of the cell to add the layer to.
        config
            Configuration for the new layer.

        Returns
        -------
        :
            ID of the added layer.

        Raises
        ------
        KeyError
            If the cell does not exist (e.g. removed by another session).
        ValueError
            If the resulting cell would combine a non-overlayable layer (a table
            or a layout-mode plot) with any other layer.
        """
        if cell_id not in self._cell_to_grid:
            raise KeyError(f'Cell {cell_id} no longer exists')
        grid_id = self._cell_to_grid[cell_id]
        cell = self._grids[grid_id].cells[cell_id]

        self._check_overlayable_composition(
            [layer.config for layer in cell.layers] + [config]
        )

        layer_id = LayerId(uuid4())
        layer = Layer(layer_id=layer_id, config=config)
        with self._topology_lock:
            cell.layers.append(layer)
            self._layer_to_cell[layer_id] = cell_id
        self._setup_layer(layer)
        self._refresh_resolvers_for_cell(cell_id)

        return layer_id

    def remove_layer(self, layer_id: LayerId) -> None:
        """
        Remove a layer from its cell.

        If this is the last layer in the cell, the entire cell is removed.

        Parameters
        ----------
        layer_id
            ID of the layer to remove.
        """
        if layer_id not in self._layer_to_cell:
            return
        cell_id = self._layer_to_cell[layer_id]
        grid_id = self._cell_to_grid[cell_id]
        cell = self._grids[grid_id].cells[cell_id]

        # Find and remove the layer
        with self._topology_lock:
            cell.layers = [layer for layer in cell.layers if layer.layer_id != layer_id]

        # Unsubscribe and clean up layer state
        self._cleanup_layer(layer_id)

        # If no layers left, remove the entire cell
        if not cell.layers:
            self.remove_cell(cell_id)
            return

        self._refresh_resolvers_for_cell(cell_id)
        self._persist_to_store()
        self._bump_topology_version()

    def update_layer_config(self, layer_id: LayerId, new_config: PlotConfig) -> None:
        """
        Update a layer's configuration by replacing with a new layer.

        Creates a new layer with a fresh layer_id, which naturally invalidates
        any cached session state (DynamicMaps, Presenters) since they're keyed
        by layer_id. The old layer_id entries in session caches become orphaned
        and are cleaned up when sessions detect they're no longer in PlotDataService.

        Parameters
        ----------
        layer_id
            ID of the layer to update.
        new_config
            New plot configuration.

        Raises
        ------
        KeyError
            If the layer does not exist (e.g. removed by another session).
        """
        if layer_id not in self._layer_to_cell:
            raise KeyError(f'Layer {layer_id} no longer exists')
        cell_id = self._layer_to_cell[layer_id]
        grid_id = self._cell_to_grid[cell_id]
        cell = self._grids[grid_id].cells[cell_id]

        # Generate new layer_id - this naturally invalidates session caches
        new_layer_id = LayerId(uuid4())

        # Find and replace the layer with new identity
        layer_index: int | None = None
        for i, layer in enumerate(cell.layers):
            if layer.layer_id == layer_id:
                layer_index = i
                break

        if layer_index is None:
            raise KeyError(f'Layer {layer_id} not found in cell {cell_id}')

        self._check_overlayable_composition(
            [
                new_config if i == layer_index else layer.config
                for i, layer in enumerate(cell.layers)
            ]
        )

        # Fully clean up old layer (including cell mapping)
        self._cleanup_layer(layer_id, remove_from_cell_mapping=True)

        # Create new layer with new identity
        new_layer = Layer(layer_id=new_layer_id, config=new_config)
        with self._topology_lock:
            cell.layers[layer_index] = new_layer
            self._layer_to_cell[new_layer_id] = cell_id

        # Subscribe new layer to workflow
        self._setup_layer(new_layer)
        self._refresh_resolvers_for_cell(cell_id)

    def _remove_cell_and_cleanup(
        self, grid_id: GridId, cell_id: CellId, cell: PlotCell
    ) -> None:
        """
        Remove a cell and unsubscribe all its layers.

        Parameters
        ----------
        grid_id
            ID of the grid containing the cell.
        cell_id
            ID of the cell to remove.
        cell
            The cell object to remove.
        """
        # Unsubscribe all layers in the cell
        for layer in cell.layers:
            self._cleanup_layer(layer.layer_id)

        # Remove cell from grid and mapping
        grid = self._grids[grid_id]
        with self._topology_lock:
            del grid.cells[cell_id]
            del self._cell_to_grid[cell_id]

    def _cleanup_layer(
        self, layer_id: LayerId, *, remove_from_cell_mapping: bool = True
    ) -> None:
        """
        Tear down a layer's pipeline and clean up state.

        Layer removal is the sole owner of extractor cleanup: unregistering
        the data subscriber recomputes the buffers' retention requirements
        from the surviving subscribers.

        Parameters
        ----------
        layer_id
            ID of the layer to clean up.
        remove_from_cell_mapping
            If True, remove the layer from _layer_to_cell mapping.
            Set to False when the layer is being updated (still in the cell),
            True when removing the layer completely.
        """
        self._layer_jobs.pop(layer_id, None)
        # Popped under the lock, as ``_resubscribe`` swaps it on the ingestion
        # thread.
        with self._topology_lock:
            subscriber = self._data_subscriptions.pop(layer_id, None)
        if subscriber is not None:
            self._data_service.unregister_subscriber(subscriber)
        # Clean up from PlotDataService
        self._plot_data_service.remove(layer_id)
        self._layer_resolvers.pop(layer_id, None)
        if remove_from_cell_mapping:
            with self._topology_lock:
                self._layer_to_cell.pop(layer_id, None)

    def _check_overlayable_composition(self, configs: list[PlotConfig]) -> None:
        """Reject a multi-layer cell that contains a non-overlayable layer.

        Tables and layout-mode plotters produce elements that cannot be fused
        via ``hv.Overlay``, so they must be the sole layer in their cell.
        """
        if len(configs) > 1 and not all(
            self._plotting_controller.is_overlayable(config.plot_name, config.params)
            for config in configs
        ):
            raise ValueError(
                'A table or layout-mode plot cannot share a cell with other '
                'layers; place it in its own cell.'
            )

    def _create_and_register_plotter(
        self, layer_id: LayerId, config: PlotConfig
    ) -> Any | None:
        """
        Create plotter and register with PlotDataService.

        Parameters
        ----------
        layer_id
            ID of the layer to create plotter for.
        config
            Plot configuration containing plot_name and params.

        Returns
        -------
        :
            The created plotter, or None if creation failed.
            On failure, error is logged and PlotDataService is notified.
        """
        try:
            plotter = self._plotting_controller.create_plotter(
                config.plot_name,
                params=config.params,
                on_params_changed=partial(self._store_layer_params, layer_id),
            )
            self._plot_data_service.job_started(layer_id, plotter)
            return plotter
        except Exception:
            error_msg = traceback.format_exc()
            self._logger.exception('Failed to create plotter for layer_id=%s', layer_id)
            self._plot_data_service.error_occurred(layer_id, error_msg)
            return None

    def _store_layer_params(
        self, layer_id: LayerId, params: pydantic.BaseModel
    ) -> None:
        """Store params a plotter rewrote from user interaction, e.g. drawn ROIs.

        Without this the edit would live only in the plotter, and every rebuild
        of it - dashboard restart, layer re-added, new job generation - would
        silently revert to the config-time params.

        Deliberately does not bump the topology version: the plotter and its
        presenters are the source of the change and must survive it.
        """
        try:
            self.get_layer_config(layer_id).params = params
        except KeyError:
            # Layer removed while one of its presenters was still emitting edits.
            return
        self._persist_to_store()

    def _build_title_resolver(self, layer_id: LayerId) -> Any:
        """Build a TitleResolver for a layer, checking cell-level view uniqueness.

        When all non-static layers in the same cell share the same primary view
        and ROI, the view title is already shown on the Y-axis and is stripped
        from the legend label to reduce redundancy. The resolver maps backend
        pydantic field names (which appear in ``DataKey.output_name``) back to
        their owning view's title so legends and axes show user-facing titles,
        followed by the ROI for a layer of one ROI.
        """
        from .plots import TitleResolver, _identity

        config = self.get_layer_config(layer_id)
        registry = self._job_orchestrator.get_workflow_registry()
        spec = registry.get(config.workflow_id)

        cell_id = self._layer_to_cell[layer_id]
        cell = self.get_cell(cell_id)
        primary_views = {
            (layer.config.view_name, layer.config.data_sources[PRIMARY].roi)
            for layer in cell.layers
            if not layer.config.is_static()
        }
        roi = config.data_sources[PRIMARY].roi

        def field_to_view_title(field_name: str) -> str:
            if spec is None:
                return field_name
            for view in spec.get_output_views():
                if field_name in view.fields:
                    return view.title
            return field_name

        output = field_to_view_title if spec is not None else _identity
        return TitleResolver(
            source=self.get_source_title,
            output=output
            if roi is None
            else lambda name: f'{output(name)}, {roi_label(roi)}',
            dim=self.get_dim_title,
            include_output_in_label=len(primary_views) != 1,
        )

    def _refresh_resolvers_for_cell(self, cell_id: CellId) -> None:
        """Rebuild cached TitleResolvers for all layers in a cell.

        Called when cell composition changes (layer added/removed) to keep
        the cell-level ``include_output_in_label`` flag consistent across
        all layers.
        """
        cell = self.get_cell(cell_id)
        if cell is None:
            return
        for layer in cell.layers:
            if layer.layer_id in self._layer_resolvers:
                self._layer_resolvers[layer.layer_id] = self._build_title_resolver(
                    layer.layer_id
                )

    def _mark_layer_dirty(self, layer_id: LayerId) -> None:
        """Record that a layer's input changed; ``flush_frames`` rebuilds it.

        The data-subscriber callback: runs once per update batch on the
        ingestion thread and does no extraction or compute. Dirty flags
        coalesce, so any number of updates between flushes costs one rebuild.

        ``DataService`` notifies from a snapshot of its subscriber list taken
        before the callbacks run, so the UI thread may remove this layer while
        the notification is in flight. The grid lookup therefore tolerates the
        mappings changing underneath it; dropping the mark is correct, since a
        removed layer has no state left for ``flush_frames`` to rebuild.
        """
        try:
            grid_id = self._grid_of_layer(layer_id)
        except KeyError:
            return
        with self._dirty_lock:
            self._dirty_layers.setdefault(grid_id, set()).add(layer_id)

    def _grid_of_layer(self, layer_id: LayerId) -> GridId:
        with self._topology_lock:
            return self._cell_to_grid[self._layer_to_cell[layer_id]]

    def flush_frames(self) -> None:
        """Rebuild each grid's dirty viewed layers, committing per grid.

        Called on the ingestion thread once a burst has drained. Each dirty
        layer with a viewer is rebuilt from a fresh DataService pull; running
        grid-by-grid and committing per grid means a session showing one tab
        sees its frame the moment that grid's layers finish, rather than after
        every other visible tab's compute.

        Dirty flags of layers without viewers are dropped: the 0→1 viewer
        transition rebuilds unconditionally from current DataService content
        (see ``activate_layer``), so nothing is lost.
        """
        with self._dirty_lock:
            buckets = self._dirty_layers
            self._dirty_layers = {}
        for grid_id, layer_ids in buckets.items():
            computed = False
            for layer_id in layer_ids:
                if not self._plot_data_service.has_viewers(layer_id):
                    continue
                computed |= self._pull_and_build(layer_id)
            if computed:
                self._frame_clock.commit(grid_id)

    def activate_layer(self, layer_id: LayerId, token: object, active: bool) -> None:
        """Acquire or release a viewer interest token on a layer.

        While no viewer holds a token, frame flushes skip the layer (no
        extraction or compute for hidden layers); buffering continues. On the
        0→1 transition the layer is rebuilt from a DataService pull,
        synchronously on the caller's thread (the polling thread). This keeps
        the same poll pass's component rebuild seeing fresh
        ``has_cached_state``.
        """
        if self._plot_data_service.set_active(layer_id, token, active):
            self._refresh_layer(layer_id)

    def _refresh_layer(self, layer_id: LayerId) -> None:
        """Rebuild a layer from current DataService content, committing its grid."""
        if not self._pull_and_build(layer_id):
            return
        try:
            grid_id = self._grid_of_layer(layer_id)
        except KeyError:
            # The UI thread removed the layer while we were building; a layer
            # without a cell has nothing to commit.
            return
        self._frame_clock.commit(grid_id)

    def _pull_and_build(self, layer_id: LayerId) -> bool:
        """Pull a layer's data through its extractors and rebuild its plot.

        Returns True if a build ran (also on a failed pull or build, which
        transitions the layer to ERROR and thus still warrants a frame
        commit), False if the layer is gone or its data is not ready.
        """
        with self._topology_lock:
            if layer_id not in self._layer_to_cell:
                return False
            subscriber = self._data_subscriptions.get(layer_id)
        if subscriber is None:
            return False
        snapshot = self._plot_data_service.get(layer_id)
        if snapshot is None or snapshot.plotter is None:
            return False
        try:
            assembled = subscriber.assemble(self._data_service.snapshot(subscriber))
        except Exception:
            error_msg = traceback.format_exc()
            self._logger.exception('Failed to extract data for layer_id=%s', layer_id)
            if self._plot_data_service.get(layer_id) is snapshot:
                self._plot_data_service.error_occurred(layer_id, error_msg)
            return True
        if assembled is None:
            if snapshot.state is LayerState.READY:
                # The data the layer showed is gone, e.g. its ROI was removed.
                # No compute runs without data, so the layer would keep
                # showing its last frame.
                self._reset_layer_presentation(layer_id)
            return False
        self._compute_layer(layer_id, snapshot, assembled)
        return True

    def _compute_layer(
        self,
        layer_id: LayerId,
        snapshot: LayerSnapshot,
        data: dict[str, dict[DataKey, Any]],
    ) -> None:
        """Run ``plotter.compute`` and transition the layer to READY or ERROR.

        ``snapshot`` is the caller's pre-pull capture, carrying the plotter to
        compute on. If the service no longer holds that same snapshot by
        compute end, some transition took effect meanwhile — a job restart
        swapping the plotter, most importantly — and both transitions are
        skipped: the stale result must neither flip the new plotter READY nor
        mark it ERROR. A restart also replaced the layer's subscription and
        re-marked it dirty, so the next flush rebuilds it consistently.

        Thread-agnostic: runs on whatever thread the caller is on — the bg
        ingestion thread when entered via ``flush_frames``, the polling thread
        when entered via ``activate_layer``, the UI thread for setup-time
        static-overlay builds.
        """
        plotter = snapshot.plotter
        if plotter is None:
            raise ValueError(f"Layer {layer_id} has no plotter to compute on")
        try:
            plotter.compute(data, title_resolver=self._layer_resolvers.get(layer_id))
            if self._plot_data_service.get(layer_id) is snapshot:
                self._plot_data_service.data_arrived(layer_id)
        except Exception:
            error_msg = traceback.format_exc()
            self._logger.exception('Failed to compute state for layer_id=%s', layer_id)
            if self._plot_data_service.get(layer_id) is snapshot:
                self._plot_data_service.error_occurred(layer_id, error_msg)

    def _setup_layer(self, layer: Layer) -> None:
        """
        Create a layer's plotter and data pipeline.

        Keys are computable from the plot config alone (stable DataKeys carry
        no job identity), so the pipeline is set up unconditionally at
        add-layer time — no waiting for a workflow job. The initial dirty
        mark pulls whatever the DataService retains under those keys, so a
        layer bound to a stopped workflow renders its last results.

        Branches based on layer type (determined by data sources):

        - **Static overlay** (single data source with empty source_names):
          computed once from params alone, no data pipeline.
        - **Dynamic layers** (single or multiple data sources): pipeline plus
          a run-state tracker consumed by ``sync_job_states``.

        Parameters
        ----------
        layer
            The layer to set up.
        """
        layer_id = layer.layer_id
        config = layer.config

        if config.is_static():
            # Static overlay: built unconditionally (no viewer gate): there is
            # no data subscription to pull from later, and the build is a
            # one-off.
            self._create_and_register_plotter(layer_id, config)
            snapshot = self._plot_data_service.get(layer_id)
            if snapshot is not None and snapshot.plotter is not None:
                # Empty input: a static overlay computes from its params alone.
                self._compute_layer(layer_id, snapshot, {})
                self._frame_clock.commit(self._grid_of_layer(layer_id))
            self._bump_topology_version()
            self._persist_to_store()
            return

        # Job numbers before the resolution: a generation change in between is
        # then seen by ``sync_job_states``, which re-resolves. The tracker is
        # registered last, so ``sync_job_states`` never sees the layer without
        # the subscription that matches its ``resolved``.
        workflow_ids = tuple(
            dict.fromkeys(ds.workflow_id for ds in config.data_sources.values())
        )
        job_numbers = self._current_job_numbers(workflow_ids)
        resolved_data_sources = self._resolve_data_sources(config)

        plotter = self._create_and_register_plotter(layer_id, config)
        if plotter is not None:
            self._layer_resolvers[layer_id] = self._build_title_resolver(layer_id)
            # Updates mark the layer dirty; flush_frames pulls and rebuilds. The
            # immediate mark covers retained data already present, so the plot
            # shows without waiting for a delta.
            try:
                self._data_subscriptions[layer_id] = self._subscribe(
                    layer_id, config, resolved_data_sources
                )
                self._mark_layer_dirty(layer_id)
            except Exception:
                error_msg = traceback.format_exc()
                self._logger.exception(
                    'Failed to set up data pipeline for layer_id=%s', layer_id
                )
                self._plot_data_service.error_occurred(layer_id, error_msg)
            else:
                if any(n is None for n in job_numbers):
                    self._plot_data_service.job_stopped(layer_id)
        self._layer_jobs[layer_id] = _LayerJobTracker(
            workflow_ids=workflow_ids,
            job_numbers=job_numbers,
            resolved=resolved_data_sources,
        )

        # Sessions poll PlotDataService for state; the version bump makes them
        # reconcile the new cell/layer composition.
        self._bump_topology_version()
        self._persist_to_store()

    def _resolve_data_sources(
        self, config: PlotConfig
    ) -> dict[str, ResolvedDataSource]:
        """Resolve a layer's data sources against the current jobs' params."""
        return _build_resolved_data_sources(
            config, self._job_orchestrator.get_workflow_registry(), self._job_params
        )

    def _job_params(self, workflow_id: WorkflowId) -> dict[str, Mapping[str, Any]]:
        """Params of a workflow's jobs by source name.

        Those of the active job, else those the next start runs. With no
        active job, the staged params are usually those of the stopped job
        whose data the dashboard retains.
        """
        configs = self._job_orchestrator.get_active_config(
            workflow_id
        ) or self._job_orchestrator.get_staged_config(workflow_id)
        return {name: job_config.params for name, job_config in configs.items()}

    def _subscribe(
        self,
        layer_id: LayerId,
        config: PlotConfig,
        resolved_data_sources: dict[str, ResolvedDataSource],
    ) -> Any:
        """Register a data subscriber marking the layer dirty on every update."""
        keys_by_role, temporality = _build_subscription_keys(resolved_data_sources)
        return self._plotting_controller.setup_pipeline(
            keys_by_role=keys_by_role,
            plot_name=config.plot_name,
            params=config.params,
            on_update=lambda: self._mark_layer_dirty(layer_id),
            temporality=temporality,
            select_by_role={
                role: partial(select_roi, roi=ds.roi)
                for role, ds in config.data_sources.items()
                if ds.roi is not None
            },
        )

    def _resubscribe(
        self,
        layer_id: LayerId,
        config: PlotConfig,
        resolved_data_sources: dict[str, ResolvedDataSource],
    ) -> None:
        """Replace a layer's data subscriber with one on re-resolved fields.

        Runs on the ingestion thread while the UI thread may remove the layer.
        The swap happens under the topology lock and only if the layer still
        holds a subscriber, so exactly one of the two survives. A layer whose
        new pipeline fails to set up keeps no subscriber and shows the error.
        """
        error_msg = None
        try:
            subscriber = self._subscribe(layer_id, config, resolved_data_sources)
        except Exception:
            error_msg = traceback.format_exc()
            self._logger.exception(
                'Failed to set up data pipeline for layer_id=%s', layer_id
            )
            subscriber = None
        with self._topology_lock:
            previous = self._data_subscriptions.pop(layer_id, None)
            if previous is not None and subscriber is not None:
                self._data_subscriptions[layer_id] = subscriber
        if previous is None:
            # The UI thread removed the layer meanwhile.
            if subscriber is not None:
                self._data_service.unregister_subscriber(subscriber)
            return
        self._data_service.unregister_subscriber(previous)
        if error_msg is not None:
            self._plot_data_service.error_occurred(layer_id, error_msg)
        else:
            self._mark_layer_dirty(layer_id)

    def _current_job_numbers(
        self, workflow_ids: tuple[WorkflowId, ...]
    ) -> tuple[JobNumber | None, ...]:
        return tuple(
            self._job_orchestrator.get_active_job_number(w) for w in workflow_ids
        )

    def sync_job_states(self) -> None:
        """Drive layer lifecycle state from polled workflow run-state.

        Called from the orchestrator update loop (before ``flush_frames``),
        replacing per-commit callbacks. For each layer, the active job
        numbers of its workflows are compared against the last observed:

        - changed and all running → a new generation was committed (its
          buffers were cleared at commit): re-resolve the layer's fields,
          since an ``'auto'`` spectral axis follows the new jobs' coordinate
          mode, and resubscribe if they changed. Then reset the layer
          presentation so the stale frame is not shown.
        - changed and not all running → the workflow stopped: freeze the
          layer (retained data stays displayed).

        A commit immediately followed by a stop within one poll interval is
        observed as a stop, retaining the pre-commit frame instead of the
        cleared buffers' blank; accepted as unreachable in practice.
        """
        for layer_id, tracker in list(self._layer_jobs.items()):
            job_numbers = self._current_job_numbers(tracker.workflow_ids)
            if job_numbers == tracker.job_numbers:
                continue
            was_running = all(n is not None for n in tracker.job_numbers)
            tracker.job_numbers = job_numbers
            if all(n is not None for n in job_numbers):
                self._follow_new_generation(layer_id, tracker)
            elif was_running:
                self._plot_data_service.job_stopped(layer_id)

    def _follow_new_generation(
        self, layer_id: LayerId, tracker: _LayerJobTracker
    ) -> None:
        """Re-resolve a layer's fields for a new generation and reset it."""
        try:
            config = self.get_layer_config(layer_id)
        except KeyError:
            # Layer removed on the UI thread while this poll pass was running.
            return
        resolved = self._resolve_data_sources(config)
        if resolved != tracker.resolved:
            tracker.resolved = resolved
            if layer_id in self._data_subscriptions:
                self._resubscribe(layer_id, config, resolved)
        self._reset_layer_presentation(layer_id)

    def _reset_layer_presentation(self, layer_id: LayerId) -> None:
        """Give a layer a fresh plotter when its data starts over.

        This is the case on a generation change and when the data a layer
        showed is gone, e.g. because its ROI was removed. The commit that
        started the new generation cleared the workflow's buffers; without a
        reset the layer would keep showing the previous generation's last
        frame. Replacing the plotter drives the layer to WAITING_FOR_DATA
        (blank until new data arrives) and deliberately resets
        plotter-internal accumulation such as autoscale ranges. The data
        pipeline is untouched: extractors and keys are generation-independent.
        """
        if layer_id not in self._data_subscriptions:
            # Setup failed for this layer: without a data subscription no data
            # can ever arrive, so a fresh plotter would drive the layer to a
            # permanently blank WAITING_FOR_DATA and hide the ERROR state.
            return
        try:
            config = self.get_layer_config(layer_id)
        except KeyError:
            # Layer removed on the UI thread while this poll pass was running.
            return
        self._create_and_register_plotter(layer_id, config)

    def _validate_params(
        self, plot_name: str, params: dict[str, Any]
    ) -> pydantic.BaseModel | None:
        """
        Validate params dict against the plotter's spec.

        Returns validated model, or None if plotter is unknown (cell should be skipped).
        Falls back to default-constructed model if validation fails.

        Parameters
        ----------
        plot_name
            Name of the plotter.
        params
            Parameters dict to validate.

        Returns
        -------
        :
            Validated params model, or None if plotter is unknown.
        """
        try:
            spec = self._plotting_controller.get_spec(plot_name)
        except KeyError:
            self._logger.warning('Skipping cell with unknown plotter %s', plot_name)
            return None

        try:
            return spec.params(**params)
        except Exception:
            self._logger.warning(
                'Params validation failed for plotter %s, using defaults', plot_name
            )
            return spec.params()

    def parse_raw_cell(self, cell_data: dict[str, Any]) -> PlotCell | None:
        """
        Parse a raw cell dict into a typed PlotCell.

        Use this to convert cells from templates or persisted configurations
        into typed objects that can be passed to :py:meth:`add_cell`.

        Parameters
        ----------
        cell_data
            Cell configuration dict with 'geometry' and 'layers'. Each layer
            must contain: data_sources (dict keyed by role), plot_name, and
            optionally params.

        Returns
        -------
        :
            Parsed PlotCell, or None if all plotters are unknown (cell skipped).
        """
        geometry = CellGeometry(
            row=cell_data['geometry']['row'],
            col=cell_data['geometry']['col'],
            row_span=cell_data['geometry']['row_span'],
            col_span=cell_data['geometry']['col_span'],
        )

        layers: list[Layer] = []
        for layer_data in cell_data['layers']:
            layer = self._parse_raw_layer(layer_data)
            if layer is not None:
                layers.append(layer)

        if not layers:
            return None

        return PlotCell(
            geometry=geometry,
            layers=layers,
            user_title=cell_data.get('user_title'),
        )

    def _parse_raw_layer(self, layer_data: dict[str, Any]) -> Layer | None:
        """
        Parse a raw layer dict into a typed Layer.

        Parameters
        ----------
        layer_data
            Layer configuration dict. Must contain 'plot_name' and
            'data_sources' (dict keyed by role: primary, x_axis, ...).

        Returns
        -------
        :
            Parsed Layer with a new LayerId, or None if the plotter is unknown.
        """
        plot_name = layer_data['plot_name']

        # Validate params, skipping layers with unknown plotters
        params = self._validate_params(plot_name, layer_data.get('params', {}))
        if params is None:
            return None

        data_sources: dict[str, DataSourceConfig] = {
            role: DataSourceConfig(
                workflow_id=WorkflowId.from_string(ds['workflow_id']),
                source_names=ds['source_names'],
                view_name=ds['view_name'],
                roi=ds.get('roi'),
            )
            for role, ds in layer_data['data_sources'].items()
        }

        config = PlotConfig(
            data_sources=data_sources,
            plot_name=plot_name,
            params=params,
        )

        return Layer(layer_id=LayerId(uuid4()), config=config)

    def get_available_templates(self) -> list[GridSpec]:
        """
        Get available grid templates.

        Templates are parsed from raw YAML during initialization and cached.
        Use these to populate template selectors in the UI.

        Returns
        -------
        :
            List of validated GridSpec objects. Empty if no templates were
            provided or all templates failed to parse.
        """
        return list(self._templates)

    def _parse_grid_specs(self, raw_specs: list[dict[str, Any]]) -> list[GridSpec]:
        """
        Parse raw grid dicts into validated GridSpec objects.

        Validates cells using the plotter registry. Cells with unknown plotters
        are skipped (logged as warnings).

        Parameters
        ----------
        raw_specs
            List of raw grid dicts from template files or persisted configurations.

        Returns
        -------
        :
            List of validated GridSpec objects.
        """
        specs: list[GridSpec] = []

        for raw in raw_specs:
            spec = self._parse_single_spec(raw)
            if spec is not None:
                specs.append(spec)

        return specs

    def _parse_single_spec(self, raw: dict[str, Any]) -> GridSpec | None:
        """
        Parse a single raw dict into a GridSpec.

        Parameters
        ----------
        raw
            Raw grid dict.

        Returns
        -------
        :
            GridSpec if parsing succeeded, None otherwise.
        """
        try:
            # Use title as display name, falling back to 'Untitled'
            name = raw.get('title', 'Untitled')

            # Parse cells using orchestrator's validation
            raw_cells = raw.get('cells', [])
            cells = []
            for cell_data in raw_cells:
                parsed = self.parse_raw_cell(cell_data)
                if parsed is not None:
                    cells.append(parsed)
            reject_overlapping_cells(c.geometry for c in cells)

            return GridSpec(
                name=name,
                title=raw.get('title', name),
                description=raw.get('description', ''),
                nrows=raw.get('nrows', 3),
                ncols=raw.get('ncols', 3),
                cells=tuple(cells),
                enabled=raw.get('enabled', True),
            )

        except Exception:
            self._logger.exception(
                'Failed to parse grid spec: %s', raw.get('title', 'unknown')
            )
            return None

    def serialize_grid(self, grid_id: GridId) -> dict[str, Any]:
        """
        Serialize a single grid configuration for export.

        The returned dict is suitable for saving as a YAML grid template
        that can be loaded later via :py:meth:`_parse_single_spec`.

        Parameters
        ----------
        grid_id
            ID of the grid to serialize.

        Returns
        -------
        :
            Grid configuration dict. UUIDs are not included as they are
            runtime identity handles with no cross-session significance.

        Raises
        ------
        KeyError
            If grid_id is not found.
        """
        grid = self._grids[grid_id]
        result: dict[str, Any] = {
            'title': grid.title,
            'nrows': grid.nrows,
            'ncols': grid.ncols,
            'cells': [self._serialize_cell(cell) for cell in grid.cells.values()],
        }
        if not grid.enabled:
            result['enabled'] = False
        return result

    def _serialize_grids(self) -> list[dict[str, Any]]:
        """
        Serialize all grids to list for persistence.

        Returns
        -------
        :
            List of grid configurations. UUIDs are not persisted as they are
            runtime identity handles with no cross-session significance.
        """
        return [self.serialize_grid(grid_id) for grid_id in self._grids]

    def _serialize_cell(self, cell: PlotCell) -> dict[str, Any]:
        """Serialize a single cell to dict format."""
        result: dict[str, Any] = {
            'geometry': {
                'row': cell.geometry.row,
                'col': cell.geometry.col,
                'row_span': cell.geometry.row_span,
                'col_span': cell.geometry.col_span,
            },
            'layers': [self._serialize_layer(layer) for layer in cell.layers],
        }
        if cell.user_title is not None:
            result['user_title'] = cell.user_title
        return result

    def _serialize_layer(self, layer: Layer) -> dict[str, Any]:
        """Serialize a single layer to dict format."""
        config = layer.config
        return {
            'data_sources': {
                role: _serialize_data_source(ds)
                for role, ds in config.data_sources.items()
            },
            'plot_name': config.plot_name,
            'params': config.params.model_dump(mode='json'),
        }

    def _load_from_store(self) -> None:
        """Load plot grid configurations from config store."""
        if self._config_store is None:
            return

        try:
            data = self._config_store.get('plot_grids')
            if data is None:
                self._logger.debug('No persisted plot grids found in store')
                return

            # Parse stored configs as GridSpecs (same parser as templates)
            raw_grids = data.get('grids', [])
            specs = self._parse_grid_specs(raw_grids)

            # Apply each spec through the normal API. Persistence is suppressed:
            # the mutators would otherwise write partial state after every step,
            # so an exception partway through replay would truncate the store to
            # whatever was applied before the crash, losing the remaining tabs
            # even on a clean restart.
            with self._suppress_persist():
                for spec in specs:
                    grid_id = self.add_grid(spec.title, spec.nrows, spec.ncols)
                    for cell in spec.cells:
                        cell_id = self.add_cell(
                            grid_id, cell.geometry, user_title=cell.user_title
                        )
                        for layer in cell.layers:
                            self.add_layer(cell_id, layer.config)
                    if not spec.enabled:
                        self.set_grid_enabled(grid_id, enabled=False)

            self._logger.info('Loaded %d plot grids from store', len(specs))
        except Exception:
            self._logger.exception('Failed to load plot grids from store')

    @contextmanager
    def _suppress_persist(self) -> Iterator[None]:
        """
        Suppress per-mutation persistence within the block.

        Composite lifecycle operations (startup replay, shutdown) drive the
        normal single-step mutators, each of which persists the *whole*
        in-memory state. Persisting those intermediate states is what lets a
        partially-applied replay truncate the saved layout, or a shutdown
        overwrite it with ``{'grids': []}``. Inside this block every
        ``_persist_to_store`` call is a no-op, so the store is never written
        while the in-memory model is mid-transition.

        Persistence is suppressed, not deferred: nothing is written on exit.
        The model was just built from the store (replay) or is being torn down
        (shutdown), so the last committed layout is exactly what should
        survive. If the block raises, the store is likewise left untouched,
        preserving the full saved layout for the next attempt.
        """
        was_suppressed = self._persist_suppressed
        self._persist_suppressed = True
        try:
            yield
        finally:
            self._persist_suppressed = was_suppressed

    def _persist_to_store(self) -> None:
        """Mark the layout as needing a write, coalescing a burst into one.

        A write serializes every grid, cell and layer of the dashboard, which
        costs roughly a millisecond per KiB of stored config on the loop that
        serves all sessions. Mutators therefore only mark the layout dirty
        here; ``_flush_persist`` does the work once per debounce window. A
        user dragging an ROI around -- one edit event per gesture, each
        rewriting the layer's params -- pays for one write per window rather
        than one per gesture.

        With no loop running there is nothing to defer onto and nothing else
        contending for the thread, so the write happens inline. That is how
        layouts are built outside a server, in tests and screenshot runs.
        """
        if self._config_store is None or self._persist_suppressed:
            return

        self._persist_pending = True
        if self._persist_scheduled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._flush_persist()
            return
        self._persist_scheduled = True
        loop.call_later(self._persist_debounce, self._flush_persist)

    def _flush_persist(self) -> None:
        """Write the layout to the config store if a mutation marked it dirty.

        Never runs while persistence is suppressed: both suppressing blocks
        (startup replay, shutdown) are synchronous, so the loop cannot get a
        turn inside them. ``shutdown`` flushes before it suppresses, leaving
        nothing pending for the scheduled callback to write after teardown.
        """
        self._persist_scheduled = False
        if not self._persist_pending or self._config_store is None:
            return
        self._persist_pending = False

        try:
            serialized = self._serialize_grids()
            self._config_store['plot_grids'] = {'grids': serialized}
            self._logger.debug('Persisted %d plot grids to store', len(self._grids))
        except Exception as e:
            self._logger.error('Failed to persist plot grids: %s', e)

    def peek_grid(self, grid_id: GridId) -> PlotGridConfig | None:
        """
        Get a read-only view of a plot grid configuration without copying.

        Returns the internal grid object directly. Callers must not modify
        the returned object.

        Parameters
        ----------
        grid_id
            ID of the grid to retrieve.

        Returns
        -------
        :
            Plot grid configuration if found, None otherwise.
        """
        return self._grids.get(grid_id)

    def get_grid(self, grid_id: GridId) -> PlotGridConfig | None:
        """
        Get a plot grid configuration.

        Parameters
        ----------
        grid_id
            ID of the grid to retrieve.

        Returns
        -------
        :
            Deep copy of plot grid configuration if found, None otherwise.
            Safe to modify without affecting internal state.
        """
        grid = self._grids.get(grid_id)
        return copy.deepcopy(grid) if grid is not None else None

    def get_all_grids(self) -> dict[GridId, PlotGridConfig]:
        """
        Get all plot grid configurations.

        Returns
        -------
        :
            Deep copy of dictionary mapping grid IDs to configurations.
            Safe to modify without affecting internal state.
        """
        return copy.deepcopy(self._grids)

    def shutdown(self) -> None:
        """
        Shutdown the orchestrator and unsubscribe from all workflows.

        This removes all grids and unsubscribes from all workflow notifications.
        Call this method when the orchestrator is no longer needed to prevent
        memory leaks.
        """
        # Write out anything a mutation left pending: after the teardown below
        # there is no layout left to write, and the deferred flush would find
        # an empty model.
        self._flush_persist()

        # Remove all grids (which unsubscribes all plots). Persistence is
        # suppressed so tearing down the in-memory model does not overwrite the
        # saved layout with an empty one; the last committed layout must
        # survive to the next session.
        grid_ids = list(self._grids.keys())
        with self._suppress_persist():
            for grid_id in grid_ids:
                self.remove_grid(grid_id)

        self._logger.info('PlotOrchestrator shutdown complete')
