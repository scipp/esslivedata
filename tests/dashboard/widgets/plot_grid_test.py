# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import holoviews as hv
import numpy as np
import panel as pn
import pytest

from ess.livedata.dashboard.plot_orchestrator import CellGeometry
from ess.livedata.dashboard.widgets.plot_grid import PlotGrid


def make_grid(
    nrows: int,
    ncols: int,
    callback: 'FakeCallback',
    topology: list[CellGeometry],
) -> PlotGrid:
    """PlotGrid consulting ``topology`` for occupancy, as PlotGridTabs wires it.

    ``topology`` stands in for the orchestrator's grid config, the authority
    on which positions are occupied; ``insert_plot_from_callback`` appends to
    it before inserting, mirroring add_cell-then-insert in production.
    """
    return PlotGrid(
        nrows=nrows,
        ncols=ncols,
        plot_request_callback=callback,
        occupied_geometries=lambda: topology,
    )


class FakeCallback:
    """Fake callback for testing plot requests."""

    def __init__(self, side_effect: Exception | None = None) -> None:
        self.call_count = 0
        self.calls: list = []
        self._side_effect = side_effect

    def __call__(self, *args, **kwargs) -> None:
        self.call_count += 1
        self.calls.append((args, kwargs))
        if self._side_effect is not None:
            raise self._side_effect

    def reset(self) -> None:
        self.call_count = 0
        self.calls.clear()

    def assert_called_once(self) -> None:
        assert self.call_count == 1, f"Expected 1 call, got {self.call_count}"

    def assert_not_called(self) -> None:
        assert self.call_count == 0, f"Expected 0 calls, got {self.call_count}"

    def get_last_call_args(self) -> tuple:
        """Get the positional arguments from the last call."""
        if not self.calls:
            raise ValueError("No calls recorded")
        return self.calls[-1][0]


@pytest.fixture
def mock_plot() -> hv.DynamicMap:
    """Create a mock HoloViews DynamicMap for testing."""

    def create_curve(x_range):
        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.sin(x)
        return hv.Curve((x, y))

    return hv.DynamicMap(create_curve, kdims=['x_range']).redim.range(x_range=(0, 10))


@pytest.fixture
def mock_callback() -> FakeCallback:
    """Create a fake callback for plot requests."""
    return FakeCallback()


def _is_tool_button(button: pn.widgets.Button) -> bool:
    """Check if a button is a tool button (has SVG icon)."""
    return button.icon is not None and button.icon.startswith('<svg')


def get_cell_button(grid: PlotGrid, row: int, col: int) -> pn.widgets.Button | None:
    """
    Get the empty cell button widget from a grid cell.

    Returns None if cell is not a simple empty cell (e.g., contains a plot).
    """
    try:
        cell = grid.panel[row, col]  # type: ignore[index]
        if isinstance(cell, pn.Column) and len(cell) > 0:
            first_item = cell[0]
            if isinstance(first_item, pn.widgets.Button):
                # Check if this is a tool button (SVG icon) - indicates a plot cell
                if _is_tool_button(first_item):
                    # This is a plot cell with a close button
                    return None
                # This is an empty cell button
                return first_item
    except (KeyError, IndexError):
        pass
    return None


def simulate_click(grid: PlotGrid, row: int, col: int) -> None:
    """Simulate a user clicking on a grid cell by triggering button's click event.

    This simulates a standard left-click interaction with the button.
    """
    button = get_cell_button(grid, row, col)
    if button is None:
        msg = f"Cannot click cell ({row}, {col}): no clickable button found"
        raise ValueError(msg)
    if button.disabled:  # type: ignore[truthy-bool]
        msg = f"Cannot click cell ({row}, {col}): button is disabled"
        raise ValueError(msg)
    # Trigger the click event by incrementing clicks parameter
    button.param.trigger('clicks')


def is_cell_occupied(grid: PlotGrid, row: int, col: int) -> bool:
    """
    Check if a cell contains a plot (observable behavior).

    A cell is considered occupied if it doesn't have a simple button widget.
    """
    return get_cell_button(grid, row, col) is None


def find_close_button(grid: PlotGrid, row: int, col: int) -> pn.widgets.Button | None:
    """Find the close button within a plot cell."""
    try:
        cell = grid.panel[row, col]  # type: ignore[index]
        if isinstance(cell, pn.Column):
            for item in cell:
                if isinstance(item, pn.widgets.Button) and _is_tool_button(item):
                    return item
    except (KeyError, IndexError):
        pass
    return None


def count_occupied_cells(grid: PlotGrid) -> int:
    """Count how many cell positions contain plots."""
    count = 0
    # We need to know grid dimensions - we can infer from the panel
    # Panel GridSpec doesn't expose nrows/ncols directly, but we can check
    # We'll need to iterate over what we expect based on initialization
    # This is a bit tricky without accessing private attributes
    # For now, let's just try reasonable ranges
    for row in range(10):  # Assume max 10 rows
        for col in range(10):  # Assume max 10 cols
            if is_cell_occupied(grid, row, col):
                count += 1
    return count


def insert_plot_from_callback(
    grid: PlotGrid,
    callback: FakeCallback,
    plot: hv.DynamicMap,
    topology: list[CellGeometry],
) -> None:
    """
    Insert a plot at the region captured by the callback.

    This mimics the workflow used by PlotGridTabs: the region enters topology
    (``add_cell``) and the widget is inserted at it. The close button removes
    both again, like a topology removal followed by the widget sweep.

    Parameters
    ----------
    grid:
        The PlotGrid instance.
    callback:
        The FakeCallback that captured the region arguments.
    plot:
        The HoloViews DynamicMap to insert.
    topology:
        The occupancy list the grid consults (see ``make_grid``).
    """
    # Get region from last callback invocation
    try:
        (geometry,) = callback.get_last_call_args()
    except ValueError:
        # No callback was made, nothing to insert
        return

    # Create plot widget similar to PlotGridTabs._create_plot_widget
    # Use .layout to preserve widgets for DynamicMaps with kdims
    plot_pane_wrapper = pn.pane.HoloViews(plot, sizing_mode='stretch_both')
    plot_pane = plot_pane_wrapper.layout

    # Create close button using the helper from plot_widgets module
    from ess.livedata.dashboard.widgets.plot_widgets import (
        ButtonStyles,
        create_tool_button,
    )

    def on_close() -> None:
        topology.remove(geometry)
        grid.remove_widget_at(geometry)

    close_button = create_tool_button(
        icon_name='x',
        button_color=ButtonStyles.DANGER_RED,
        hover_color='rgba(220, 53, 69, 0.1)',
        on_click_callback=on_close,
    )

    widget = pn.Column(
        close_button,
        plot_pane,
        sizing_mode='stretch_both',
        styles={'position': 'relative'},
    )

    # Region enters topology first, then the widget is inserted at it.
    topology.append(geometry)
    grid.insert_widget_at(geometry, widget)


class TestPlotGridInitialization:
    def test_grid_has_panel_property(self, mock_callback: FakeCallback) -> None:
        grid = make_grid(2, 2, mock_callback, [])
        assert grid.panel is not None
        assert isinstance(grid.panel, pn.GridSpec)

    def test_grid_starts_with_empty_clickable_cells(
        self, mock_callback: FakeCallback
    ) -> None:
        grid = make_grid(2, 2, mock_callback, [])

        # All cells should have clickable buttons
        for row in range(2):
            for col in range(2):
                button = get_cell_button(grid, row, col)
                assert button is not None, f"Cell ({row}, {col}) should have a button"
                assert (
                    not button.disabled  # type: ignore[truthy-bool]
                ), f"Cell ({row}, {col}) should be enabled"

    def test_empty_cells_carry_position_hooks(
        self, mock_callback: FakeCallback
    ) -> None:
        # Committed automation contract: the click-to-place gesture is addressed
        # by grid position, and only ever lands on a cell that is still empty.
        grid = make_grid(2, 2, mock_callback, [])

        for row in range(2):
            for col in range(2):
                button = get_cell_button(grid, row, col)
                assert button is not None
                assert 'lt-empty-cell' in button.css_classes
                assert f'lt-empty-cell-r{row}c{col}' in button.css_classes


class TestCellSelection:
    def test_single_cell_selection_triggers_callback(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        # First click should not trigger callback
        simulate_click(grid, 1, 1)
        mock_callback.assert_not_called()

        # Second click on same cell should trigger callback
        simulate_click(grid, 1, 1)
        mock_callback.assert_called_once()

        # Complete the deferred insertion
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Cell should now contain a plot
        assert is_cell_occupied(grid, 1, 1)

    def test_rectangular_region_selection(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(4, 4, mock_callback, topology)

        # Click two corners of a region
        simulate_click(grid, 0, 0)
        simulate_click(grid, 1, 2)

        mock_callback.assert_called_once()

        # Complete the deferred insertion
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # All cells in the 2x3 region should be occupied
        assert is_cell_occupied(grid, 0, 0)
        assert is_cell_occupied(grid, 0, 1)
        assert is_cell_occupied(grid, 0, 2)
        assert is_cell_occupied(grid, 1, 0)
        assert is_cell_occupied(grid, 1, 1)
        assert is_cell_occupied(grid, 1, 2)

        # Cells outside region should be empty
        assert not is_cell_occupied(grid, 2, 0)
        assert not is_cell_occupied(grid, 0, 3)

    def test_selection_works_regardless_of_click_order(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(4, 4, mock_callback, topology)

        # Click bottom-right first, then top-left
        simulate_click(grid, 2, 2)
        simulate_click(grid, 1, 1)

        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Should still create a 2x2 region
        assert is_cell_occupied(grid, 1, 1)
        assert is_cell_occupied(grid, 1, 2)
        assert is_cell_occupied(grid, 2, 1)
        assert is_cell_occupied(grid, 2, 2)

    def test_first_click_changes_cell_appearance(
        self, mock_callback: FakeCallback
    ) -> None:
        grid = make_grid(3, 3, mock_callback, [])

        # Get initial button state
        button_before = get_cell_button(grid, 0, 0)
        initial_label = button_before.label if button_before else None

        # Click the cell
        simulate_click(grid, 0, 0)

        # Button should now show different label
        button_after = get_cell_button(grid, 0, 0)
        new_label = button_after.label if button_after else None

        assert initial_label != new_label
        assert new_label is not None
        assert '1x1' in new_label  # type: ignore[operator]


class TestPlotInsertion:
    def test_multiple_plots_can_be_inserted(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        # Insert first plot
        simulate_click(grid, 0, 0)
        simulate_click(grid, 0, 0)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Insert second plot
        simulate_click(grid, 2, 2)
        simulate_click(grid, 2, 2)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Both cells should be occupied
        assert is_cell_occupied(grid, 0, 0)
        assert is_cell_occupied(grid, 2, 2)

    def test_inserted_plot_has_close_button(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        simulate_click(grid, 1, 1)
        simulate_click(grid, 1, 1)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Should be able to find a close button
        close_button = find_close_button(grid, 1, 1)
        assert close_button is not None


class TestPlotRemoval:
    def test_clicking_close_button_removes_plot(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        # Insert plot
        simulate_click(grid, 0, 0)
        simulate_click(grid, 1, 1)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Verify plot is there
        assert is_cell_occupied(grid, 0, 0)

        # Click close button
        close_button = find_close_button(grid, 0, 0)
        assert close_button is not None
        close_button.param.trigger('clicks')

        # Cells should now be empty and clickable again
        assert not is_cell_occupied(grid, 0, 0)
        assert not is_cell_occupied(grid, 1, 1)
        assert get_cell_button(grid, 0, 0) is not None
        assert get_cell_button(grid, 1, 1) is not None

    def test_removed_cells_become_selectable_again(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        # Insert and remove plot
        simulate_click(grid, 1, 1)
        simulate_click(grid, 1, 1)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        close_button = find_close_button(grid, 1, 1)
        assert close_button is not None
        close_button.param.trigger('clicks')

        mock_callback.reset()

        # Should be able to select the cell again
        simulate_click(grid, 1, 1)
        simulate_click(grid, 1, 1)

        assert mock_callback.call_count == 1

        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)
        assert is_cell_occupied(grid, 1, 1)


class TestBatch:
    @pytest.fixture
    def updates(self, grid_2x2) -> list:
        updates: list = []
        grid_2x2.panel.param.watch(updates.append, 'objects')
        return updates

    @pytest.fixture
    def grid_2x2(self) -> PlotGrid:
        return make_grid(2, 2, FakeCallback(), [])

    @staticmethod
    def _at(row: int, col: int, *, col_span: int = 1) -> CellGeometry:
        return CellGeometry(row=row, col=col, row_span=1, col_span=col_span)

    def test_several_changes_are_one_update(self, grid_2x2, updates):
        wide, small = pn.Column(), pn.Column()

        with grid_2x2.batch():
            grid_2x2.insert_widget_at(self._at(0, 0, col_span=2), wide)
            grid_2x2.insert_widget_at(self._at(1, 0), small)
            assert updates == []

        assert len(updates) == 1
        objects = grid_2x2.panel.objects
        assert objects[0, 0, 1, 2] is wide
        assert objects[1, 0, 2, 1] is small
        assert set(objects) == {(0, 0, 1, 2), (1, 0, 2, 1), (1, 1, 2, 2)}

    def test_single_change_is_one_update(self, grid_2x2, updates):
        grid_2x2.insert_widget_at(self._at(0, 0), pn.Column())

        assert len(updates) == 1

    def test_batch_without_changes_is_no_update(self, grid_2x2, updates):
        with grid_2x2.batch():
            pass

        assert updates == []

    def test_changes_before_a_failure_are_shown(self, grid_2x2):
        widget = pn.Column()

        def insert_then_fail() -> None:
            with grid_2x2.batch():
                grid_2x2.insert_widget_at(self._at(0, 0), widget)
                raise RuntimeError('later cell')

        with pytest.raises(RuntimeError, match='later cell'):
            insert_then_fail()

        assert grid_2x2.panel.objects[0, 0, 1, 1] is widget


class TestOverlapPrevention:
    def test_cannot_select_overlapping_region(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(4, 4, mock_callback, topology)

        # Insert plot at (1, 1) to (2, 2)
        simulate_click(grid, 1, 1)
        simulate_click(grid, 2, 2)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # Start new selection at (0, 0)
        simulate_click(grid, 0, 0)

        # Cell (1, 1) should now be disabled (since it would overlap)
        button = get_cell_button(grid, 1, 1)
        # Button should be None because that cell is occupied
        assert button is None

    def test_non_overlapping_regions_can_be_selected(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(4, 4, mock_callback, topology)

        # Insert plot at (1, 1) to (2, 2)
        simulate_click(grid, 1, 1)
        simulate_click(grid, 2, 2)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        mock_callback.reset()

        # Should be able to select non-overlapping regions
        simulate_click(grid, 0, 0)
        simulate_click(grid, 0, 0)
        mock_callback.assert_called_once()

        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)
        assert is_cell_occupied(grid, 0, 0)


class TestTopologyOccupancy:
    """Occupancy comes from topology, not inserted widgets (#1219).

    A position occupied in topology can still render an empty-cell button in
    this session (another session added the cell between polls). Such
    positions must not accept clicks nor count as available.
    """

    def test_click_on_stale_empty_cell_is_ignored(
        self, mock_callback: FakeCallback
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(2, 2, mock_callback, topology)
        topology.append(CellGeometry(row=0, col=0, row_span=1, col_span=1))

        # The button still renders (no widget was inserted), but clicks on it
        # must neither start a selection nor request a plot.
        simulate_click(grid, 0, 0)
        simulate_click(grid, 0, 0)

        mock_callback.assert_not_called()

    def test_region_turning_occupied_mid_selection_is_not_requested(
        self, mock_callback: FakeCallback
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        simulate_click(grid, 0, 0)
        # Another session takes (1, 1) while the selection is in progress; the
        # styling pass already ran, so the second-click button is still live.
        topology.append(CellGeometry(row=1, col=1, row_span=1, col_span=1))
        simulate_click(grid, 2, 2)

        mock_callback.assert_not_called()


class TestErrorHandling:
    def test_insert_without_callback_shows_no_error(
        self, mock_callback: FakeCallback, mock_plot: hv.DynamicMap
    ) -> None:
        topology: list[CellGeometry] = []
        grid = make_grid(3, 3, mock_callback, topology)

        # Try to insert without making a selection (callback wasn't invoked)
        # This should handle gracefully (no crash)
        insert_plot_from_callback(grid, mock_callback, mock_plot, topology)

        # No cells should be occupied
        assert not is_cell_occupied(grid, 0, 0)
        assert not is_cell_occupied(grid, 1, 1)

    def test_callback_error_prevents_plot_insertion(self) -> None:
        error_callback = FakeCallback(side_effect=ValueError('Test error'))
        grid = make_grid(3, 3, error_callback, [])

        simulate_click(grid, 0, 0)

        # Second click raises error, but grid should handle it
        with pytest.raises(ValueError, match='Test error'):
            simulate_click(grid, 0, 0)

        # Grid should still be in a usable state
        # We never called insert_plot_from_callback, so cell
        # should still be empty
        assert not is_cell_occupied(grid, 0, 0)
