Returning from Workflows (or another static tab) to a plot grid freezes the browser for about 0.1 s instead of 0.7 s, and a workflow restart costs the dashboard server 40-45% less CPU time. Switching directly from one grid to another is not faster.

The three commits are independent fixes and can be reviewed one by one.

## What changed

- **One grid update per pass.** On every update of a rendered `GridSpec`, Panel walks the session's whole document and Bokeh recomputes its model graph. The poll pass updated the grid at least once per rebuilt cell, so a workflow restart cost time proportional to the number of cells squared, on the event loop all sessions share. `PlotGrid.batch()` now collects the cell changes of a pass and assigns the grid once.
- **Hover formatter of time plots stays in place.** On every data update, HoloViews reset the formatter of datetime hover fields to `'datetime'` and `facility_time_hook` put ours back. Both writes made Bokeh recompute the session's model graph. The hook now registers its formatter under `@name` instead of `@{name}`, which BokehJS treats as a different key for the same column, and points the tooltip there. HoloViews' write is then a no-op.
- **The last grid stays in the page while a static tab is shown.** With `dynamic=True`, Panel takes a hidden tab out of the document, so the browser discards its views and builds them again on return. `_BatchedTabs` now keeps the static tabs, and the last grid for as long as a static tab is shown.
- **`LiveMarkup` for the periodic labels of the static tabs** (run times, heartbeats, worker uptime and stats). Writing to a `pn.pane.HTML` makes the browser lay out the whole page again, which now includes the hidden grid. `LiveMarkup` moves from `cell.py` to its own module and takes the same space as a Panel pane with the same options.

## Why not keep every visited grid?

I tried that first, and it made other cases worse. BokehJS lays out hidden content too whenever the structure of the page changes. The first visit to a second and third grid froze the page for 1 s and 2 s instead of 0.5 s, and the browser load with three visited grids rose from about 290 to 500 ms/s. Hiding the grids with `display: none` or `content-visibility: hidden` did not avoid this. So there are never two grids in the document.

## Behaviour a reviewer should know

- **Old picture on return.** The kept grid gets no data while hidden. On return it shows its last picture and age label until the update from the server arrives.
- **Hidden grids can be rebuilt in the page.** If another session watches the same grid during a restart, the cells of the kept grid are rebuilt while it is hidden. Those builds happened before too, but now they also reach the browser. I did not measure this case.
- **Playwright selectors.** Elements of a hidden tab can now be in the page. Tests should assert on visibility, not presence (noted in `.claude/rules/dashboard-widgets.md`).
- **Conflict with #1410** in `plot_grid_tabs.py`, on top of the conflicts that PR already has with `main`. The two have not been tested together.

## Measurements

LOKI grid with 11 plots, fake backend, headless Chromium, 4-core machine. Ranges are over all runs.

| | main | this branch | runs |
|---|---|---|---|
| Workflows → same grid, longest freeze (ms) | 610-760 | 82-120 | 3 |
| Grid → another visited grid, longest freeze (ms) | 488-761 | 558-674 | 3 × 2 switches |
| Workflow stop + start, 3 sessions, IOLoop CPU (s) | 19.9-20.0 | 10.5-12.5 | 2 |
| Workflow stop + start, 1 session, IOLoop CPU (s) | 6.7-7.5 | 3.9 | 2 |

The restart numbers include the normal plot updates during the measured window (34 s with 3 sessions, 18 s with 1).

The hover fix alone, measured against the commit before it with one session and one grid open: IOLoop CPU 118-126 → 87-102 ms/s (3 runs).

## Tests

- A pass that rebuilds, adds or removes several cells updates the rendered grid once. Changes made before a failure are still shown.
- The last grid stays in the document while static tabs are shown, and leaves it when another grid opens or when it is removed. A tab that was never shown has no content.
- Updates of a time plot do not invalidate the model graph, and the tooltip uses the facility-time formatter.
- `LiveMarkup` has the same margin and size properties as a Panel pane.
- `test_shift_in_front_of_the_shown_grid_builds_no_other` now checks that no tab gets *new* content. It used to check that only the shown tab has content, which no longer holds.

The default suite with slow tests and the browser tests pass. In a real browser, I also checked the time plot's tooltip, a window resize and a workflow restart while the grid was hidden, and that the converted labels are where they were before.

## Test plan

- [ ] With a real Kafka backend: switch between a grid and Workflows, System Status and Manage Plots; plots resume updating on return.
- [ ] Restart a workflow with two sessions open, one showing the grid and one on Workflows; both show fresh plots afterwards.
- [ ] Pop out a cell, switch tabs, and restart the workflow; the window keeps updating.
- [ ] Phone layout: open a plot, go to Workflows and back, rotate.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_018K9db9Rh3D6kvW88Bhju7t
