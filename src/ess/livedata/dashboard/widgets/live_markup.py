# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Markup that is rewritten periodically, at low cost to server and browser."""

from __future__ import annotations

from html import escape, unescape

import panel as pn
from panel.models import HTML


class LiveMarkup:
    """Markup rewritten on every data frame or tick, such as the freshness pill.

    Owns a Panel ``HTML`` model, wrapped in :attr:`pane` for layouts, and writes
    its ``text`` directly. Both obvious alternatives cost far more per write,
    paid per label per write in every session:

    - ``pn.pane.HTML``: Panel recomputes all of the pane's model properties
      (stylesheets, theme) on every ``.object`` write, ~0.5 ms against ~0.02 ms.
      The recomputed stylesheets count as changed, which makes the browser
      re-lay out the whole page, tabs kept behind the shown one included.
    - Bokeh's ``Div``: its browser view re-renders on every change and then
      re-lays out the whole layout it sits in, every figure of the grid
      included. Panel's ``HTML`` view only replaces its inner HTML.

    The model expects HTML-escaped text, which :attr:`html` takes care of.
    Panel passes a wrapped model through as is, so layout options go on the model.
    """

    def __init__(self, **layout: object) -> None:
        # What Panel sets for a pane and the bare model lacks: the default margin, and
        # a fixed size that is not shrunk to fit the parent.
        layout = {'margin': (5, 10), **layout}
        if 'width' in layout and 'height' in layout:
            layout.setdefault('sizing_mode', 'fixed')
        elif 'width' in layout:
            layout.setdefault('min_width', layout['width'])
        elif 'height' in layout:
            layout.setdefault('min_height', layout['height'])
        self._model = HTML(text='', **layout)
        self.pane = pn.pane.Bokeh(self._model)

    @property
    def html(self) -> str:
        return unescape(self._model.text)

    @html.setter
    def html(self, html: str) -> None:
        self._model.text = escape(html)
