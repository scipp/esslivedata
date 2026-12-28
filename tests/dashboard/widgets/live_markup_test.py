# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import panel as pn
import pytest

from ess.livedata.dashboard.widgets.live_markup import LiveMarkup


class TestLiveMarkup:
    def test_model_receives_escaped_html(self) -> None:
        # Panel's HTML view decodes the text before rendering it; raw markup
        # would show as its text content only.
        markup = LiveMarkup()
        markup.html = '<b>stopped</b>'
        assert '<' not in markup.pane.object.text
        assert markup.html == '<b>stopped</b>'

    @pytest.mark.parametrize(
        'layout',
        [
            {},
            {'width': 120},
            {'height': 40},
            {'width': 120, 'height': 40},
            {'width': 120, 'margin': (2, 5)},
        ],
        ids=str,
    )
    def test_occupies_the_same_space_as_a_panel_pane(self, layout) -> None:
        # Otherwise converting a pane that changes often shifts it in its row.
        model = LiveMarkup(**layout).pane.object
        pane = pn.pane.HTML('', **layout).get_root()
        names = ('margin', 'width', 'height', 'min_width', 'min_height', 'sizing_mode')
        assert {n: getattr(model, n) for n in names} == {
            n: getattr(pane, n) for n in names
        }
