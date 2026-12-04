# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import json
from pathlib import Path

import graphviz
import pytest

from ess.livedata.scripts import visualize_workflows


@pytest.fixture(autouse=True)
def _no_graphviz_executable(monkeypatch):
    """Write the graph source instead of laying it out with the ``dot`` executable.

    ``dot`` is a system package that is not installed on the CI runners.
    """

    def render(graph: graphviz.Digraph, filename: Path, *, format: str, **_) -> None:
        Path(f'{filename}.{format}').write_text(graph.source)

    monkeypatch.setattr(graphviz.Digraph, 'render', render)


def _render(monkeypatch, tmp_path, *args: str) -> set[str]:
    monkeypatch.setattr(
        'sys.argv',
        ['visualize_workflows', '--output-dir', str(tmp_path), *args],
    )
    visualize_workflows.main()
    return {p.stem for p in tmp_path.glob('*.svg')}


def test_renders_each_coordinate_mode_the_spec_accepts(monkeypatch, tmp_path):
    names = _render(monkeypatch, tmp_path, '--instrument', 'loki')
    assert 'loki_detector_xy_projection_1.toa' in names
    assert 'loki_detector_xy_projection_1.wavelength' in names
    # TOA-only spec: no wavelength graph.
    assert 'loki_tube_view_1.toa' in names
    assert 'loki_tube_view_1.wavelength' not in names


def test_params_fix_the_coordinate_mode(monkeypatch, tmp_path):
    params = json.dumps({'coordinate_mode': {'mode': 'wavelength'}})
    names = _render(monkeypatch, tmp_path, '--instrument', 'loki', '--params', params)
    assert 'loki_detector_xy_projection_1' in names
    assert not any(name.endswith(('.toa', '.wavelength')) for name in names)


def test_params_must_be_a_json_object(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _render(monkeypatch, tmp_path, '--instrument', 'dummy', '--params', '[1]')
