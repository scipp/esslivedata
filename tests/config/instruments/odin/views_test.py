# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Tests for ODIN logical detector views."""

import pytest
import scipp as sc

from ess.livedata.config.instruments.odin.views import name_image_dims


@pytest.mark.parametrize(
    'grid_dims',
    [('y_pixel_offset', 'x_pixel_offset'), ('dim_1', 'dim_0')],
    ids=['nxdetector-artifact', 'positional'],
)
def test_timepix3_image_dims_are_y_x(grid_dims: tuple[str, str]) -> None:
    grid = sc.DataArray(sc.zeros(dims=grid_dims, shape=[2, 3]))
    assert name_image_dims(grid, 'timepix3').sizes == {'y': 2, 'x': 3}
