# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Tests for ODIN logical detector views."""

import numpy as np

from tests.helpers.downsampled_pixels import downsampled_pixel_offsets
from tests.helpers.logical_view import project_pixels


def test_timepix3_image_is_upright_as_seen_from_sample() -> None:
    # The panel sits downstream of the sample, translated along z without rotation.
    # Seen from the sample, looking downstream along the beam (+z), NeXus y points
    # up and x points left, so screen-right is -x.
    image = project_pixels(
        'odin',
        'odin_detector_xy',
        'timepix3',
        downsampled_pixel_offsets('odin', 'timepix3'),
    )
    assert image.dims == ('y', 'x')
    assert np.all(np.diff(image.coords['y'].mean('x').values) > 0)
    assert np.all(np.diff(image.coords['x'].mean('y').values) < 0)
