# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Tests for ESTIA logical detector views."""

import warnings

import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from scipp.testing import assert_identical

from ess.livedata.preprocessors.detector_data import get_nexus_geometry_filename
from tests.helpers.logical_view import project_pixels

#: Motor readbacks in the detector's transformation chain. The geometry file holds
#: empty logs for them, so the test sets representative values.
_MOTOR_VALUES = {
    '/entry/instrument/detector_arm_rotation/value': sc.scalar(3.0, unit='deg'),
    '/entry/instrument/sample_lateral_adjustment/value': sc.scalar(0.0, unit='m'),
}


# The geometry file carries no data, so scippnexus falls back to loading each
# component as a plain DataGroup, with pixel offsets on an unnamed dim.
@pytest.fixture(scope='module')
def multiblade() -> sc.DataArray:
    """Lab-frame multiblade pixel positions from the geometry file, through the view.

    The chain rotates the detector about y by the detector arm rotation, so the
    pixel offsets alone are not in the lab frame.
    """
    with (
        warnings.catch_warnings(),
        snx.File(get_nexus_geometry_filename('estia')) as f,
    ):
        warnings.filterwarnings('ignore', 'Failed to load', UserWarning)
        dg = f['entry/instrument/multiblade_detector'][()]
    chain = dg['depends_on']
    for path, value in _MOTOR_VALUES.items():
        chain.transformations[path].value = value
    offsets = sc.spatial.as_vectors(
        *(dg[f'{axis}_pixel_offset'] for axis in 'xyz')
    ).rename_dims(dim_0='detector_number')
    position = chain.compute() * offsets
    pixels = sc.DataArray(
        sc.ones(sizes=position.sizes),
        coords={
            'detector_number': dg['detector_number'],
            **{axis: getattr(position.fields, axis) for axis in 'xyz'},
        },
    )
    return project_pixels(
        'estia', 'estia_multiblade_detector_view', 'multiblade_detector', pixels
    )


def _along(coord: sc.Variable, dim: str) -> np.ndarray:
    """Values of ``coord`` along ``dim``, which must be its only varying axis."""
    profile = coord[{d: 0 for d in coord.dims if d != dim}]
    assert_identical(coord, sc.broadcast(profile, sizes=coord.sizes))
    return profile.values


def test_multiblade_view_has_strip_blade_wire_dims(multiblade) -> None:
    assert multiblade.sizes == {'strip': 64, 'blade': 48, 'wire': 32}


def test_multiblade_strips_count_up_from_the_bottom(multiblade) -> None:
    assert np.all(np.diff(_along(multiblade.coords['y'], 'strip')) > 0)


def test_multiblade_blades_run_left_to_right_looking_downstream(multiblade) -> None:
    # NeXus x points left when looking downstream, so x decreases left to right.
    # The blades are inclined, so x also varies along wire within each blade.
    x = multiblade.coords['x'].mean(['strip', 'wire'])
    assert np.all(np.diff(x.values) < 0)


def test_multiblade_wires_run_downstream_along_the_beam(multiblade) -> None:
    z = multiblade.coords['z'].mean(['strip', 'blade'])
    assert np.all(np.diff(z.values) > 0)


def test_multiblade_detector_number_matches_documented_formula(multiblade) -> None:
    strip, blade, wire = np.indices((64, 48, 32))
    expected = 98305 + 1536 * (63 - strip) + 32 * blade + wire
    np.testing.assert_array_equal(multiblade.coords['detector_number'].values, expected)
