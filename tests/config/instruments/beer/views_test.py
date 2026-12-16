# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Tests for BEER logical detector views.

No BEER geometry file is available to the tests, so the bank layout is rebuilt
from the NeXus baseline as found in ``coda_beer_999999_00032989.hdf``:

- ``detector_number[k, j, i] = first + i + 1000 * j + 1_000_000 * k``, i.e.
  ``(panel, y, x)`` in row-major order.
- ``x_pixel_offset`` runs along ``i``, ``y_pixel_offset`` along ``j`` (both from
  +0.4995 m down to -0.4995 m in 1 mm steps), ``z_pixel_offset`` along ``k``
  (-104.5 mm to +104.5 mm, 12 panels at a 19 mm pitch).
- Placement: translation by 2 m along z, then rotation about y by +90 degrees
  (``beer_detector_s2``) or -90 degrees (``beer_detector_n2``).

The views receive the bank at the resolution it is ingested at, so each
ingested pixel is given the mean position of the 1 mm pixels it covers. That
the preprocessor puts each event in the ingested pixel covering it is checked
in ``tests/config/beer_specs_test.py``.

Images are checked as seen from the sample: lab +y is up, and screen-right is
the right-hand side of an observer at the sample facing the bank.
"""

import numpy as np
import pytest
import scipp as sc

from ess.livedata.config.instrument import instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.config.instruments.beer.specs import detector_pixel_ranges
from ess.livedata.config.instruments.beer.views import BANK_SIZES, INGEST_RESOLUTION
from tests.helpers.logical_view import project_pixels

_ROTATION_DEG = {'beer_detector_s2': 90.0, 'beer_detector_n2': -90.0}


def _block_centres(dim: str) -> np.ndarray:
    """Mean offset of the 1 mm pixels covered by each ingested pixel along dim."""
    fine = 0.4995 - 0.001 * np.arange(BANK_SIZES[dim])
    return fine.reshape(INGEST_RESOLUTION[dim], -1).mean(axis=1)


def _lab_pixels(source_name: str) -> sc.DataArray:
    """Lab-frame positions of the ingested pixels of a bank."""
    get_config('beer')
    instrument = instrument_registry['beer']
    instrument.load_factories()
    grid = instrument.get_detector_number(source_name)
    k, j, i = np.meshgrid(
        np.linspace(-0.1045, 0.1045, BANK_SIZES['panel']),
        _block_centres('y'),
        _block_centres('x'),
        indexing='ij',
    )
    offsets = sc.vectors(dims=grid.dims, values=np.stack([i, j, k], axis=-1), unit='m')
    rotation = sc.spatial.rotations_from_rotvecs(
        sc.vector([0.0, _ROTATION_DEG[source_name], 0.0], unit='deg')
    )
    translation = sc.spatial.translation(value=[0.0, 0.0, 2.0], unit='m')
    position = rotation * (translation * offsets)
    return sc.DataArray(
        sc.ones(sizes=position.sizes),
        coords={
            'detector_number': grid,
            **{axis: getattr(position.fields, axis) for axis in 'xyz'},
        },
    )


@pytest.fixture(scope='module', params=list(detector_pixel_ranges))
def bank(request: pytest.FixtureRequest) -> tuple[str, sc.DataArray]:
    return request.param, _lab_pixels(request.param)


@pytest.fixture(scope='module', params=['bank_view', 'panel_view'])
def image(
    request: pytest.FixtureRequest, bank: tuple[str, sc.DataArray]
) -> tuple[str, sc.DataArray]:
    source_name, pixels = bank
    # Lab x is constant across each image; projecting only y and z saves time.
    pixels = pixels.drop_coords('x')
    return source_name, project_pixels('beer', request.param, source_name, pixels)


def _profile(coord: sc.Variable, dim: str) -> np.ndarray:
    return coord.mean([d for d in coord.dims if d != dim]).values


def test_layout_puts_s2_at_plus_x_and_n2_at_minus_x(bank) -> None:
    source_name, pixels = bank
    sign = 1 if source_name == 'beer_detector_s2' else -1
    x = pixels.coords['x'].mean()
    assert sc.allclose(x, sc.scalar(2.0 * sign, unit='m'))


def test_image_y_runs_up(image) -> None:
    _, da = image
    assert np.all(np.diff(_profile(da.coords['y'], 'y')) > 0)


def test_image_x_runs_left_to_right_seen_from_sample(image) -> None:
    # Facing a bank at +x from the sample with +y up, the right-hand side is +z
    # (downstream); facing a bank at -x it is -z (upstream).
    source_name, da = image
    sign = 1 if source_name == 'beer_detector_s2' else -1
    assert np.all(sign * np.diff(_profile(da.coords['z'], 'x')) > 0)
