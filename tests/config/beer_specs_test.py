# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for BEER's reduced-resolution ingest and its logical views."""

import math

import numpy as np
import pytest
import scipp as sc

from ess.livedata.config.instrument import Instrument, instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.config.instruments.beer.specs import detector_pixel_ranges
from ess.livedata.config.instruments.beer.views import (
    BANK_SIZES,
    INGEST_RESOLUTION,
    PANEL_VIEW_FACTOR,
)
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.preprocessors.detector_data import make_detector_event_preprocessor
from ess.livedata.preprocessors.to_nxevent_data import DetectorEvents
from tests.helpers.logical_view import project_pixels

#: Block of 1 mm pixels that becomes one ingested pixel, per spatial axis.
BLOCK = BANK_SIZES['x'] // INGEST_RESOLUTION['x']


@pytest.fixture(scope='module')
def beer() -> Instrument:
    get_config('beer')
    instrument = instrument_registry['beer']
    instrument.load_factories()  # detector_number is declared in setup_factories
    return instrument


@pytest.fixture(params=list(detector_pixel_ranges))
def bank(request: pytest.FixtureRequest) -> str:
    return request.param


def test_detector_pixel_ranges_are_contiguous_and_match_bank_shape() -> None:
    npixel = math.prod(BANK_SIZES.values())
    (first_s, last_s), (first_n, last_n) = detector_pixel_ranges.values()
    assert (first_s, last_s) == (1, npixel)
    assert (first_n, last_n) == (npixel + 1, 2 * npixel)


def test_bank_is_ingested_on_a_coarse_grid_with_panels_kept(
    beer: Instrument, bank: str
) -> None:
    downsampling = beer.get_downsampling(bank)
    # The bank's layout is declared, so the stride is not inferred.
    assert not downsampling.inferred
    assert downsampling.max_source_shape == tuple(BANK_SIZES.values())
    assert downsampling.first_id == detector_pixel_ranges[bank][0]
    assert downsampling.grid.sizes == {
        'panel': BANK_SIZES['panel'],
        **INGEST_RESOLUTION,
    }


def test_event_lands_in_the_coarse_pixel_covering_it(
    beer: Instrument, bank: str
) -> None:
    """Events at known ``(panel, y, x)`` through the real preprocessor chain."""
    shape = tuple(BANK_SIZES.values())
    rng = np.random.default_rng(seed=1234)
    panel, y, x = (rng.integers(0, n, size=10_000) for n in shape)
    # The corners, where an off-by-one in the id base or the stride shows.
    panel = np.concatenate([panel, [0, 11, 0, 11]])
    y = np.concatenate([y, [0, 999, 999, 0]])
    x = np.concatenate([x, [0, 999, 0, 999]])
    first, _ = detector_pixel_ranges[bank]
    pixel_id = first + np.ravel_multi_index((panel, y, x), shape)

    preprocessor = make_detector_event_preprocessor(beer, bank, group_by_pixel=True)
    preprocessor.add(
        Timestamp.from_ns(0),
        DetectorEvents(
            time_of_arrival=np.zeros(pixel_id.size, dtype='int32'),
            unit='ns',
            pixel_id=pixel_id.astype('int32'),
        ),
    )
    counts = preprocessor.get().bins.size()

    expected = np.zeros((BANK_SIZES['panel'], *INGEST_RESOLUTION.values()), 'int64')
    np.add.at(expected, (panel, y // BLOCK, x // BLOCK), 1)
    np.testing.assert_array_equal(counts.values.reshape(expected.shape), expected)


@pytest.fixture(scope='module')
def ingested(beer: Instrument) -> sc.DataArray:
    """One pixel per ingested pixel, as the views receive them."""
    grid = beer.get_detector_number('beer_detector_s2')
    return sc.DataArray(sc.ones(sizes=grid.sizes), coords={'detector_number': grid})


def test_bank_view_sums_the_panels(ingested: sc.DataArray) -> None:
    image = project_pixels('beer', 'bank_view', 'beer_detector_s2', ingested)
    assert image.sizes == INGEST_RESOLUTION
    assert (image.values == BANK_SIZES['panel']).all()


def test_panel_view_keeps_panels_separate_at_a_coarser_pitch(
    ingested: sc.DataArray,
) -> None:
    image = project_pixels('beer', 'panel_view', 'beer_detector_s2', ingested)
    assert image.sizes == {
        'panel': BANK_SIZES['panel'],
        **{dim: size // PANEL_VIEW_FACTOR for dim, size in INGEST_RESOLUTION.items()},
    }
    assert (image.values == PANEL_VIEW_FACTOR**2).all()


def test_panel_counts_view_sums_each_panel(ingested: sc.DataArray) -> None:
    counts = project_pixels('beer', 'panel_counts', 'beer_detector_s2', ingested)
    assert counts.sizes == {'panel': BANK_SIZES['panel']}
    assert (counts.values == math.prod(INGEST_RESOLUTION.values())).all()
