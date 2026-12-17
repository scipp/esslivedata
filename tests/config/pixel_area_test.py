# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Pixel areas of the detectors with a configured pixel size.

The areas are those of the grid the detector views receive, so for detectors
downsampled at ingest they cover a block of readout pixels.
"""

import numpy as np
import pytest
import scipp as sc

from ess.livedata.config.instrument import Instrument, instrument_registry
from ess.livedata.config.instruments import get_config

#: Area in mm² of one pixel of the grid each detector is ingested at.
EXPECTED_AREA_MM2 = {
    # 4x4 blocks of 1 mm pixels
    ('beer', 'beer_detector_s2'): 16.0,
    ('beer', 'beer_detector_n2'): 16.0,
    # 2x2 blocks of 0.4 mm pixels
    **{('nmx', f'detector_panel_{i}'): 0.64 for i in range(4)},
    # 8x8 blocks of the 3.4375 um pixels of the 4096 readout
    ('tbl', 'timepix3'): 0.0275**2,
    ('odin', 'timepix3'): 0.0275**2,
    ('tbl', 'he3_bank_0'): 3.21 * 12.7,
    ('tbl', 'he3_bank_1'): 3.21 * 12.7,
}


def _loaded(name: str) -> Instrument:
    get_config(name)
    instrument = instrument_registry[name]
    # Detector numbers, and with them the downsampled grids, are resolved here.
    instrument.load_factories()
    return instrument


@pytest.mark.parametrize(('instrument', 'detector'), list(EXPECTED_AREA_MM2))
def test_pixel_area_of_the_ingested_grid(instrument: str, detector: str) -> None:
    area = _loaded(instrument).get_pixel_area(detector)

    assert sc.allclose(
        area, sc.scalar(EXPECTED_AREA_MM2[instrument, detector], unit='mm**2')
    )


@pytest.mark.parametrize('instrument', sorted({inst for inst, _ in EXPECTED_AREA_MM2}))
def test_views_weight_by_area_exactly_when_their_detectors_have_a_size(
    instrument: str,
) -> None:
    get_config(instrument)
    registered = instrument_registry[instrument]
    sized = {det for inst, det in EXPECTED_AREA_MM2 if inst == instrument}

    views = []
    for spec in registered.workflow_factory.values():
        try:
            views.append(registered.get_logical_view(spec.name))
        except KeyError:
            continue

    assert views
    for view in views:
        assert view.per_area == (set(view.source_names) <= sized), view.name


def test_beer_bank_view_weights_by_the_area_of_the_bank_face() -> None:
    # The twelve panels are planes stacked along the beam. A bank-view image pixel
    # covers one 4x4 mm block of the face, not twelve.
    from ess.livedata.workflows.detector_view.data_source import (
        create_empty_detector,
    )
    from ess.livedata.workflows.detector_view.projectors import LogicalProjector

    instrument = _loaded('beer')
    view = instrument.get_logical_view('bank_view')
    config = view.view_config(pixel_area=instrument.get_pixel_area)
    source = view.source_names[0]
    projector = LogicalProjector(
        transform=None
        if config.transform is None
        else lambda da: config.transform(da, source),
        reduction_dim=config.reduction_dim,
        depth_dims=config.depth_dims,
    )

    weights = projector.compute_weights(
        create_empty_detector(instrument.get_detector_number(source)),
        config.pixel_area(source),
    )

    assert weights.unit == 'mm**2'
    np.testing.assert_allclose(weights.values, 16.0)
