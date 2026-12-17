# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Pixel areas of the detectors with a configured pixel size.

The areas are those of the grid the detector views receive, so for detectors
downsampled at ingest they cover a block of readout pixels.
"""

import uuid

import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import SourcePulsePattern

from ess.livedata.config.instrument import Instrument, instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.config.source_pulses import source_pulse_coords
from ess.livedata.config.workflow_spec import JobId, WorkflowConfig
from ess.livedata.core.timestamp import Timestamp
from tests.workflows.detector_view.utils import ROI_CONTEXT_DEFAULTS, ROI_CONTEXT_KEYS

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
    instrument = _loaded('beer')
    source = 'beer_detector_s2'
    factory = instrument.workflow_factory
    workflow_id = next(wid for wid, spec in factory.items() if spec.name == 'bank_view')
    # One event on every ingested pixel, so each image pixel sums one per panel.
    grid = instrument.get_detector_number(source)
    ids = grid.flatten(to='event').copy()
    events = sc.DataArray(
        sc.ones(sizes=ids.sizes, unit='counts'),
        coords={
            'detector_number': ids,
            'event_time_offset': sc.zeros(sizes=ids.sizes, unit='ns'),
        },
    )
    workflow = factory.create(
        source_name=source,
        config=WorkflowConfig(
            identifier=workflow_id,
            job_id=JobId(source_name=source, job_number=uuid.uuid4()),
        ),
        params=factory[workflow_id].params(),
        context_keys=ROI_CONTEXT_KEYS,
    )

    workflow.accumulate(
        {
            source: events.group(grid.flatten(to='detector_number')).assign_coords(
                source_pulse_coords(SourcePulsePattern())
            ),
            **ROI_CONTEXT_DEFAULTS,
        },
        start_time=Timestamp.from_ns(1000),
        end_time=Timestamp.from_ns(2000),
    )
    image = workflow.finalize()['cumulative']

    assert image.unit == 'counts/mm**2'
    np.testing.assert_allclose(image.values, grid.sizes['panel'] / 16.0)
