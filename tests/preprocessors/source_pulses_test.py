# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Event preprocessors rebin to source pulses at a reduced source rate.

The events are labelled as at a 1 Hz source whose ``event_time_zero`` (ETZ)
still marks every 14 Hz tick: each tick carries the neutrons of the latest beam
pulse that arrive during it, with ``event_time_offset`` relative to the tick.
"""

import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import SourcePulsePattern

from ess.livedata.config.instrument import Instrument
from ess.livedata.config.source_pulses import (
    EVIDENCE_SPACINGS,
    SOURCE_PERIOD_COORD,
    SOURCE_PULSE_REFERENCE_COORD,
    SourcePulseTracker,
)
from ess.livedata.core.message import StreamId, StreamKind
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.preprocessors.data_reduction import ReductionPreprocessorFactory
from ess.livedata.preprocessors.detector_data import DetectorPreprocessorFactory
from ess.livedata.preprocessors.to_nxevent_data import DetectorEvents, MonitorEvents

REFERENCE = sc.datetime('2026-11-30T08:00:00', unit='ns')
TICKS_PER_PULSE = 14
TICK_NS = 1e9 / 14
#: Arrival times after the beam pulse, in ns. Two of them fall into later ticks.
TOA_NS = np.array([10_000_000, 60_000_000, 100_000_000, 900_000_000])
PIXELS = 16
#: Beam pulses covered by the messages, starting one tick after a pulse.
PULSES = 3


def _etz_ns(tick: int) -> int:
    return int(REFERENCE.value.astype('int64')) + round(tick * TICK_NS)


def _messages(*, detector: bool) -> list[tuple[Timestamp, MonitorEvents]]:
    """One message per tick, scenario B labelling of ``TOA_NS`` from every pulse."""
    messages = []
    for tick in range(1, PULSES * TICKS_PER_PULSE):
        since_pulse = tick % TICKS_PER_PULSE
        toa = TOA_NS[TOA_NS // TICK_NS == since_pulse]
        offset = np.round(toa - since_pulse * TICK_NS).astype('int64')
        pixel = np.arange(len(offset), dtype='int32') % PIXELS
        events = (
            DetectorEvents(pixel_id=pixel, time_of_arrival=offset, unit='ns')
            if detector
            else MonitorEvents(time_of_arrival=offset, unit='ns')
        )
        messages.append((Timestamp.from_ns(_etz_ns(tick)), events))
    return messages


def _instrument(*, downsample: bool) -> Instrument:
    instrument = Instrument(name='test', detector_names=['det'])
    if downsample:
        instrument.configure_detector_downsampling(
            'det', resolution=2, max_source_resolution=4
        )
    else:
        instrument.configure_detector(
            'det', detector_number=sc.arange('detector_number', PIXELS, unit=None)
        )
    return instrument


def _detector_events(
    source_pulses: SourcePulsePattern, *, group_by_pixel: bool, downsample: bool
) -> sc.DataArray:
    factory = DetectorPreprocessorFactory(
        instrument=_instrument(downsample=downsample),
        source_pulses=SourcePulseTracker(source_pulses),
        group_by_pixel=group_by_pixel,
    )
    preprocessor = factory.make_preprocessor(
        StreamId(kind=StreamKind.DETECTOR_EVENTS, name='det')
    )
    for timestamp, events in _messages(detector=True):
        preprocessor.add(timestamp, events)
    return preprocessor.get()


def _monitor_events(source_pulses: SourcePulsePattern) -> sc.DataArray:
    factory = ReductionPreprocessorFactory(
        instrument=_instrument(downsample=False),
        source_pulses=SourcePulseTracker(source_pulses),
    )
    preprocessor = factory.make_preprocessor(
        StreamId(kind=StreamKind.MONITOR_EVENTS, name='mon')
    )
    for timestamp, events in _messages(detector=False):
        preprocessor.add(timestamp, events)
    return preprocessor.get()


ONE_HZ = SourcePulsePattern(rate=sc.scalar(1.0, unit='Hz'), reference=REFERENCE)


def _expected_etz() -> sc.Variable:
    """The beam pulses, including the one before the first message."""
    return sc.array(
        dims=['event_time_zero'],
        values=[_etz_ns(pulse * TICKS_PER_PULSE) for pulse in range(PULSES)],
        unit='ns',
        dtype='datetime64',
    )


def _expected_offsets() -> np.ndarray:
    """``TOA_NS`` once per pulse, minus the first tick of the first pulse."""
    first = TOA_NS[TOA_NS >= TICK_NS]
    return np.sort(np.concatenate([first, *[TOA_NS] * (PULSES - 1)]))


def _assert_rebinned_offsets(events: sc.DataArray) -> None:
    offset = events.bins.concat().value.coords['event_time_offset']
    np.testing.assert_allclose(np.sort(offset.values), _expected_offsets(), atol=1)
    assert offset.max().value > TICK_NS


@pytest.mark.parametrize(
    ('group_by_pixel', 'downsample'), [(False, False), (True, False), (True, True)]
)
def test_detector_events_are_rebinned_to_source_pulses(
    group_by_pixel: bool, downsample: bool
) -> None:
    events = _detector_events(
        ONE_HZ, group_by_pixel=group_by_pixel, downsample=downsample
    )

    assert events.sum().value == len(_expected_offsets())
    _assert_rebinned_offsets(events)


@pytest.mark.parametrize('downsample', [False, True])
def test_grouped_detector_events_carry_the_etz_of_their_source_pulse(
    downsample: bool,
) -> None:
    events = _detector_events(ONE_HZ, group_by_pixel=True, downsample=downsample)

    etz = events.bins.concat().value.coords['event_time_zero']
    assert set(etz.values) == set(_expected_etz().values)


def test_ungrouped_detector_events_have_one_bin_per_source_pulse() -> None:
    events = _detector_events(ONE_HZ, group_by_pixel=False, downsample=False)

    assert sc.identical(events.coords['event_time_zero'], _expected_etz())
    assert events.bins.size().values.tolist() == [
        np.count_nonzero(TOA_NS >= TICK_NS),
        len(TOA_NS),
        len(TOA_NS),
    ]


def test_monitor_events_are_rebinned_to_source_pulses() -> None:
    events = _monitor_events(ONE_HZ)

    assert sc.identical(events.coords['event_time_zero'], _expected_etz())
    assert events.sum().value == len(_expected_offsets())
    _assert_rebinned_offsets(events)


def test_default_source_pulses_keep_one_bin_per_tick() -> None:
    events = _monitor_events(SourcePulsePattern())

    assert events.sizes == {'event_time_zero': PULSES * TICKS_PER_PULSE - 1}
    offset = events.bins.concat().value.coords['event_time_offset']
    assert offset.max().value < TICK_NS


@pytest.mark.parametrize(
    ('group_by_pixel', 'downsample'), [(False, False), (True, False), (True, True)]
)
def test_detector_events_carry_the_source_pulse_pattern(
    group_by_pixel: bool, downsample: bool
) -> None:
    events = _detector_events(
        ONE_HZ, group_by_pixel=group_by_pixel, downsample=downsample
    )

    assert sc.identical(events.coords[SOURCE_PERIOD_COORD], ONE_HZ.period)
    assert sc.identical(events.coords[SOURCE_PULSE_REFERENCE_COORD], REFERENCE)


def test_monitor_events_carry_the_source_pulse_pattern() -> None:
    events = _monitor_events(ONE_HZ)

    assert sc.identical(events.coords[SOURCE_PERIOD_COORD], ONE_HZ.period)
    assert sc.identical(events.coords[SOURCE_PULSE_REFERENCE_COORD], REFERENCE)


def test_pulse_on_every_tick_has_the_epoch_as_reference() -> None:
    events = _monitor_events(SourcePulsePattern())

    assert sc.identical(events.coords[SOURCE_PERIOD_COORD], sc.scalar(1 / 14, unit='s'))
    assert sc.identical(
        events.coords[SOURCE_PULSE_REFERENCE_COORD], sc.epoch(unit='ns')
    )


def test_preprocessor_follows_a_pattern_change() -> None:
    tracker = SourcePulseTracker()
    preprocessor = ReductionPreprocessorFactory(
        instrument=_instrument(downsample=False), source_pulses=tracker
    ).make_preprocessor(StreamId(kind=StreamKind.MONITOR_EVENTS, name='mon'))
    messages = _messages(detector=False)
    for timestamp, events in messages:
        preprocessor.add(timestamp, events)
    assert preprocessor.get().sizes == {'event_time_zero': PULSES * TICKS_PER_PULSE - 1}
    preprocessor.release_buffers()

    for pulse in range(EVIDENCE_SPACINGS + 1):
        tracker.add_update(_etz_ns(pulse * TICKS_PER_PULSE) + 11)
    for timestamp, events in messages:
        preprocessor.add(timestamp, events)
    events = preprocessor.get()

    assert sc.identical(events.coords['event_time_zero'], _expected_etz())
    assert sc.identical(events.coords[SOURCE_PERIOD_COORD], ONE_HZ.period)


def test_offsets_span_a_source_period_beyond_int32() -> None:
    ticks_per_pulse = 42  # 3 s between pulses, while int32 holds 2.1 s in ns
    tracker = SourcePulseTracker()
    for pulse in range(EVIDENCE_SPACINGS + 1):
        tracker.add_update(_etz_ns(pulse * ticks_per_pulse) + 11)
    preprocessor = ReductionPreprocessorFactory(
        instrument=_instrument(downsample=False), source_pulses=tracker
    ).make_preprocessor(StreamId(kind=StreamKind.MONITOR_EVENTS, name='mon'))
    pulse = EVIDENCE_SPACINGS * ticks_per_pulse
    last_tick = ticks_per_pulse - 1
    for tick in (0, last_tick):
        preprocessor.add(
            Timestamp.from_ns(_etz_ns(pulse + tick)),
            MonitorEvents(time_of_arrival=np.array([1_000_000]), unit='ns'),
        )

    events = preprocessor.get()

    offset = events.bins.concat().value.coords['event_time_offset']
    assert events.sizes == {'event_time_zero': 1}
    assert offset.values.tolist() == pytest.approx(
        [1e6, 1e6 + last_tick * TICK_NS], abs=1
    )
