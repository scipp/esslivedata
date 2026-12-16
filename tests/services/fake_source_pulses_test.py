# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import SourcePulsePattern

from ess.livedata.config.source_pulses import (
    EVIDENCE_SPACINGS,
    RATE_ENV_VAR,
    REFERENCE_ENV_VAR,
    TICK_NS,
    SourcePulseTracker,
    same_ticks,
)
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.preprocessors.to_nxevent_data import MonitorEvents, ToNXevent_data
from ess.livedata.services.fake_source_pulses import (
    FAKE_RATE_ENV_VAR,
    FakeSourcePulses,
    FakeTimingStream,
    fake_source_pulses,
)

SOURCE_PULSES = SourcePulsePattern(
    rate=sc.scalar(1.0, unit='Hz'),
    reference=sc.datetime('2026-01-01T00:00:00', unit='ns'),
)


@pytest.fixture
def no_override(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv(RATE_ENV_VAR, raising=False)
    monkeypatch.delenv(REFERENCE_ENV_VAR, raising=False)
    return monkeypatch


def test_fake_events_rebin_to_the_configured_source_pulses() -> None:
    fake = FakeSourcePulses(SOURCE_PULSES, np.random.default_rng(seed=1))
    reference_ns = int(SOURCE_PULSES.reference.value.astype('int64'))
    # Start mid-way between two beam pulses, as a fake started at any time does.
    first = fake.next_tick_ns(reference_ns + int(3.4e9))
    to_nx = ToNXevent_data(SourcePulseTracker(SOURCE_PULSES))
    for tick in range(28):
        etz = first + round(tick * TICK_NS)
        offset = fake.event_time_offsets(etz_ns=etz, size=10_000, mean_ns=40e6)
        assert offset.max() < TICK_NS
        to_nx.add(
            Timestamp.from_ns(etz), MonitorEvents(time_of_arrival=offset, unit='ns')
        )

    events = to_nx.get()

    etz = events.coords['event_time_zero'].values.astype('int64') - reference_ns
    assert (etz % int(1e9) == 0).all()
    offset = events['event_time_zero', 1].values.coords['event_time_offset'].values
    # Signal past the beam tick, and background up to the next beam pulse.
    assert np.count_nonzero(offset > TICK_NS) > 1000
    assert offset.max() > 0.9e9


def test_fake_rate_puts_pulses_on_whole_seconds(
    no_override: pytest.MonkeyPatch,
) -> None:
    no_override.setenv(FAKE_RATE_ENV_VAR, '1')

    pulses = fake_source_pulses()

    assert pulses.ticks_per_pulse == 14
    assert same_ticks(pulses, SOURCE_PULSES)


def test_fakes_follow_the_services_override(no_override: pytest.MonkeyPatch) -> None:
    no_override.setenv(FAKE_RATE_ENV_VAR, '1')
    no_override.setenv(RATE_ENV_VAR, '7')
    no_override.setenv(REFERENCE_ENV_VAR, '2026-01-01T00:00:00')

    assert fake_source_pulses().ticks_per_pulse == 2


def test_no_setting_is_a_pulse_on_every_tick(no_override: pytest.MonkeyPatch) -> None:
    no_override.delenv(FAKE_RATE_ENV_VAR, raising=False)

    assert fake_source_pulses() == SourcePulsePattern()


@pytest.mark.parametrize('rate_hz', [14, 7, 1])
def test_tracker_derives_the_fake_pattern_from_the_fake_timing_stream(
    no_override: pytest.MonkeyPatch, rate_hz: int
) -> None:
    no_override.setenv(FAKE_RATE_ENV_VAR, str(rate_hz))
    pulses = fake_source_pulses()
    start_ns = int(
        sc.datetime('2026-11-30T08:00:00.3', unit='ns').value.astype('int64')
    )
    timing = FakeTimingStream(pulses, start_ns=start_ns)
    tracker = SourcePulseTracker()

    # Enough seconds for EVIDENCE_SPACINGS spacings at 1 Hz.
    seconds = EVIDENCE_SPACINGS + 1
    updates = timing.updates(start_ns + seconds * 1_000_000_000)
    for time_ns, _ in updates:
        tracker.add_update(time_ns)

    assert [count for _, count in updates] == list(range(1, len(updates) + 1))
    assert len(updates) == seconds * rate_hz
    assert same_ticks(tracker.current, pulses)
