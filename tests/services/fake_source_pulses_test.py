# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import scipp as sc

from ess.livedata.config.source_pulses import SourcePulses
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.preprocessors.to_nxevent_data import MonitorEvents, ToNXevent_data
from ess.livedata.services.fake_source_pulses import TICK_NS, FakeSourcePulses

SOURCE_PULSES = SourcePulses(
    rate=sc.scalar(1.0, unit='Hz'),
    reference=sc.datetime('2026-01-01T00:00:00', unit='ns'),
)


def test_fake_events_rebin_to_the_configured_source_pulses() -> None:
    fake = FakeSourcePulses(SOURCE_PULSES, np.random.default_rng(seed=1))
    reference_ns = int(SOURCE_PULSES.reference.value.astype('int64'))
    # Start mid-way between two beam pulses, as a fake started at any time does.
    first = fake.next_tick_ns(reference_ns + int(3.4e9))
    to_nx = ToNXevent_data(SOURCE_PULSES)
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
