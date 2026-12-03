# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Fake event times at a reduced source rate.

Used by the fake detector and monitor producers when the instrument's
:attr:`~ess.livedata.config.instrument.Instrument.source_pulses` has a rate
below 14 Hz. Messages are sent on every 14 Hz tick, aligned to the reference, but
neutrons come only from every ``14 Hz / rate``-th tick, the beam pulse. Their arrival
times after the pulse follow a decaying distribution that extends past one tick,
so the slow ones arrive during the following ticks and are sent with those, with
``event_time_offset`` relative to that tick. A flat background is added on every
tick. To look at this in the dashboard::

    LIVEDATA_SOURCE_RATE=1 \\
    LIVEDATA_SOURCE_PULSE_REFERENCE=2026-01-01T00:00:00 \\
    esslivedata-dev tbl
"""

import numpy as np

from ess.livedata.config.source_pulses import TICK_FREQUENCY, SourcePulses

TICK_NS: float = (1 / TICK_FREQUENCY).to(unit='ns').value


class FakeSourcePulses:
    """Assign fake events to the ticks of a reduced-rate source.

    Parameters
    ----------
    source_pulses:
        The instrument's source pulse pattern, with a rate below 14 Hz.
    rng:
        Random number generator.
    """

    def __init__(self, source_pulses: SourcePulses, rng: np.random.Generator) -> None:
        if source_pulses.ticks_per_pulse == 1 or source_pulses.reference is None:
            raise ValueError("FakeSourcePulses requires a reduced source rate.")
        self._ticks_per_pulse = source_pulses.ticks_per_pulse
        self._reference_ns = int(source_pulses.reference.value.astype('int64'))
        self._rng = rng

    def next_tick_ns(self, now_ns: int) -> int:
        """ETZ of the first tick at or after ``now_ns``."""
        tick = int(np.ceil((now_ns - self._reference_ns) / TICK_NS))
        return self._reference_ns + round(tick * TICK_NS)

    def event_time_offsets(
        self, *, etz_ns: int, size: int, mean_ns: float
    ) -> np.ndarray:
        """Event time offsets of the tick at ``etz_ns``.

        Parameters
        ----------
        etz_ns:
            ETZ of the tick, as returned by :meth:`next_tick_ns` plus whole tick
            periods.
        size:
            Number of neutrons per beam pulse, before splitting them across ticks.
        mean_ns:
            Mean arrival time after the beam pulse. The arrival times follow a
            gamma distribution of shape 2, so about 1 in 8 of them arrives after
            the beam tick if the mean is 40 ms.
        """
        since_pulse = (
            round((etz_ns - self._reference_ns) / TICK_NS) % self._ticks_per_pulse
        )
        toa = self._rng.gamma(shape=2.0, scale=mean_ns / 2, size=size)
        signal = toa[(toa // TICK_NS) == since_pulse] - since_pulse * TICK_NS
        background = self._rng.uniform(0, TICK_NS, size=size // 50)
        return np.concatenate([signal, background]).astype(np.int64)
