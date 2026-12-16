# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Fake event times and timing stream at a reduced source rate.

The fake producers share one pattern, :func:`fake_source_pulses`. Fake detector
and monitor messages are sent on every 14 Hz tick, but neutrons come only from
every ``14 Hz / rate``-th tick, the beam pulse. Their arrival times after the pulse
follow a decaying distribution that extends past one tick, so the slow ones
arrive during the following ticks and are sent with those, with
``event_time_offset`` relative to that tick. A flat background is added on every
tick. The fake logdata producer sends the timing stream counting the beam pulses
(:class:`FakeTimingStream`), from which the services derive the pattern. To look
at this in the dashboard::

    LIVEDATA_FAKE_SOURCE_RATE=1 esslivedata-dev tbl

Setting the services' override (``LIVEDATA_SOURCE_RATE`` and
``LIVEDATA_SOURCE_PULSE_REFERENCE``) instead makes the fakes follow it, and the
services ignore the timing stream.
"""

import os

import numpy as np
import scipp as sc
from ess.reduce.nexus.types import TICK_FREQUENCY, SourcePulsePattern

from ess.livedata.config.source_pulses import TICK_NS, source_pulses_from_env

FAKE_RATE_ENV_VAR = 'LIVEDATA_FAKE_SOURCE_RATE'

#: Offset of the timing PV's timestamp from the ETZ of its beam tick.
TIMING_OFFSET_NS = 11


def fake_source_pulses() -> SourcePulsePattern:
    """The pattern of the fake producers.

    The services' override if set. Otherwise a rate of :data:`FAKE_RATE_ENV_VAR` Hz
    (default 14), with the pulses on whole source periods since the epoch, e.g. on
    whole seconds at 1 Hz.
    """
    if (override := source_pulses_from_env()) is not None:
        return override
    rate = sc.scalar(
        float(os.environ.get(FAKE_RATE_ENV_VAR, '').strip() or '14'), unit='Hz'
    )
    reduced = (rate < TICK_FREQUENCY).value
    return SourcePulsePattern(
        rate=rate, reference=sc.epoch(unit='ns') if reduced else None
    )


def _ticks_ns(ticks: int) -> int:
    """Duration of ``ticks`` tick periods, rounded to the nearest ns, exactly."""
    return (2 * ticks * 1_000_000_000 + 14) // 28


def _reference_ns(source_pulses: SourcePulsePattern) -> int:
    reference = source_pulses.reference
    return 0 if reference is None else int(reference.value.astype('int64'))


class FakeSourcePulses:
    """Assign fake events to the ticks of a reduced-rate source.

    Parameters
    ----------
    source_pulses:
        The fake source pulse pattern, with a rate below 14 Hz.
    rng:
        Random number generator.
    """

    def __init__(
        self, source_pulses: SourcePulsePattern, rng: np.random.Generator
    ) -> None:
        if source_pulses.ticks_per_pulse == 1:
            raise ValueError("FakeSourcePulses requires a reduced source rate.")
        self._ticks_per_pulse = source_pulses.ticks_per_pulse
        self._reference_ns = _reference_ns(source_pulses)
        self._rng = rng

    def next_tick_ns(self, now_ns: int) -> int:
        """ETZ of the first tick at or after ``now_ns``."""
        tick = int(np.ceil((now_ns - self._reference_ns) / TICK_NS))
        return self._reference_ns + _ticks_ns(tick)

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


class FakeTimingStream:
    """Updates of the timing PV counting the beam pulses sent to the target.

    One update per beam pulse of ``source_pulses``, timestamped with the ETZ of
    its tick plus :data:`TIMING_OFFSET_NS`, the counter incremented by one.

    Parameters
    ----------
    source_pulses:
        The fake source pulse pattern.
    start_ns:
        Time of the first update to send, rounded up to a beam pulse.
    """

    def __init__(self, source_pulses: SourcePulsePattern, *, start_ns: int) -> None:
        self._ticks_per_pulse = source_pulses.ticks_per_pulse
        self._reference_ns = _reference_ns(source_pulses)
        period_ns = self._ticks_per_pulse * TICK_NS
        self._next = int(np.ceil((start_ns - self._reference_ns) / period_ns))
        self._count = 0

    def _pulse_ns(self, pulse: int) -> int:
        return self._reference_ns + _ticks_ns(pulse * self._ticks_per_pulse)

    def updates(self, now_ns: int) -> list[tuple[int, int]]:
        """``(timestamp, counter)`` of the beam pulses up to ``now_ns``."""
        updates = []
        while (etz := self._pulse_ns(self._next)) <= now_ns:
            self._count += 1
            updates.append((etz + TIMING_OFFSET_NS, self._count))
            self._next += 1
        return updates
