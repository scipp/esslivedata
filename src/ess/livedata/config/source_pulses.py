# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Which ticks of the 14 Hz ESS timing system carry a source pulse.

At a reduced source rate (7 Hz or 1 Hz, e.g. during commissioning),
``event_time_zero`` (ETZ) may still mark every 14 Hz tick while only every
``14 Hz / rate``-th tick carries a beam pulse. The backend derives this pattern at
runtime from the accelerator timing stream, the PV :data:`NI_ACQ_START_PV`. It
counts the beam pulses sent to the target, and each update carries the ETZ of
its pulse (plus 11 ns), so the spacings of the updates are multiples of the source
period.
:class:`SourcePulseTracker` derives the pattern from the newest updates with
:func:`ess.reduce.nexus.derive_source_pulse_pattern`.

Two environment variables override the stream with a fixed pattern::

    LIVEDATA_SOURCE_RATE=1                                  # in Hz
    LIVEDATA_SOURCE_PULSE_REFERENCE=2026-11-30T08:00:00.0   # ETZ of one beam pulse, UTC

The override is read once per process, by every backend service and fake
producer alike.
"""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import scipp as sc
import structlog

if TYPE_CHECKING:
    from ess.reduce.nexus import SourcePulseEvidence
    from ess.reduce.nexus.types import SourcePulsePattern

logger = structlog.get_logger(__name__)

RATE_ENV_VAR = 'LIVEDATA_SOURCE_RATE'
REFERENCE_ENV_VAR = 'LIVEDATA_SOURCE_PULSE_REFERENCE'

NI_ACQ_START_PV = 'TD-M:Ctrl-EVR-1:EvtNiAcqStCnt-I'
"""Timing-system PV counting the beam pulses sent to the target.

Its update timestamp is the ETZ of the beam tick plus 11 ns. The instrument's f144
stream of this PV is
:attr:`~ess.livedata.config.instrument.Instrument.source_pulse_stream`.
"""

TICK_FREQUENCY = sc.scalar(14.0, unit='Hz')
"""Frequency of the timing-system ticks that ETZ marks."""

TICK_NS = 1e9 / 14
"""Tick period in ns. Ticks lie on an exact grid of this spacing within each second,
and 14 ticks make one second, so the grid is the same for all times."""

SOURCE_PERIOD_COORD = 'source_period'
"""Scalar coord of event data: the period of the source pulses they were rebinned to.

Stamped by ``ToNXevent_data``. Time-of-arrival edges given in units of the source
period are resolved with it, and jobs reset when it changes (see
:func:`stamped_source_pulses`).
"""

SOURCE_PULSE_REFERENCE_COORD = 'source_pulse_reference'
"""Scalar coord of event data: ETZ of a beam pulse of the pattern they were rebinned to.

Stamped by ``ToNXevent_data``. Jobs reset when it changes, i.e., when the beam
moves to other ticks. With a pulse on every tick it is the epoch, which is a tick
too, so that the coords of the outputs do not come and go with the rate.
"""

EVIDENCE_SPACINGS = 10
"""Number of newest update spacings that the pattern is derived from.

A new rate takes effect only once this many consecutive spacings establish it,
after a rate change for example. With fewer, missed pulses can by chance make all
spacings multiples of twice the ticks per pulse, see
:func:`ess.reduce.nexus.derive_source_pulse_pattern`."""

SUPPORTED_TICKS_PER_PULSE = (1, 2, 14)
"""Ticks per source pulse of the rates ESS operates at: 14 Hz, 7 Hz and 1 Hz.

Other patterns are rejected. This bounds ``event_time_offset`` after rebinning to
1 s, which fits the int32 nanoseconds of ``ToNXevent_data``, and keeps timing data
that are regular by accident, e.g. single shots every few seconds, from merging
ticks.
"""

GRID_TOLERANCE = 0.25
"""Largest distance between equivalent references, in ticks, see
:meth:`SourcePulses.equivalent`."""

SILENCE_TIMEOUT_NS = 60_000_000_000
"""Data time without an update after which :class:`SourcePulseTracker` warns."""


@dataclass(frozen=True, kw_only=True)
class SourcePulses:
    """Which 14 Hz ticks carry a source pulse, i.e., the source pulse pattern.

    The fields of :class:`ess.reduce.nexus.types.SourcePulsePattern`, which
    consumers build from these with :meth:`to_pattern`, restricted to the rates
    ESS operates at (:data:`SUPPORTED_TICKS_PER_PULSE`).

    Parameters
    ----------
    rate:
        Source pulse rate: 14 Hz, 7 Hz or 1 Hz.
    reference:
        ETZ of any one source pulse, as a datetime64 scalar. Required if the rate
        is below 14 Hz.
    """

    rate: sc.Variable = field(default_factory=TICK_FREQUENCY.copy)
    reference: sc.Variable | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rate, sc.Variable) or self.rate.ndim != 0:
            raise TypeError(f"rate must be a scalar variable, got {self.rate!r}.")
        ratio = (TICK_FREQUENCY / self.rate).to(unit='').value
        if not any(math.isclose(ratio, ticks) for ticks in SUPPORTED_TICKS_PER_PULSE):
            raise ValueError(
                "rate must be 14 Hz, 7 Hz or 1 Hz, "
                f"got {self.rate.value} {self.rate.unit}."
            )
        if self.reference is None:
            if self.ticks_per_pulse > 1:
                raise ValueError("A reference is required if the rate is below 14 Hz.")
        elif self.reference.dtype != sc.DType.datetime64 or self.reference.ndim != 0:
            raise ValueError(
                f"reference must be a datetime64 scalar, got {self.reference!r}."
            )

    @property
    def ticks_per_pulse(self) -> int:
        """Number of 14 Hz ticks per source pulse, i.e., ``14 Hz / rate``."""
        return round((TICK_FREQUENCY / self.rate).to(unit='').value)

    @property
    def period(self) -> sc.Variable:
        """Time between consecutive source pulses."""
        return (self.ticks_per_pulse / TICK_FREQUENCY).to(unit='s')

    def equivalent(self, other: SourcePulses) -> bool:
        """Whether ``other`` puts the source pulses on the same ticks.

        Two patterns with the same rate are equivalent if their references are a
        whole number of source periods apart, give or take :data:`GRID_TOLERANCE`.
        """
        if self.ticks_per_pulse != other.ticks_per_pulse:
            return False
        if self.ticks_per_pulse == 1:
            return True
        ticks = _ns(other.reference - self.reference) / TICK_NS
        whole = round(ticks)
        return (
            abs(ticks - whole) <= GRID_TOLERANCE and whole % self.ticks_per_pulse == 0
        )

    @property
    def coords(self) -> dict[str, sc.Variable]:
        """Scalar coords identifying the pattern, stamped on rebinned event data."""
        return {
            SOURCE_PERIOD_COORD: self.period,
            SOURCE_PULSE_REFERENCE_COORD: sc.epoch(unit='ns')
            if self.ticks_per_pulse == 1
            else self.reference.to(unit='ns'),
        }

    def to_pattern(self) -> SourcePulsePattern:
        """The same pattern as essreduce's :class:`SourcePulsePattern`."""
        from ess.reduce.nexus.types import SourcePulsePattern

        return SourcePulsePattern(rate=self.rate, reference=self.reference)

    @classmethod
    def from_env(cls) -> SourcePulses | None:
        """Read the override from the environment, see the module docstring.

        Returns ``None`` if neither variable is set. Raises if the variables are
        malformed or inconsistent, so that a misconfigured deployment fails at
        startup.
        """
        rate = os.environ.get(RATE_ENV_VAR, '').strip()
        reference = os.environ.get(REFERENCE_ENV_VAR, '').strip()
        if not rate and not reference:
            return None
        try:
            return cls(
                rate=sc.scalar(float(rate or '14'), unit='Hz'),
                reference=sc.datetime(reference, unit='ns') if reference else None,
            )
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid source pulse pattern {RATE_ENV_VAR}={rate!r}, "
                f"{REFERENCE_ENV_VAR}={reference!r}: {e}"
            ) from e


def resolve_toa_edges(edges: sc.Variable, data: sc.DataArray) -> sc.Variable:
    """Time-of-arrival edges of ``data`` in a unit of time.

    Dimensionless edges are in units of the source period, the default of
    :class:`~ess.livedata.parameter_models.TOAEdges`. For event data they are
    scaled by the period the events were rebinned to (:data:`SOURCE_PERIOD_COORD`)
    and returned in ms. Event data without that coord raise ``KeyError``: a step
    between ``ToNXevent_data`` and the histogram dropped it, and guessing a period
    would silently cut the time axis. Histograms, i.e., histogram-mode monitors,
    get one tick: their time axis is set by the device and never rebinned. Other
    edges are returned unchanged.
    """
    if edges.unit != sc.units.dimensionless:
        return edges
    period = (
        1 / TICK_FREQUENCY if data.bins is None else data.coords[SOURCE_PERIOD_COORD]
    )
    return (edges * period).to(unit='ms')


def stamped_source_pulses(data: Mapping[str, Any]) -> tuple[float, int] | None:
    """The source pulse pattern stamped on the event data of one batch.

    ``data`` maps stream names to the preprocessed values of a batch. All event
    data of a batch carry the same pattern, since one service rebins them. Returns
    the source period in s and the reference in ns since the epoch, or ``None`` if
    the batch has no event data.
    """
    for value in data.values():
        coords = getattr(value, 'coords', None)
        if coords is not None and SOURCE_PERIOD_COORD in coords:
            return (
                float(coords[SOURCE_PERIOD_COORD].to(unit='s').value),
                _ns(coords[SOURCE_PULSE_REFERENCE_COORD] - sc.epoch(unit='ns')),
            )
    return None


def _ns(duration: sc.Variable) -> int:
    return int(duration.to(unit='ns', dtype='int64').value)


class SourcePulseTracker:
    """The current source pulse pattern of one service, updated at runtime.

    Shared by the component observing the timing stream, which calls
    :meth:`add_update`, and the consumers of the pattern, which read
    :attr:`current`. The pattern is replaced only by one that puts the pulses on
    other ticks, so :attr:`current` keeps its identity, reference included, while
    the beam stays on the same ticks.

    Parameters
    ----------
    override:
        Fixed pattern, e.g. from the environment. Updates are then ignored.
    """

    def __init__(self, override: SourcePulses | None = None) -> None:
        self._override = override
        self._current = SourcePulses() if override is None else override
        self._times: deque[int] = deque(maxlen=EVIDENCE_SPACINGS + 1)
        self._evidence: SourcePulseEvidence | None = None
        self._unsupported: int | None = None
        self._silence_reported = False

    @property
    def current(self) -> SourcePulses:
        """The current pattern."""
        return self._current

    def add_update(self, time_ns: int) -> None:
        """Observe one update of the timing PV, with its timestamp in ns.

        Repeated or out-of-order timestamps, as from forwarder heartbeats, are
        ignored. The pattern is derived from the newest :data:`EVIDENCE_SPACINGS`
        spacings, so silence, i.e., no new updates, holds the last pattern through
        trips and gaps. A regular pattern at a rate ESS does not operate at (see
        :data:`SUPPORTED_TICKS_PER_PULSE`) is logged and treated as 14 Hz.
        """
        from ess.reduce.nexus import derive_source_pulse_pattern

        if self._override is not None or (self._times and time_ns <= self._times[-1]):
            return
        self._times.append(time_ns)
        self._silence_reported = False
        estimate = derive_source_pulse_pattern(
            self._times, min_spacings=EVIDENCE_SPACINGS
        )
        if estimate.evidence.is_contradictory and estimate.evidence != self._evidence:
            logger.warning(
                'source_pulses_unclear',
                evidence=str(estimate.evidence),
                spacings_ns=np.diff(np.asarray(self._times)).tolist(),
            )
        self._evidence = estimate.evidence
        pattern = estimate.pattern
        supported = pattern.ticks_per_pulse in SUPPORTED_TICKS_PER_PULSE
        if not supported and pattern.ticks_per_pulse != self._unsupported:
            logger.warning(
                'source_pulses_unsupported_rate',
                rate_hz=pattern.rate.to(unit='Hz').value,
            )
        self._unsupported = None if supported else pattern.ticks_per_pulse
        pulses = (
            SourcePulses(rate=pattern.rate, reference=pattern.reference)
            if supported
            else SourcePulses()
        )
        if pulses.equivalent(self._current):
            return
        self._current = pulses
        logger.info(
            'source_pulses_changed',
            rate_hz=self._current.rate.to(unit='Hz').value,
            reference=None
            if self._current.reference is None
            else str(self._current.reference.value),
            reason=str(estimate.evidence) if supported else 'unsupported_rate',
        )

    def observe_data_time(self, time_ns: int) -> None:
        """Observe the time of incoming data, e.g., the ETZ of event data.

        Warns once if it is more than :data:`SILENCE_TIMEOUT_NS` past the last
        update. The pattern is held regardless.
        """
        if self._silence_reported or not self._times:
            return
        if time_ns - self._times[-1] > SILENCE_TIMEOUT_NS:
            self._silence_reported = True
            logger.warning(
                'source_pulses_stream_silent',
                silent_s=(time_ns - self._times[-1]) / 1e9,
                holding_rate_hz=self._current.rate.to(unit='Hz').value,
            )
