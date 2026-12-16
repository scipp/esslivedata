# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Synthesize a chopper-cascade trigger from chopper PV streams.

The synthesizer is a :class:`MessageSource` decorator: it wraps an
already-adapted source (i.e. domain-level :class:`Message` objects) and:

- Forwards every wrapped message verbatim.
- Tracks per-chopper ``<chopper>/rotation_speed_setpoint`` (clean upstream
  f144) and ``<chopper>/delay`` (noisy readback) values.
- Runs a rolling-window stability detector on each chopper's delay samples;
  when stable and the value differs from the cached locked value by more than
  the noise the window admits, emits a synthetic ``<chopper>/delay_setpoint``
  f144 message.
- When every configured chopper has both a cached ``rotation_speed_setpoint``
  and a stable ``delay_setpoint``, emits a synthetic primary tick on the
  ``chopper_cascade`` logical stream — but only on cycles where one of those
  inputs, or the source pulse pattern, actually changed. The value of the tick
  is the source period in s, which the lookup table is built for.

For chopperless instruments (empty ``chopper_names``) it emits one
``chopper_cascade`` tick on the first ``get_messages`` call and one per change of
the source pulse pattern, and is otherwise a passthrough.

Permanent vs. provisional
--------------------------
Synthesizing the cascade trigger in-process is expected to be *permanent*: an
upstream "all choppers reached setpoints" signal may never exist, so the
firing model (lock all choppers, then tick) lives here for good.

What is *provisional* is the choice of chopper quantities and how each is
treated. Today each chopper contributes a clean ``rotation_speed_setpoint``
(passed through, cached) and a noisy ``delay`` readback (plateau-detected into
a synthetic ``delay_setpoint``). This reflects what the producer currently
streams and that ``DiskChopper.from_nexus`` derives phase from ``delay`` +
``rotation_speed_setpoint`` (production NeXus files carry no ``phase`` field).
Any of this may change: the producer may stream ``phase`` instead of ``delay``,
publish a delay *setpoint* directly (dropping the plateau detection), or add
setpoints for quantities now read back only.

Such a change is not local to this module. The ``(rotation_speed, delay)``
pair and its readback/setpoint split is also encoded in:

- ``config/chopper.py`` — the stream-name conventions and
  ``declare_chopper_setpoint_streams`` (the synthetic streams an instrument
  with choppers auto-declares).
- ``wavelength_lut_workflow.py`` — ``make_chopper_setpoint_keys`` and the
  ``rotation_speed_setpoint``/``delay`` NXlog field names written by
  ``build_disk_choppers_provider``.
- this module — ``_ChopperState`` fields, the stream maps, the per-quantity
  handlers, and ``is_locked``.
- ``attach_wavelength_lut_factory`` — the per-chopper speed/delay context
  bindings.

Adjust all four together when the streamed quantities change.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import structlog

from ..config.chopper import (
    delay_readback_stream,
    delay_setpoint_stream,
    speed_setpoint_stream,
)
from ..config.source_pulses import SourcePulseTracker
from ..core.message import Message, MessageSource, StreamId, StreamKind
from ..core.timestamp import Timestamp
from ..preprocessors.accumulators import LogData
from ..workflows.wavelength_lut_workflow_specs import CHOPPER_CASCADE_SOURCE

if TYPE_CHECKING:
    from ess.reduce.nexus.types import SourcePulsePattern

logger = structlog.get_logger(__name__)

CHOPPER_CASCADE_STREAM = StreamId(kind=StreamKind.LOG, name=CHOPPER_CASCADE_SOURCE)


def _make_chopper_cascade_message(pulses: SourcePulsePattern) -> Message[LogData]:
    """Build the synthetic 'chopper cascade reached setpoints' tick.

    Its arrival drives a recompute (the trigger is the LUT job's ``allow_bypass``
    primary stream), and its value is the source period in s, which the table is
    built for.
    """
    now = Timestamp.now()
    return Message(
        timestamp=now,
        stream=CHOPPER_CASCADE_STREAM,
        value=LogData(time=now.to_ns(), value=pulses.period.to(unit='s').value),
    )


def _make_delay_setpoint_message(
    chopper: str, value: float, time_ns: int
) -> Message[LogData]:
    return Message(
        timestamp=Timestamp.from_ns(time_ns),
        stream=StreamId(kind=StreamKind.LOG, name=delay_setpoint_stream(chopper)),
        value=LogData(time=time_ns, value=value),
    )


#: Multiple of ``atol`` by which a window mean must differ from the locked
#: value to count as a genuine setpoint change.
#:
#: The plateau gate admits windows whose standard deviation is up to ``atol``,
#: so on constant input successive window means scatter by about
#: ``atol * sqrt(2 / window_size)`` all by themselves — and the locked value is
#: itself one of those fluctuated means. A change threshold equal to ``atol``
#: is only a ~2 sigma excursion for the default 5-sample window, so noise alone
#: re-locks, emitting a spurious delay setpoint and a full wavelength-LUT
#: recompute each time. Monte Carlo over windows of 3 to 20 samples at the
#: worst-case noise the gate admits puts the onset of chatter between factors
#: two and three; three is the smallest integer that is clean throughout.
_CHANGE_FACTOR = 3.0


class _StabilityDetector:
    """Rolling-window stability detector.

    Holds the most recent ``window_size`` samples. A "lock" is acquired when
    the window's standard deviation is below ``atol``; the locked value is the
    window mean. Re-locking additionally requires the mean to have moved by
    more than ``_CHANGE_FACTOR * atol``, so that noise the plateau gate lets
    through cannot masquerade as a setpoint change.

    ``atol`` is thus the readback *noise* scale, not the smallest resolvable
    change: genuine changes below ``_CHANGE_FACTOR * atol`` are ignored, and
    the locked value trails the truth by at most that much.
    """

    def __init__(self, *, window_size: int, atol: float) -> None:
        self._buffer: deque[float] = deque(maxlen=window_size)
        self._atol = atol
        self._change_threshold = _CHANGE_FACTOR * atol
        self._locked: float | None = None

    def add(self, sample: float) -> float | None:
        """Append a sample. Return a new locked value if it changed, else None."""
        self._buffer.append(sample)
        if len(self._buffer) < self._buffer.maxlen:
            return None
        arr = np.fromiter(self._buffer, dtype=float)
        if arr.std() >= self._atol:
            return None
        mean = float(arr.mean())
        if self._locked is None or abs(mean - self._locked) > self._change_threshold:
            self._locked = mean
            return mean
        return None

    @property
    def locked(self) -> float | None:
        return self._locked


@dataclass
class _ChopperState:
    detector: _StabilityDetector
    speed_setpoint: float | None = None
    delay_setpoint: float | None = None

    def is_locked(self) -> bool:
        return self.speed_setpoint is not None and self.delay_setpoint is not None


class ChopperSynthesizer(MessageSource[Message]):
    """Decorator that injects synthetic chopper-cascade triggers.

    Two modes:

    - ``chopper_names`` empty (chopperless instrument): emit one
      ``chopper_cascade`` tick on the first ``get_messages`` call, then
      passthrough, except for a tick on each change of ``source_pulses``.
    - ``chopper_names`` non-empty: per-chopper plateau detection on delay,
      pass-through-with-cache for rotation_speed_setpoint, conditional
      ``chopper_cascade`` emission once all choppers are locked.

    ``source_pulses`` is the service's source pulse pattern, kept current by a
    :class:`~ess.livedata.kafka.source_pulse_observer.SourcePulseObserver`
    wrapped inside this synthesizer. A change counts as an input change, and
    every tick carries the period of the current pattern. Without it the source
    has a pulse on every 14 Hz tick.
    """

    def __init__(
        self,
        wrapped: MessageSource[Message],
        *,
        chopper_names: Sequence[str] = (),
        delay_window_size: int = 5,
        delay_atol: float = 1000.0,
        source_pulses: SourcePulseTracker | None = None,
    ) -> None:
        self._wrapped = wrapped
        self._source_pulses = source_pulses or SourcePulseTracker()
        self._pulses = self._source_pulses.current
        self._chopper_names = tuple(chopper_names)
        self._states: dict[str, _ChopperState] = {
            name: _ChopperState(
                detector=_StabilityDetector(
                    window_size=delay_window_size, atol=delay_atol
                )
            )
            for name in self._chopper_names
        }
        self._delay_streams = {
            delay_readback_stream(name): name for name in self._chopper_names
        }
        self._speed_streams = {
            speed_setpoint_stream(name): name for name in self._chopper_names
        }
        self._emitted_initial_tick = False
        self._was_all_locked = False
        if self._chopper_names:
            logger.info(
                'chopper_synthesizer_configured',
                choppers=list(self._chopper_names),
                delay_window_size=delay_window_size,
                delay_atol=delay_atol,
            )

    def get_messages(self) -> Sequence[Message]:
        synthetic: list[Message] = []
        forwarded: list[Message] = []

        any_input_changed = False
        for msg in self._wrapped.get_messages():
            forwarded.append(msg)
            if self._handle_chopper_message(msg, synthetic):
                any_input_changed = True
        if self._source_pulses.current is not self._pulses:
            self._pulses = self._source_pulses.current
            any_input_changed = True

        if not self._chopper_names:
            if any_input_changed or not self._emitted_initial_tick:
                synthetic.append(_make_chopper_cascade_message(self._pulses))
            if not self._emitted_initial_tick:
                self._emitted_initial_tick = True
                logger.info('chopper_cascade_initial_tick_emitted')
        else:
            all_locked = all(s.is_locked() for s in self._states.values())
            if any_input_changed and all_locked:
                synthetic.append(_make_chopper_cascade_message(self._pulses))
                if not self._was_all_locked:
                    logger.info(
                        'chopper_cascade_all_locked',
                        choppers=list(self._chopper_names),
                    )
                else:
                    logger.info('chopper_cascade_emitted')
            self._was_all_locked = all_locked

        return [*synthetic, *forwarded]

    def _handle_chopper_message(self, msg: Message, synthetic: list[Message]) -> bool:
        """Update chopper state from ``msg``. Return True if an input changed."""
        name = msg.stream.name
        chopper = self._delay_streams.get(name)
        if chopper is not None:
            return self._handle_delay_sample(chopper, msg, synthetic)
        chopper = self._speed_streams.get(name)
        if chopper is not None:
            return self._handle_speed_setpoint(chopper, msg)
        return False

    def _handle_delay_sample(
        self, chopper: str, msg: Message, synthetic: list[Message]
    ) -> bool:
        sample = float(msg.value.value)
        new_setpoint = self._states[chopper].detector.add(sample)
        if new_setpoint is None:
            return False
        synthetic.append(
            _make_delay_setpoint_message(chopper, new_setpoint, msg.value.time)
        )
        self._states[chopper].delay_setpoint = new_setpoint
        logger.info('chopper_delay_locked', chopper=chopper, setpoint=new_setpoint)
        return True

    def _handle_speed_setpoint(self, chopper: str, msg: Message) -> bool:
        new_speed = float(msg.value.value)
        state = self._states[chopper]
        if state.speed_setpoint == new_speed:
            return False
        state.speed_setpoint = new_speed
        logger.info('chopper_speed_setpoint_updated', chopper=chopper, value=new_speed)
        return True
