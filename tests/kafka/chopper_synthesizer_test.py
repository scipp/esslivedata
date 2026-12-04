# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for the ChopperSynthesizer (chopperless v0 and chopper v1)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from ess.livedata.config.chopper import (
    delay_readback_stream,
    delay_setpoint_stream,
    speed_setpoint_stream,
)
from ess.livedata.config.source_pulses import EVIDENCE_SPACINGS, SourcePulseTracker
from ess.livedata.core.message import Message, MessageSource, StreamId, StreamKind
from ess.livedata.kafka.chopper_synthesizer import (
    CHOPPER_CASCADE_STREAM,
    ChopperSynthesizer,
)
from ess.livedata.preprocessors.accumulators import LogData


class FakeSource(MessageSource[Message]):
    def __init__(self, batches: list[list[Message]] | None = None) -> None:
        self._batches = list(batches or [])

    def get_messages(self) -> Sequence[Message]:
        if not self._batches:
            return []
        return self._batches.pop(0)


def _delay_msg(chopper: str, value: float, time_ns: int = 0) -> Message:
    return Message(
        stream=StreamId(kind=StreamKind.LOG, name=delay_readback_stream(chopper)),
        value=LogData(time=time_ns, value=value),
    )


def _speed_setpoint_msg(chopper: str, value: float, time_ns: int = 0) -> Message:
    return Message(
        stream=StreamId(kind=StreamKind.LOG, name=speed_setpoint_stream(chopper)),
        value=LogData(time=time_ns, value=value),
    )


def _stream_names(messages: Sequence[Message]) -> list[str]:
    return [m.stream.name for m in messages]


# ---------------------------------------------------------------------------
# Chopperless mode (v0)
# ---------------------------------------------------------------------------


def test_chopperless_emits_initial_tick_on_first_call_only():
    src = ChopperSynthesizer(FakeSource([[], [], []]))

    first = list(src.get_messages())
    second = list(src.get_messages())
    third = list(src.get_messages())

    assert len(first) == 1
    assert first[0].stream == CHOPPER_CASCADE_STREAM
    assert isinstance(first[0].value, LogData)
    assert first[0].value.value == pytest.approx(1 / 14)
    assert second == []
    assert third == []


def test_chopperless_passes_through_with_initial_tick_first():
    other = Message(
        stream=StreamId(kind=StreamKind.LOG, name='other_pv'),
        value=LogData(time=0, value=42),
    )
    src = ChopperSynthesizer(FakeSource([[other]]))

    out = list(src.get_messages())

    assert CHOPPER_CASCADE_STREAM in [m.stream for m in out]
    assert other.stream in [m.stream for m in out]
    # Initial tick comes first so the context accumulator caches the trigger
    # before any later-batch consumer races against it.
    assert out[0].stream == CHOPPER_CASCADE_STREAM


def test_chopperless_passthrough_after_initial_tick():
    later = Message(
        stream=StreamId(kind=StreamKind.LOG, name='other_pv'),
        value=LogData(time=1, value=2),
    )
    src = ChopperSynthesizer(FakeSource([[], [later]]))

    _ = list(src.get_messages())
    second = list(src.get_messages())

    assert second == [later]


# ---------------------------------------------------------------------------
# Single-chopper mode (v1)
# ---------------------------------------------------------------------------


@pytest.fixture
def single_chopper() -> dict:
    """Synthesizer config: one chopper, small window, modest tolerance."""
    return {'chopper_names': ['c1'], 'delay_window_size': 5, 'delay_atol': 0.5}


def test_single_chopper_no_initial_tick(single_chopper):
    src = ChopperSynthesizer(FakeSource([[]]), **single_chopper)
    assert list(src.get_messages()) == []


def test_single_chopper_speed_setpoint_passes_through_no_cascade(single_chopper):
    msg = _speed_setpoint_msg('c1', 14.0)
    src = ChopperSynthesizer(FakeSource([[msg]]), **single_chopper)

    # Speed alone does not trigger cascade — delay still missing.
    assert list(src.get_messages()) == [msg]


def test_single_chopper_short_delay_burst_no_emit(single_chopper):
    # Window size 5; only 3 samples — not enough to lock.
    batch = [_delay_msg('c1', 90.0, time_ns=i) for i in range(3)]
    src = ChopperSynthesizer(FakeSource([batch]), **single_chopper)

    # Originals pass through, no synthetic emissions.
    assert list(src.get_messages()) == batch


def test_single_chopper_locks_and_emits_cascade_after_speed(single_chopper):
    # 5 stable delay samples → lock; followed by speed setpoint → cascade.
    delay_batch = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    speed_batch = [_speed_setpoint_msg('c1', 14.0, time_ns=10)]
    src = ChopperSynthesizer(FakeSource([delay_batch, speed_batch]), **single_chopper)

    first = list(src.get_messages())
    streams_first = _stream_names(first)

    # Delay locked → synthetic delay_setpoint emitted; cascade not yet (no speed).
    assert delay_setpoint_stream('c1') in streams_first
    assert CHOPPER_CASCADE_STREAM.name not in streams_first
    assert all(m in first for m in delay_batch)

    second = list(src.get_messages())

    # Speed setpoint arrived → cascade fires (transition to all-locked).
    assert CHOPPER_CASCADE_STREAM.name in _stream_names(second)
    assert all(m in second for m in speed_batch)


def test_single_chopper_delay_setpoint_value_matches_window_mean(single_chopper):
    samples = [89.9, 90.1, 90.0, 90.05, 89.95]
    batch = [_delay_msg('c1', v, time_ns=i) for i, v in enumerate(samples)]
    src = ChopperSynthesizer(FakeSource([batch]), **single_chopper)

    out = list(src.get_messages())

    [setpoint] = [m for m in out if m.stream.name == delay_setpoint_stream('c1')]
    assert setpoint.value.value == pytest.approx(np.mean(samples))


def test_single_chopper_noisy_window_no_lock(single_chopper):
    # Std exceeds atol (0.5) — no lock.
    samples = [85.0, 95.0, 88.0, 92.0, 90.0]
    batch = [_delay_msg('c1', v, time_ns=i) for i, v in enumerate(samples)]
    src = ChopperSynthesizer(FakeSource([batch]), **single_chopper)

    out = list(src.get_messages())

    assert all(m.stream.name != delay_setpoint_stream('c1') for m in out)
    assert all(m.stream != CHOPPER_CASCADE_STREAM for m in out)


def test_single_chopper_setpoint_change_re_emits(single_chopper):
    # Lock at 90, then operator nudges to 100 — second lock emits a new setpoint
    # and a new cascade tick.
    first_window = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    speed = [_speed_setpoint_msg('c1', 14.0, time_ns=10)]
    second_window = [_delay_msg('c1', 100.0, time_ns=20 + i) for i in range(5)]
    src = ChopperSynthesizer(
        FakeSource([first_window, speed, second_window]), **single_chopper
    )

    list(src.get_messages())  # first lock at 90
    list(src.get_messages())  # speed → first cascade
    third = list(src.get_messages())

    setpoints = [m for m in third if m.stream.name == delay_setpoint_stream('c1')]
    cascades = [m for m in third if m.stream == CHOPPER_CASCADE_STREAM]
    assert len(setpoints) == 1
    assert setpoints[0].value.value == pytest.approx(100.0)
    assert len(cascades) == 1


def test_single_chopper_constant_noisy_delay_locks_once(single_chopper):
    # The plateau gate admits windows whose std is up to atol, so window means
    # scatter by themselves. A change threshold of atol mistakes that scatter
    # for a setpoint change: it yields 16 locks on this sequence, i.e. 16
    # wavelength-LUT recomputes, for a delay that never moves.
    atol = single_chopper['delay_atol']
    rng = np.random.default_rng(0)
    batch = [
        _delay_msg('c1', float(v), time_ns=i)
        for i, v in enumerate(rng.normal(90.0, atol, 500))
    ]
    src = ChopperSynthesizer(FakeSource([batch]), **single_chopper)

    out = list(src.get_messages())

    setpoints = [m for m in out if m.stream.name == delay_setpoint_stream('c1')]
    assert len(setpoints) == 1


@pytest.mark.parametrize(('shift_in_atol', 'expect_lock'), [(2.0, False), (4.0, True)])
def test_single_chopper_re_locks_only_beyond_the_admitted_noise(
    single_chopper, shift_in_atol, expect_lock
):
    # Both plateaus are perfectly clean; only their separation decides whether
    # the move counts as a new setpoint.
    shift = shift_in_atol * single_chopper['delay_atol']
    first = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    second = [_delay_msg('c1', 90.0 + shift, time_ns=10 + i) for i in range(5)]
    src = ChopperSynthesizer(FakeSource([first, second]), **single_chopper)

    list(src.get_messages())  # first lock at 90
    out = list(src.get_messages())

    setpoints = [m for m in out if m.stream.name == delay_setpoint_stream('c1')]
    assert [m.value.value for m in setpoints] == (
        [pytest.approx(90.0 + shift)] if expect_lock else []
    )


def test_single_chopper_no_cascade_when_input_unchanged(single_chopper):
    # Once locked, a batch with an unrelated message must not re-emit cascade.
    delay_batch = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    speed_batch = [_speed_setpoint_msg('c1', 14.0, time_ns=10)]
    unrelated = Message(
        stream=StreamId(kind=StreamKind.LOG, name='other_pv'),
        value=LogData(time=20, value=1),
    )
    src = ChopperSynthesizer(
        FakeSource([delay_batch, speed_batch, [unrelated]]), **single_chopper
    )

    list(src.get_messages())  # lock delay
    list(src.get_messages())  # speed → cascade
    third = list(src.get_messages())

    assert third == [unrelated]


def test_single_chopper_speed_change_re_emits_cascade(single_chopper):
    delay_batch = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    speed1 = [_speed_setpoint_msg('c1', 14.0, time_ns=10)]
    speed2 = [_speed_setpoint_msg('c1', 28.0, time_ns=20)]
    src = ChopperSynthesizer(
        FakeSource([delay_batch, speed1, speed2]), **single_chopper
    )

    list(src.get_messages())  # delay lock
    list(src.get_messages())  # first cascade
    third = list(src.get_messages())

    assert any(m.stream == CHOPPER_CASCADE_STREAM for m in third)


def test_single_chopper_speed_setpoint_resend_no_cascade(single_chopper):
    # Upstream f144 may resend the same (timestamp, value) pair every few seconds.
    # Once locked, such resends must not produce a synthetic cascade tick.
    delay_batch = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    speed = _speed_setpoint_msg('c1', 14.0, time_ns=10)
    resend = _speed_setpoint_msg('c1', 14.0, time_ns=10)
    src = ChopperSynthesizer(
        FakeSource([delay_batch, [speed], [resend]]), **single_chopper
    )

    list(src.get_messages())  # delay lock
    list(src.get_messages())  # first cascade
    third = list(src.get_messages())

    assert third == [resend]


def test_multi_chopper_cascade_only_when_all_locked(single_chopper):
    names = ['c1', 'c2']
    config = {'chopper_names': names, 'delay_window_size': 5, 'delay_atol': 0.5}
    c1_delay = [_delay_msg('c1', 90.0, time_ns=i) for i in range(5)]
    c1_speed = [_speed_setpoint_msg('c1', 14.0, time_ns=10)]
    c2_delay = [_delay_msg('c2', 80.0, time_ns=20 + i) for i in range(5)]
    c2_speed = [_speed_setpoint_msg('c2', 14.0, time_ns=30)]
    src = ChopperSynthesizer(
        FakeSource([c1_delay, c1_speed, c2_delay, c2_speed]), **config
    )

    # c1 fully locked, but c2 has no data yet → no cascade.
    list(src.get_messages())
    after_c1 = list(src.get_messages())
    assert all(m.stream != CHOPPER_CASCADE_STREAM for m in after_c1)

    # c2 delay locks (still no c2 speed) → still no cascade.
    after_c2_delay = list(src.get_messages())
    assert all(m.stream != CHOPPER_CASCADE_STREAM for m in after_c2_delay)

    # c2 speed arrives → all locked → cascade.
    after_c2_speed = list(src.get_messages())
    assert any(m.stream == CHOPPER_CASCADE_STREAM for m in after_c2_speed)


# ---------------------------------------------------------------------------
# Source pulse pattern
# ---------------------------------------------------------------------------


def test_change_of_source_pulse_pattern_emits_cascade_tick_once():
    tracker = SourcePulseTracker()
    src = ChopperSynthesizer(FakeSource([[], [], []]), source_pulses=tracker)
    list(src.get_messages())  # initial tick
    for k in range(EVIDENCE_SPACINGS + 1):
        tracker.add_update(k * 1_000_000_000)

    second = list(src.get_messages())
    third = list(src.get_messages())

    assert _stream_names(second) == [CHOPPER_CASCADE_STREAM.name]
    assert third == []


def test_cascade_tick_carries_the_source_period_in_seconds():
    tracker = SourcePulseTracker()
    src = ChopperSynthesizer(FakeSource([[], []]), source_pulses=tracker)
    (at_14_hz,) = src.get_messages()
    for k in range(EVIDENCE_SPACINGS + 1):
        tracker.add_update(k * 1_000_000_000)

    (at_1_hz,) = src.get_messages()

    assert at_14_hz.value.value == pytest.approx(1 / 14)
    assert at_1_hz.value.value == pytest.approx(1.0)
