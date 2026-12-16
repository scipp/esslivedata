# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from collections.abc import Sequence

import pytest
import scipp as sc
from ess.reduce.nexus.types import SourcePulsePattern
from structlog.testing import capture_logs

from ess.livedata.config.source_pulses import (
    EVIDENCE_SPACINGS,
    SILENCE_TIMEOUT_NS,
    SourcePulseTracker,
)
from ess.livedata.core.message import Message, MessageSource, StreamId, StreamKind
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.kafka.source_pulse_observer import SourcePulseObserver
from ess.livedata.preprocessors.accumulators import LogData

TIMING = 'source/ni_acq_start_event_counter'
SECOND = 1_000_000_000


class FakeSource(MessageSource[Message]):
    def __init__(self, messages: list[Message]) -> None:
        self.messages = messages

    def get_messages(self) -> Sequence[Message]:
        return self.messages


def _timing(time_ns: int) -> Message:
    return Message(
        stream=StreamId(kind=StreamKind.LOG, name=TIMING),
        value=LogData(time=time_ns, value=1),
    )


def _events(time_ns: int) -> Message:
    return Message(
        timestamp=Timestamp.from_ns(time_ns),
        stream=StreamId(kind=StreamKind.DETECTOR_EVENTS, name='panel'),
        value=None,
    )


@pytest.fixture
def tracker() -> SourcePulseTracker:
    return SourcePulseTracker()


def test_forwards_every_message_and_follows_the_timing_stream(
    tracker: SourcePulseTracker,
) -> None:
    messages = [_timing(k * SECOND) for k in range(EVIDENCE_SPACINGS + 1)]
    observer = SourcePulseObserver(
        FakeSource(messages), stream_name=TIMING, tracker=tracker
    )

    assert observer.get_messages() == messages
    assert tracker.current.ticks_per_pulse == 14


def test_without_stream_only_forwards(tracker: SourcePulseTracker) -> None:
    messages = [_timing(k * SECOND) for k in range(EVIDENCE_SPACINGS + 1)]
    observer = SourcePulseObserver(
        FakeSource(messages), stream_name=None, tracker=tracker
    )

    assert observer.get_messages() == messages
    assert tracker.current == SourcePulsePattern()


def test_event_data_time_detects_silent_timing_stream(
    tracker: SourcePulseTracker,
) -> None:
    source = FakeSource([_timing(k * SECOND) for k in range(EVIDENCE_SPACINGS + 1)])
    observer = SourcePulseObserver(source, stream_name=TIMING, tracker=tracker)
    observer.get_messages()
    source.messages = [_events(EVIDENCE_SPACINGS * SECOND + SILENCE_TIMEOUT_NS + 1)]

    with capture_logs() as logs:
        observer.get_messages()

    assert [log['event'] for log in logs] == ['source_pulses_stream_silent']
    assert tracker.current.ticks_per_pulse == 14


def test_override_ignores_the_timing_stream() -> None:
    override = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'),
        reference=sc.datetime('2026-01-01T00:00:00', unit='ns'),
    )
    tracker = SourcePulseTracker(override)
    observer = SourcePulseObserver(
        FakeSource([_timing(k * SECOND) for k in range(EVIDENCE_SPACINGS + 1)]),
        stream_name=TIMING,
        tracker=tracker,
    )

    observer.get_messages()

    assert tracker.current is override
