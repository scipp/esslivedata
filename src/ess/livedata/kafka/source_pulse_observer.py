# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Feed the source pulse pattern of a service from the accelerator timing stream.

:class:`SourcePulseObserver` is a :class:`MessageSource` decorator, like
:class:`~ess.livedata.kafka.chopper_synthesizer.ChopperSynthesizer`. It forwards
every message unchanged, so the timing stream still reaches the jobs that consume
it, and updates a :class:`~ess.livedata.config.source_pulses.SourcePulseTracker`
from it. The tracker is shared with the service's preprocessors, which rebin event
data to its current pattern (``ToNXevent_data``).
"""

from __future__ import annotations

from collections.abc import Sequence

from ..config.source_pulses import SourcePulseTracker
from ..core.message import Message, MessageSource, StreamKind

_EVENT_KINDS = frozenset({StreamKind.DETECTOR_EVENTS, StreamKind.MONITOR_EVENTS})


class SourcePulseObserver(MessageSource[Message]):
    """Decorator updating a tracker from the timing stream it forwards.

    Updates of ``stream_name`` are added to the tracker by their payload time,
    the ETZ of the beam pulse they count. The envelope time of event messages,
    their ETZ, is passed on as data time, so that the tracker can tell when the
    timing stream has gone silent while data keep arriving.

    Parameters
    ----------
    wrapped:
        The adapted message source.
    stream_name:
        Name of the timing stream. ``None`` forwards only, e.g. for an instrument
        without the stream.
    tracker:
        The service's source pulse pattern. If it has an override, it ignores
        the updates.
    """

    def __init__(
        self,
        wrapped: MessageSource[Message],
        *,
        stream_name: str | None,
        tracker: SourcePulseTracker,
    ) -> None:
        self._wrapped = wrapped
        self._stream_name = stream_name
        self._tracker = tracker

    def get_messages(self) -> Sequence[Message]:
        messages = self._wrapped.get_messages()
        if self._stream_name is None:
            return messages
        for msg in messages:
            if msg.stream.name == self._stream_name:
                self._tracker.add_update(msg.value.time)
            elif msg.stream.kind in _EVENT_KINDS:
                self._tracker.observe_data_time(msg.timestamp.to_ns())
        return messages
