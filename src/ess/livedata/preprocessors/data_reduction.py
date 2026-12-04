# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

from ..config.instrument import Instrument
from ..config.source_pulses import SourcePulseTracker
from ..core.message import StreamId, StreamKind
from ..core.preprocessor import Accumulator, JobBasedPreprocessorFactoryBase
from .accumulators import Cumulative, LatestValueAccumulator
from .detector_data import make_detector_event_preprocessor
from .to_nxevent_data import ToNXevent_data
from .to_nxlog import nxlog_for_stream


class ReductionPreprocessorFactory(JobBasedPreprocessorFactoryBase):
    """Factory for data reduction preprocessors.

    Parameters
    ----------
    instrument:
        The instrument configuration.
    source_pulses:
        The service's source pulse pattern, which event data are rebinned to.
        Without it the source has a pulse on every 14 Hz tick.
    group_by_pixel:
        Whether to group detector events by pixel in the preprocessor.
    """

    def __init__(
        self,
        *,
        instrument: Instrument,
        source_pulses: SourcePulseTracker | None = None,
        group_by_pixel: bool = True,
    ) -> None:
        super().__init__(instrument=instrument)
        self._source_pulses = source_pulses
        self._group_by_pixel = group_by_pixel

    def make_preprocessor(self, key: StreamId) -> Accumulator | None:
        match key.kind:
            case StreamKind.MONITOR_COUNTS:
                return Cumulative(clear_on_get=True)
            case StreamKind.LOG | StreamKind.DEVICE:
                return nxlog_for_stream(
                    self._instrument.streams.get(key.name), name=key.name
                )
            case StreamKind.MONITOR_EVENTS:
                return ToNXevent_data(self._source_pulses)
            case StreamKind.DETECTOR_EVENTS:
                return make_detector_event_preprocessor(
                    self._instrument,
                    key.name,
                    source_pulses=self._source_pulses,
                    group_by_pixel=self._group_by_pixel,
                )
            case StreamKind.AREA_DETECTOR:
                return Cumulative(clear_on_get=True)
            case StreamKind.LIVEDATA_CONTEXT:
                return LatestValueAccumulator()
            case _:
                return None
