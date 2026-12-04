# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

from typing import TYPE_CHECKING

import scipp as sc
import structlog

from ..core.message import StreamId, StreamKind
from ..core.preprocessor import Accumulator, JobBasedPreprocessorFactoryBase
from ..workflows.wavelength_lut_workflow_specs import CHOPPER_CASCADE_SOURCE
from .accumulators import LogData
from .to_nxlog import ToNXlog, nxlog_for_stream

if TYPE_CHECKING:
    from ..config.instrument import Instrument

logger = structlog.get_logger(__name__)

#: Units of synthetic LOG streams, by source name. They are not real upstream
#: f144s and are therefore not declared in :attr:`Instrument.streams`. The
#: ``chopper_cascade`` tick from :class:`ChopperSynthesizer` is the only such
#: stream today; its value is the source period.
_SYNTHETIC_LOG_UNITS: dict[str, str] = {CHOPPER_CASCADE_SOURCE: 's'}

#: Retained samples per log in this service, shallower than
#: :data:`DEFAULT_MAX_SIZE`, which detector and reduction workflows need for their
#: lookups. Here the buffer has a single consumer: the backfill a job receives on
#: activation, published as its first ``delta`` (the wavelength-LUT workflow reads
#: only the newest sample). Retention is therefore a backfill budget, capping both
#: that message and the RAM held for every log stream, plotted or not. Instruments
#: declare hundreds of log streams and the dashboard can start a job for each at
#: one click, which publishes every buffer at once. This keeps a week for a log
#: ticking once a minute -- the regime long experiments depend on -- and ~160 kB
#: of backfill for a 14 Hz chopper. Raise it when a concrete requirement for
#: deeper backfill appears. It must stay well above the samples one stream can
#: deliver between two service cycles, or they are dropped before publication --
#: the gap :class:`TimeseriesStreamProcessor` warns about.
BACKFILL_MAX_SIZE = 10_000


class LogdataPreprocessorFactory(
    JobBasedPreprocessorFactoryBase[LogData, sc.DataArray]
):
    """
    Factory for creating preprocessors for log data.

    Stream metadata (units etc.) is read from :attr:`Instrument.streams`. Sources
    in :data:`_SYNTHETIC_LOG_UNITS` are accepted without a corresponding stream
    record.
    """

    def __init__(self, *, instrument: Instrument) -> None:
        self._instrument = instrument

    def make_preprocessor(self, key: StreamId) -> Accumulator | None:
        match key.kind:
            case StreamKind.DEVICE:
                return nxlog_for_stream(
                    self._instrument.streams.get(key.name),
                    name=key.name,
                    max_size=BACKFILL_MAX_SIZE,
                )
            case StreamKind.LOG:
                accumulator = nxlog_for_stream(
                    self._instrument.streams.get(key.name),
                    name=key.name,
                    max_size=BACKFILL_MAX_SIZE,
                )
                if accumulator is not None:
                    return accumulator
                if (units := _SYNTHETIC_LOG_UNITS.get(key.name)) is not None:
                    return ToNXlog(attrs={'units': units}, max_size=BACKFILL_MAX_SIZE)
                logger.warning(
                    "No attributes found for source name '%s'. "
                    "Messages will be dropped.",
                    key.name,
                )
                return None
            case _:
                return None
