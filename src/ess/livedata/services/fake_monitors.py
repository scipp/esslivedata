# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import logging
import time
from dataclasses import replace
from typing import Literal, NoReturn

import numpy as np
import scipp as sc
import scippnexus as snx
import structlog
from streaming_data_types import eventdata_ev44

from ess.livedata import Message, MessageSource, Service, StreamId, StreamKind
from ess.livedata.config import config_names
from ess.livedata.config.config_loader import load_config
from ess.livedata.config.instrument import instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.config.streams import stream_kind_to_topic
from ess.livedata.core import IdentityProcessor
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.kafka.message_adapter import AdaptingMessageSource, MessageAdapter
from ess.livedata.kafka.sink import (
    KafkaSink,
    MessageSerializer,
    SerializationError,
    SerializedMessage,
)
from ess.livedata.kafka.sink_serializers import Da00Serializer
from ess.livedata.logging_config import configure_logging
from ess.livedata.services.fake_source_pulses import (
    FakeSourcePulses,
    fake_source_pulses,
)

logger = structlog.get_logger(__name__)


def monitor_events_from_nexus(file_path: str) -> dict[str, sc.DataGroup]:
    """Load monitor events from a NeXus file."""
    with snx.File(file_path, 'r', definitions={}) as f:
        entry = next(iter(f[snx.NXentry].values()))
        instrument = next(iter(entry[snx.NXinstrument].values()))
        monitors = instrument[snx.NXmonitor]
        event_data = {name: mon[snx.NXevent_data] for name, mon in monitors.items()}
        return {
            name: next(iter(eg.values()))[...]
            for name, eg in event_data.items()
            if len(eg) == 1
        }


class FakeMonitorSource(MessageSource[sc.Variable | sc.Dataset]):
    """Fake message source that generates random or NeXus-replayed monitor events."""

    def __init__(
        self,
        *,
        interval_ns: int = int(1e9 / 14),
        instrument: str,
        num_monitors: int | None = None,
        nexus_file: str | None = None,
    ):
        """
        Parameters
        ----------
        num_monitors:
            Number of fake monitors, published as ``monitor1``, ``monitor2``, ...
            The dev stream mapping assigns these to the instrument's monitors in
            declaration order. Defaults to the number of declared monitors, so
            every monitor workflow receives data. Ignored with ``nexus_file``.
        """
        self._rng = np.random.default_rng()
        self._interval_ns = interval_ns
        get_config(instrument)
        if num_monitors is None:
            num_monitors = len(instrument_registry[instrument].monitors)
        self._num_monitors = max(1, min(10, num_monitors))  # Clamp between 1 and 10
        source_pulses = fake_source_pulses()
        self._pulses = (
            None
            if source_pulses.ticks_per_pulse == 1
            else FakeSourcePulses(source_pulses, self._rng)
        )
        self._bank_scales: dict[str, float] = {}

        nexus_data = (
            None if nexus_file is None else monitor_events_from_nexus(nexus_file)
        )
        if nexus_data is None:
            monitor_names = [f"monitor{i + 1}" for i in range(self._num_monitors)]
        else:
            # NeXus group names (beam_monitor_m0, etc.) are internal names, not
            # Kafka source names. Dev LUT expects monitor1, monitor2, ...
            nexus_names = list(nexus_data.keys())
            self._num_monitors = len(nexus_names)
            monitor_names = [f"monitor{i + 1}" for i in range(self._num_monitors)]
            # Re-key NeXus data from NeXus group names to dev source names
            nexus_data = dict(zip(monitor_names, nexus_data.values(), strict=True))
            bank_sizes = {
                name: data['event_time_offset'].size
                for name, data in nexus_data.items()
            }
            logger.info("Loaded monitor event data from %s", nexus_file)
            logger.info(
                "Loaded monitors:\n%s",
                '\n'.join(
                    f'    {nexus_name} -> {source_name}: '
                    f'{bank_sizes[source_name]} events'
                    for nexus_name, source_name in zip(
                        nexus_names, monitor_names, strict=True
                    )
                ),
            )
            largest_size = max(bank_sizes.values())
            self._bank_scales = {
                name: size / largest_size for name, size in bank_sizes.items()
            }

        self._nexus_data = nexus_data
        start = time.time_ns()
        if self._pulses is not None:
            start = self._pulses.next_tick_ns(start)
        self._last_message_time = dict.fromkeys(monitor_names, start)
        self._offset = dict.fromkeys(monitor_names, 0)

    def _make_normal(self, mean: float, std: float, size: int) -> np.ndarray:
        return self._rng.normal(loc=mean, scale=std, size=size).astype(np.int64)

    def get_messages(self) -> list[Message[sc.Variable | sc.Dataset]]:
        current_time = time.time_ns()
        messages = []

        for i, name in enumerate(self._last_message_time):
            if self._nexus_data is not None:
                size = int(10000 * self._bank_scales.get(name, 1.0))
            else:
                # Start with 10000 counts, decrease by ~30% each monitor
                base_size = int(10000 * (0.7**i))
                # Add ~10% noise to the count
                size = max(100, int(self._rng.normal(base_size, base_size * 0.1)))

            # Mean goes from 20ms to 50ms across monitors
            mean_ms = 20 + (30 * i / max(1, self._num_monitors - 1))

            elapsed = current_time - self._last_message_time[name]
            num_intervals = int(elapsed // self._interval_ns)

            for j in range(num_intervals):
                msg_time = self._last_message_time[name] + (j + 1) * self._interval_ns
                messages.append(
                    self._make_message(
                        name=name,
                        size=size,
                        timestamp=Timestamp.from_ns(msg_time),
                        mean_ms=mean_ms,
                    )
                )
            self._last_message_time[name] += num_intervals * self._interval_ns

        return messages

    def _make_message(
        self, name: str, size: int, timestamp: Timestamp, mean_ms: float
    ) -> Message[sc.Variable | sc.Dataset]:
        if self._nexus_data is not None and name in self._nexus_data:
            s = slice(self._offset[name], self._offset[name] + size)
            toa = self._nexus_data[name]['event_time_offset'].values[s]
            pixel_id = self._nexus_data[name]['event_id'].values[s]
            self._offset[name] += size
            if self._offset[name] >= self._nexus_data[name]['event_id'].size:
                self._offset[name] = 0
            ds = sc.Dataset(
                {
                    'time_of_arrival': sc.array(
                        dims=['time_of_arrival'], values=toa, unit='ns'
                    ),
                    'pixel_id': sc.array(
                        dims=['time_of_arrival'], values=pixel_id, unit=None
                    ),
                }
            )
            return Message(
                timestamp=timestamp,
                stream=StreamId(kind=StreamKind.MONITOR_EVENTS, name=name),
                value=ds,
            )

        toa = (
            self._make_normal(mean=int(1e6 * mean_ms), std=10_000_000, size=size)
            if self._pulses is None
            else self._pulses.event_time_offsets(
                etz_ns=timestamp.to_ns(), size=size, mean_ns=1e6 * mean_ms
            )
        )
        var = sc.array(dims=['time_of_arrival'], values=toa, unit='ns')
        return Message(
            timestamp=timestamp,
            stream=StreamId(kind=StreamKind.MONITOR_EVENTS, name=name),
            value=var,
        )


class EventsToHistogramAdapter(
    MessageAdapter[Message[sc.Variable], Message[sc.DataArray]]
):
    def __init__(self, toa: sc.Variable):
        self._toa = toa

    def adapt(self, message: Message[sc.Variable]) -> Message[sc.DataArray]:
        return replace(
            message,
            stream=replace(message.stream, kind=StreamKind.MONITOR_COUNTS),
            value=message.value.hist({self._toa.dim: self._toa}),
        )


class MonitorEv44Serializer(MessageSerializer[sc.Variable | sc.Dataset]):
    """Serializes fake monitor events to ``ev44``."""

    def __init__(self, *, instrument: str) -> None:
        self._instrument = instrument

    def serialize(
        self, message: Message[sc.Variable | sc.Dataset]
    ) -> SerializedMessage:
        if isinstance(message.value, sc.Dataset):
            toa = message.value['time_of_arrival']
            pixel_id = message.value['pixel_id'].values
        else:
            toa = message.value
            pixel_id = np.ones_like(message.value.values)
        if toa.unit != 'ns':
            raise SerializationError(f"Expected unit 'ns', got {toa.unit}")
        topic = stream_kind_to_topic(self._instrument, message.stream.kind)
        try:
            value = eventdata_ev44.serialise_ev44(
                source_name=message.stream.name,
                message_id=0,
                reference_time=message.timestamp.to_ns(),
                reference_time_index=0,
                time_of_flight=toa.values,
                pixel_id=pixel_id,
            )
        except (ValueError, TypeError) as e:
            raise SerializationError(f"Failed to serialize message: {e}") from None
        return SerializedMessage(topic=topic, key=None, value=value)


def run_service(
    *,
    instrument: str,
    mode: Literal['ev44', 'da00'],
    num_monitors: int | None = None,
    nexus_file: str | None = None,
    log_level: int = logging.INFO,
) -> NoReturn:
    from contextlib import ExitStack

    kafka_config = load_config(namespace=config_names.kafka)
    if mode == 'ev44':
        adapter = None
        serializer: MessageSerializer = MonitorEv44Serializer(instrument=instrument)
    else:
        adapter = EventsToHistogramAdapter(
            toa=sc.linspace('frame_time', 0, 71_000_000, num=1001, unit='ns')
        )
        serializer = Da00Serializer(instrument=instrument)

    source = FakeMonitorSource(
        instrument=instrument, num_monitors=num_monitors, nexus_file=nexus_file
    )
    if adapter is not None:
        source = AdaptingMessageSource(source=source, adapter=adapter)

    resources = ExitStack()
    with resources:
        sink = resources.enter_context(
            KafkaSink(kafka_config=kafka_config, serializer=serializer)
        )
        processor = IdentityProcessor(
            source=source,
            sink=sink,
        )
        service = Service(
            processor=processor,
            name=f'{instrument}_fake_{mode}_producer',
            log_level=log_level,
            resources=resources.pop_all(),
        )
        service.start()


def main() -> NoReturn:
    parser = Service.setup_arg_parser(
        'Fake that publishes random da00 or ev44 monitor data', dev_flag=False
    )
    parser.add_argument(
        '--mode',
        choices=['ev44', 'da00'],
        required=True,
        help='Select mode: ev44 or da00',
    )
    parser.add_argument(
        '--nexus-file',
        type=str,
        help=(
            'Path to NeXus file containing monitor event data to replay. '
            'The event data will be looped over indefinitely.'
        ),
    )
    parser.add_argument(
        '--num-monitors',
        type=int,
        default=None,
        choices=range(1, 11),
        metavar='1-10',
        help=(
            'Number of monitors to simulate. If unset, one per monitor the '
            'instrument declares'
        ),
    )
    args = vars(parser.parse_args())

    # Configure logging with parsed arguments
    log_level = getattr(logging, args.pop('log_level'))
    log_json_file = args.pop('log_json_file')
    no_stdout_log = args.pop('no_stdout_log')
    configure_logging(
        level=log_level,
        json_file=log_json_file,
        disable_stdout=no_stdout_log,
    )

    run_service(log_level=log_level, **args)


if __name__ == "__main__":
    main()
