# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Service that processes logdata into timeseries for plotting."""

import logging
from typing import NoReturn

from ess.livedata.config import instrument_registry
from ess.livedata.config.route_derivation import scope_stream_mapping
from ess.livedata.config.source_pulses import SourcePulseTracker
from ess.livedata.config.streams import get_stream_mapping
from ess.livedata.core.message_batcher import NaiveMessageBatcher
from ess.livedata.kafka.chopper_synthesizer import ChopperSynthesizer
from ess.livedata.kafka.device_synthesizer import DeviceSynthesizer
from ess.livedata.kafka.routes import RoutingAdapterBuilder
from ess.livedata.kafka.source_pulse_observer import SourcePulseObserver
from ess.livedata.kafka.stream_counter import StreamCounter
from ess.livedata.preprocessors.timeseries import LogdataPreprocessorFactory
from ess.livedata.service_factory import DataServiceBuilder, DataServiceRunner


def make_timeseries_service_builder(
    *,
    instrument: str,
    dev: bool = True,
    log_level: int = logging.INFO,
) -> DataServiceBuilder:
    stream_mapping = get_stream_mapping(instrument=instrument, dev=dev)
    instrument_obj = instrument_registry[instrument]
    instrument_obj.load_factories()

    scoped = scope_stream_mapping(instrument_obj, stream_mapping, 'timeseries')

    stream_counter = StreamCounter(
        out_of_scope=stream_mapping.input_keys - scoped.input_keys
    )
    adapter = (
        RoutingAdapterBuilder(stream_mapping=scoped, stream_counter=stream_counter)
        .with_routes_from_mapping()
        .with_livedata_commands_route()
        .with_run_control_route()
        .build()
    )
    service_name = 'timeseries'
    preprocessor_factory = LogdataPreprocessorFactory(instrument=instrument_obj)
    # Logs are this service's primary data, so they define data time here instead
    # of bypassing the batcher as in other services (``unclocked_kinds``). The default
    # batcher emits a batch only once it is "complete", i.e., once the first message
    # after the batch interval arrives. For sparse logs that would indefinitely
    # withhold the last log message, so we use the NaiveMessageBatcher, which emits
    # messages as soon as they arrive.
    devices = instrument_obj.devices
    source_pulses = SourcePulseTracker(instrument_obj.source_pulses_override)
    return DataServiceBuilder(
        instrument=instrument,
        name=service_name,
        log_level=log_level,
        adapter=adapter,
        preprocessor_factory=preprocessor_factory,
        stream_counter=stream_counter,
        message_batcher=NaiveMessageBatcher(),
        unclocked_kinds=frozenset(),
        # Wraps the source so the wavelength_lut workflow's primary
        # ``chopper_cascade`` trigger and per-chopper ``delay_setpoint`` streams
        # are synthesized in-process. This in-process synthesis is expected to
        # stay (an upstream cascade-trigger signal may never exist); only which
        # chopper quantities are streamed and how each is treated is provisional.
        # See ChopperSynthesizer for the seam and the sites a change touches.
        # This service has no event data to rebin. The observer tracks the source
        # pulse pattern for the synthesizer, which sends the source period with
        # each trigger of the lookup table and a new trigger when it changes.
        outer_source_wrapper=lambda src: DeviceSynthesizer(
            ChopperSynthesizer(
                SourcePulseObserver(
                    src,
                    stream_name=instrument_obj.source_pulse_stream,
                    tracker=source_pulses,
                ),
                chopper_names=instrument_obj.choppers,
                delay_atol=instrument_obj.chopper_delay_atol_ns,
                source_pulses=source_pulses,
            ),
            devices=devices,
        ),
    )


def main() -> NoReturn:
    runner = DataServiceRunner(
        pretty_name='Logdata to Timeseries',
        make_builder=make_timeseries_service_builder,
    )
    runner.run()


if __name__ == "__main__":
    main()
