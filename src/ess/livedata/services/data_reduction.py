# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Service that runs a data reduction workflow."""

import logging
from typing import NoReturn

from ess.livedata.config import instrument_registry
from ess.livedata.config.route_derivation import scope_stream_mapping
from ess.livedata.config.source_pulses import SourcePulseTracker
from ess.livedata.config.streams import get_stream_mapping
from ess.livedata.kafka.device_synthesizer import DeviceSynthesizer
from ess.livedata.kafka.routes import RoutingAdapterBuilder
from ess.livedata.kafka.source_pulse_observer import SourcePulseObserver
from ess.livedata.kafka.stream_counter import StreamCounter
from ess.livedata.preprocessors.data_reduction import ReductionPreprocessorFactory
from ess.livedata.service_factory import DataServiceBuilder, DataServiceRunner


def make_reduction_service_builder(
    *,
    instrument: str,
    dev: bool = True,
    log_level: int = logging.INFO,
    group_by_pixel: bool = True,
) -> DataServiceBuilder:
    stream_mapping = get_stream_mapping(instrument=instrument, dev=dev)
    instrument_config = instrument_registry[instrument]
    instrument_config.load_factories()

    scoped = scope_stream_mapping(instrument_config, stream_mapping, 'data_reduction')

    stream_counter = StreamCounter(
        out_of_scope=stream_mapping.input_keys - scoped.input_keys
    )
    adapter = (
        RoutingAdapterBuilder(stream_mapping=scoped, stream_counter=stream_counter)
        .with_routes_from_mapping()
        .with_livedata_commands_route()
        .with_livedata_context_route()
        .with_run_control_route()
        .build()
    )
    service_name = 'data_reduction'
    # Shared by the preprocessors, which rebin event data to its pattern, and the
    # observer of the timing stream, which keeps it current.
    source_pulses = SourcePulseTracker(instrument_config.source_pulses_override)
    preprocessor_factory = ReductionPreprocessorFactory(
        instrument=instrument_config,
        source_pulses=source_pulses,
        group_by_pixel=group_by_pixel,
    )
    devices = instrument_config.devices
    return DataServiceBuilder(
        instrument=instrument,
        name=service_name,
        log_level=log_level,
        adapter=adapter,
        preprocessor_factory=preprocessor_factory,
        stream_counter=stream_counter,
        outer_source_wrapper=lambda src: DeviceSynthesizer(
            SourcePulseObserver(
                src,
                stream_name=instrument_config.source_pulse_stream,
                tracker=source_pulses,
            ),
            devices=devices,
        ),
    )


def main() -> NoReturn:
    runner = DataServiceRunner(
        pretty_name='Data Reduction', make_builder=make_reduction_service_builder
    )
    runner.parser.add_argument(
        '--no-group-by-pixel',
        dest='group_by_pixel',
        action='store_false',
        default=True,
        help='Disable pixel grouping in the preprocessor',
    )
    runner.run()


if __name__ == "__main__":
    main()
