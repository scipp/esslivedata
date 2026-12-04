# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
ODIN instrument stream mapping configuration.
"""

from ess.livedata.config.env import StreamingEnv
from ess.livedata.kafka import InputStreamKey, StreamLUT, StreamMapping

from .._ess import (
    make_common_stream_mapping_inputs,
    make_dev_stream_mapping,
    make_f144_log_lut,
)
from .specs import instrument

# Timepix3 detector_number is 1-based: 1..4096**2.
detector_fakes = {'timepix3': (1, 4096**2)}

# Area detector fakes: detector_name -> (height, width) shape. The camera frames
# are 2048x2048, which would require higher message size limits for dev.
area_detector_fakes = {'orca': (512, 512)}


def _make_odin_detectors() -> StreamLUT:
    """
    Odin detector mapping.

    Input keys based on
    https://confluence.ess.eu/display/ECDC/Kafka+Topics+Overview+for+Instruments
    """
    return {InputStreamKey(topic='odin_detector', source_name='timepix3'): 'timepix3'}
    # The EMPIR data path (a second Timepix3 readout, `timepix3_empir` in the
    # NeXus file) publishes on its own topic. It can replace the line above:
    # return {
    #     InputStreamKey(topic='odin_detector_tpx3_empir', source_name='timepix3'):
    #     'timepix3'
    # }


def _make_odin_area_detectors() -> StreamLUT:
    """ODIN area detector mapping for ad00 schema detectors."""
    return {
        InputStreamKey(
            topic='odin_area_detector_orca', source_name='hama_kfk1'
        ): 'orca',
    }


stream_mapping = {
    StreamingEnv.DEV: make_dev_stream_mapping(
        'odin',
        detector_names=list(detector_fakes),
        area_detector_names=list(area_detector_fakes),
        monitor_names=instrument.monitors,
        log_names=list(instrument.f144_streams),
    ),
    StreamingEnv.PROD: StreamMapping(
        **make_common_stream_mapping_inputs(
            instrument='odin', monitor_names=instrument.monitors
        ),
        detectors=_make_odin_detectors(),
        area_detectors=_make_odin_area_detectors(),
        logs=make_f144_log_lut(instrument),
    ),
}
