# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
NMX instrument stream mapping configuration.
"""

from ess.livedata.config.env import StreamingEnv
from ess.livedata.kafka import InputStreamKey, StreamLUT, StreamMapping

from .._ess import (
    make_common_stream_mapping_inputs,
    make_dev_stream_mapping,
    make_f144_log_lut,
)
from .specs import PANEL_RESOLUTION, detector_names, instrument

detector_fakes = {
    name: (i * PANEL_RESOLUTION**2 + 1, (i + 1) * PANEL_RESOLUTION**2)
    for i, name in enumerate(detector_names)
}


def _make_nmx_detectors() -> StreamLUT:
    """
    NMX detector mapping.

    All panels publish under the same source name and are told apart by
    their topic alone, as confirmed for panels 0-2 by the ``topic`` and
    ``source`` attributes the file writer records on each panel's
    ``NXevent_data`` group. No run file contains panel 3 so far; its topic
    follows the same pattern.
    """
    return {
        InputStreamKey(topic=f'nmx_detector_p{panel}', source_name='nmx'): name
        for panel, name in enumerate(detector_names)
    }


stream_mapping = {
    StreamingEnv.DEV: make_dev_stream_mapping(
        'nmx',
        detector_names=list(detector_fakes),
        log_names=list(instrument.f144_streams),
    ),
    StreamingEnv.PROD: StreamMapping(
        **make_common_stream_mapping_inputs(instrument='nmx'),
        detectors=_make_nmx_detectors(),
        logs=make_f144_log_lut(instrument),
    ),
}
