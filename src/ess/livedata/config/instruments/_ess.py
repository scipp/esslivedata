# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Helpers shared by the ESS instruments, mostly for their stream mappings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import scipp as sc

from ess.livedata import StreamKind
from ess.livedata.config.streams import stream_kind_to_topic
from ess.livedata.config.workflow_spec import MONITORS
from ess.livedata.kafka import InputStreamKey, StreamLUT, StreamMapping

if TYPE_CHECKING:
    from ess.livedata.config import Instrument

#: Generic monitor source names ``cbm0..cbm9`` for instruments without specific
#: monitor information. The range starts at zero to absorb both 0- and 1-based
#: upstream indexing conventions, since the actual convention has been observed
#: to vary.
GENERIC_CBM_MONITORS: tuple[str, ...] = tuple(f'cbm{i}' for i in range(10))

#: Caveat appended to the workflow description when the generic ``cbm`` monitor
#: placeholder is in use. Pass to ``register_monitor_workflow_specs`` via the
#: ``extra_description`` argument.
GENERIC_CBM_DESCRIPTION_NOTE: str = (
    "This instrument uses a generic placeholder covering cbm0..cbm9. cbm0 most "
    "likely does not exist on the real instrument, and few instruments have a "
    "monitor as far as cbm9. The wide range absorbs upstream off-by-one "
    "indexing until the actual monitor configuration is known."
)


def add_cbm_image_view(instrument: Instrument, monitor_names: list[str]) -> None:
    """Add an image view for 32x32 pixellated beam monitors.

    The event ids follow the readout's 2-D beam monitor numbering, 1 + x + 32 * y.
    The run files carry no ``detector_number`` or pixel offsets for these
    monitors, so the orientation of the image is unconfirmed.
    """
    detector_number = sc.arange('detector_number', 1, 32 * 32 + 1, unit=None).fold(
        dim='detector_number', sizes={'y': 32, 'x': 32}
    )
    for name in monitor_names:
        instrument.configure_pixellated_monitor(name, detector_number=detector_number)
    instrument.add_logical_view(
        name='monitor_image',
        title='Beam monitor: image',
        description='Event counts per pixel of a pixellated beam monitor.',
        source_names=monitor_names,
        group=MONITORS,
        output_ndim=2,
        # The monitor_data service does not consume ROI requests.
        roi_support=False,
    )


def _make_cbm_monitors(
    instrument: str,
    monitor_count: int = 10,
    monitor_names: list[str] | None = None,
    cbm_start: int = 1,
) -> StreamLUT:
    # Might also be MONITOR_COUNTS, but topic is supposedly the same.
    topic = stream_kind_to_topic(instrument=instrument, kind=StreamKind.MONITOR_EVENTS)
    if monitor_names is None:
        monitor_names = [f'monitor{i}' for i in range(1, monitor_count + 1)]
    return {
        InputStreamKey(topic=topic, source_name=f'cbm{monitor}'): name
        for monitor, name in enumerate(monitor_names, start=cbm_start)
    }


def _make_dev_detectors(*, instrument: str, detectors: list[str]) -> StreamLUT:
    topic = stream_kind_to_topic(instrument=instrument, kind=StreamKind.DETECTOR_EVENTS)
    return {InputStreamKey(topic=topic, source_name=name): name for name in detectors}


def _make_dev_area_detectors(
    *, instrument: str, area_detectors: list[str]
) -> StreamLUT:
    topic = stream_kind_to_topic(instrument=instrument, kind=StreamKind.AREA_DETECTOR)
    return {
        InputStreamKey(topic=topic, source_name=name): name for name in area_detectors
    }


def _make_dev_logs(*, instrument: str, log_names: list[str]) -> StreamLUT:
    """Create log stream mapping for dev mode where source_name equals internal name."""
    topic = f'{instrument}_motion'
    return {InputStreamKey(topic=topic, source_name=name): name for name in log_names}


def _make_dev_beam_monitors(
    instrument: str, monitor_names: list[str] | None = None
) -> StreamLUT:
    # Might also be MONITOR_COUNTS, but topic is supposedly the same.
    topic = stream_kind_to_topic(instrument=instrument, kind=StreamKind.MONITOR_EVENTS)
    if monitor_names is None:
        monitor_names = [f'monitor{i}' for i in range(1, 11)]
    return {
        InputStreamKey(topic=topic, source_name=f'monitor{i}'): name
        for i, name in enumerate(monitor_names, start=1)
    }


def _make_livedata_topics(instrument: str) -> dict[str, str]:
    """Create common livedata topic configuration for an instrument."""
    return {
        'livedata_commands_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_COMMANDS
        ),
        'livedata_context_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_CONTEXT
        ),
        'livedata_data_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_DATA
        ),
        'livedata_responses_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_RESPONSES
        ),
        'livedata_roi_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_ROI
        ),
        'livedata_status_topic': stream_kind_to_topic(
            instrument=instrument, kind=StreamKind.LIVEDATA_STATUS
        ),
    }


def make_dev_stream_mapping(
    instrument: str,
    *,
    detector_names: list[str],
    area_detector_names: list[str] | None = None,
    monitor_names: list[str] | None = None,
    log_names: list[str] | None = None,
) -> StreamMapping:
    area_detectors = (
        _make_dev_area_detectors(
            instrument=instrument, area_detectors=area_detector_names
        )
        if area_detector_names
        else {}
    )
    logs = (
        _make_dev_logs(instrument=instrument, log_names=log_names)
        if log_names
        else None
    )
    return StreamMapping(
        instrument=instrument,
        detectors=_make_dev_detectors(instrument=instrument, detectors=detector_names),
        monitors=_make_dev_beam_monitors(instrument, monitor_names=monitor_names),
        area_detectors=area_detectors,
        logs=logs,
        **_make_livedata_topics(instrument),
    )


def make_f144_log_lut(instrument: Instrument) -> StreamLUT:
    """StreamLUT from f144 streams' (topic, source) to internal name.

    Skips entries without a topic (synthesised streams, hand-coded entries
    that have not been cross-referenced with a NeXus geometry file yet).
    """
    return {
        InputStreamKey(topic=s.topic, source_name=s.source): name
        for name, s in instrument.f144_streams.items()
        if s.topic is not None
    }


def make_common_stream_mapping_inputs(
    instrument: str,
    *,
    monitors: StreamLUT | None = None,
    monitor_names: list[str] | None = None,
    cbm_start: int = 1,
) -> dict[str, Any]:
    """Assemble the StreamMapping inputs shared by all instruments.

    Parameters
    ----------
    instrument:
        Instrument name, used to derive the topic names.
    monitors:
        Explicit beam-monitor LUT, for instruments whose Kafka source names do
        not follow the ``cbm{i}`` convention. Overrides ``monitor_names`` and
        ``cbm_start``.
    monitor_names:
        Internal monitor names, mapped positionally onto ``cbm{i}`` sources.
    cbm_start:
        Index of the first ``cbm{i}`` source name.
    """
    return {
        'instrument': instrument,
        'monitors': monitors
        if monitors is not None
        else _make_cbm_monitors(
            instrument, monitor_names=monitor_names, cbm_start=cbm_start
        ),
        **_make_livedata_topics(instrument),
    }
