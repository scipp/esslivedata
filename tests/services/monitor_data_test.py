# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Test for the monitor data service.

Note that this uses mostly the same logic as the data reduction service, so the tests
are similar to those in `tests/services/data_reduction_test.py`. Many tests are not
duplicated here.
"""

import json
import logging
import uuid

import pytest
import scipp as sc
from streaming_data_types import eventdata_ev44

from ess.livedata.config import instrument_registry, workflow_spec
from ess.livedata.config.source_pulses import EVIDENCE_SPACINGS
from ess.livedata.config.workflow_spec import JobId
from ess.livedata.core.job_manager import JobAction, JobCommand
from ess.livedata.core.message import StreamKind
from ess.livedata.services.monitor_data import make_monitor_service_builder
from tests.helpers.livedata_app import LivedataApp


def _job_id(source: str) -> JobId:
    return JobId(source_name=source, job_number=uuid.uuid4())


def _data_messages(sink) -> list:
    """Workflow result messages, excluding the NICOS device stream."""
    return [m for m in sink.messages if m.stream.kind == StreamKind.LIVEDATA_DATA]


def _get_workflow_from_registry(
    instrument: str,
) -> tuple[str, workflow_spec.WorkflowSpec]:
    # Currently only one workflow for monitor data, so we can hardcode the name.
    namespace = 'monitor_data'
    instrument_config = instrument_registry[instrument]
    workflow_registry = instrument_config.workflow_factory
    for wid, spec in workflow_registry.items():
        if spec.group.name == namespace:
            return wid, spec
    raise ValueError(f"Namespace {namespace} not found in specs")


def make_monitor_app(instrument: str) -> LivedataApp:
    builder = make_monitor_service_builder(instrument=instrument)
    return LivedataApp.from_service_builder(builder)


first_monitor_source_name = {
    'dummy': 'monitor1',
    'dream': 'monitor_bunker',
    'bifrost': 'psc_monitor',
    'loki': 'beam_monitor_m1',
}


@pytest.mark.parametrize("instrument", ['bifrost', 'dummy', 'dream', 'loki'])
def test_can_configure_and_stop_monitor_workflow(
    instrument: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = make_monitor_app(instrument)
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry(instrument)

    source_name = first_monitor_source_name[instrument]
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id(source_name)
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    service.step()
    # Config ack lands on response_messages, not the data sink
    assert len(sink.messages) == 0

    # Each workflow call returns six results: the cumulative/current histograms
    # plus per-update and cumulative scalar totals (counts_total[_cumulative],
    # counts_in_toa_range[_cumulative]).
    n_target = 6

    def latest_outputs() -> dict[str, object]:
        outputs: dict[str, object] = {}
        for msg in _data_messages(sink)[-n_target:]:
            result_key = json.loads(msg.stream.name)
            outputs[result_key['output_name']] = msg.value
        return outputs

    app.publish_monitor_events(size=2000, time=2)
    service.step()
    assert len(_data_messages(sink)) == n_target
    outputs = latest_outputs()
    assert outputs['cumulative'].values.sum() == 2000
    assert outputs['current'].values.sum() == 2000
    assert outputs['counts_total'].value == 2000
    assert outputs['counts_total_cumulative'].value == 2000
    # No data -> no data published
    service.step()
    assert len(_data_messages(sink)) == n_target

    app.publish_monitor_events(size=3000, time=4)
    service.step()
    assert len(_data_messages(sink)) == 2 * n_target
    outputs = latest_outputs()
    assert outputs['cumulative'].values.sum() == 5000
    assert outputs['current'].values.sum() == 3000
    assert outputs['counts_total'].value == 3000  # per-update resets
    assert outputs['counts_total_cumulative'].value == 5000  # keeps accumulating

    # More events but the same time
    app.publish_monitor_events(size=1000, time=4)
    # Later time
    app.publish_monitor_events(size=1000, time=5)
    service.step()
    assert len(_data_messages(sink)) == 3 * n_target
    assert latest_outputs()['cumulative'].values.sum() == 7000

    # Stop workflow
    command = JobCommand(action=JobAction.stop)
    app.publish_config_message(command)
    app.publish_monitor_events(size=1000, time=10)
    service.step()
    app.publish_monitor_events(size=1000, time=20)
    service.step()
    assert len(_data_messages(sink)) == 3 * n_target


def test_toa_histogram_spans_the_source_period_of_the_timing_stream() -> None:
    instrument = 'loki'
    app = make_monitor_app(instrument)
    workflow_id, _ = _get_workflow_from_registry(instrument)
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id,
            job_id=_job_id(first_monitor_source_name[instrument]),
        )
    )
    app.service.step()
    # Updates of the timing stream one second apart: a 1 Hz source.
    timing_stream = instrument_registry[instrument].source_pulse_stream
    seconds = range(1000, 1000 + EVIDENCE_SPACINGS + 1)
    for count, second in enumerate(seconds):
        app.publish_log_message(source_name=timing_stream, time=second, value=count)
    app.service.step()

    app.publish_monitor_events(size=2000, time=seconds[-1])
    app.service.step()

    cumulative = next(
        m.value
        for m in _data_messages(app.sink)
        if json.loads(m.stream.name)['output_name'] == 'cumulative'
    )
    edges = cumulative.coords['time_of_arrival'].to(unit='ms')
    assert sc.allclose(edges[-1], sc.scalar(1000.0, unit='ms'))


@pytest.mark.parametrize(
    ('instrument', 'monitor', 'kafka_source'),
    [
        ('nmx', 'monitor2', 'monitor2'),
        ('freia', 'monitor_4', 'monitor4'),
        ('freia', 'monitor_5', 'monitor5'),
        ('freia', 'monitor_6', 'monitor6'),
    ],
)
def test_pixellated_monitor_publishes_image_alongside_histogram(
    instrument: str, monitor: str, kafka_source: str
) -> None:
    app = make_monitor_app(instrument)
    workflows = instrument_registry[instrument].workflow_factory
    for name in ('monitor_histogram', 'monitor_image'):
        (workflow_id,) = (wid for wid in workflows if wid.name == name)
        app.publish_config_message(
            workflow_spec.WorkflowConfig(
                identifier=workflow_id, job_id=_job_id(monitor)
            )
        )
    app.service.step()

    # Pixel (x, y) has id 1 + x + 32 * y
    pixel_id = [1 + 3 + 32 * 1] * 5 + [32 * 32] * 2
    app.publish_data(
        topic=app.monitor_topic,
        time=1,
        data=eventdata_ev44.serialise_ev44(
            source_name=kafka_source,
            message_id=0,
            reference_time=[1_000_000_000],
            reference_time_index=0,
            time_of_flight=[10_000_000] * len(pixel_id),
            pixel_id=pixel_id,
        ),
    )
    app.service.step()

    outputs = {}
    for msg in _data_messages(app.sink):
        key = json.loads(msg.stream.name)
        outputs[key['workflow_id']['name'], key['output_name']] = msg.value
    image = outputs['monitor_image', 'current']
    expected = sc.zeros(sizes={'y': 32, 'x': 32}, unit='counts', dtype=image.dtype)
    expected['y', 1]['x', 3].value = 5
    expected['y', 31]['x', 31].value = 2
    assert sc.identical(image.data, expected)
    assert outputs['monitor_histogram', 'current'].sum().value == len(pixel_id)
