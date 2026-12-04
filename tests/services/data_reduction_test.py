# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import json
import logging
import uuid

import numpy as np
import pytest
import scipp as sc
from streaming_data_types import eventdata_ev44
from structlog.testing import capture_logs

from ess.livedata.config import instrument_registry, workflow_spec
from ess.livedata.config.source_pulses import EVIDENCE_SPACINGS
from ess.livedata.config.workflow_spec import JobId
from ess.livedata.core.job_manager import JobAction, JobCommand
from ess.livedata.services.data_reduction import make_reduction_service_builder
from tests.helpers.livedata_app import LivedataApp


def _job_id(source: str) -> JobId:
    return JobId(source_name=source, job_number=uuid.uuid4())


def _get_workflow_from_registry(
    instrument: str, name: str
) -> tuple[workflow_spec.WorkflowId, workflow_spec.WorkflowSpec]:
    instrument_config = instrument_registry[instrument]
    workflow_registry = instrument_config.workflow_factory
    for wid, spec in workflow_registry.items():
        if spec.name == name:
            return wid, spec
    raise ValueError(f"Workflow {name} not found in specs")


def make_reduction_app(instrument: str) -> LivedataApp:
    builder = make_reduction_service_builder(instrument=instrument)
    return LivedataApp.from_service_builder(builder)


first_source_name = {
    'dummy': 'panel_0',
    'dream': 'mantle_detector',
    'loki': 'loki_detector_0',
    'bifrost': 'unified_detector',
}


@pytest.mark.parametrize("instrument", ['dummy', 'dream'])
def test_can_configure_and_stop_workflow_with_detector(
    instrument: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument=instrument)
    sink = app.sink
    service = app.service
    workflow_name = {
        'dummy': 'total_counts',
        'dream': 'powder_reduction',
    }[instrument]
    n_target = {'dummy': 1, 'dream': 3}[instrument]
    check_counts = instrument != 'dream'
    # WorkflowSpec (second arg) unused here since the workflow does not take params.
    workflow_id, _ = _get_workflow_from_registry(instrument, workflow_name)

    source_name = first_source_name[instrument]
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id(source_name)
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    service.step()
    # Config ack lands on response_messages, not the data sink
    assert len(sink.messages) == 0
    if instrument == 'dream':
        # Powder reduction gates on the detector lookup table.
        app.publish_lookup_tables()
        service.step()

    app.publish_events(size=2000, time=2)
    service.step()
    assert len(sink.messages) == 1 * n_target
    if check_counts:
        # Events before workflow config was published should not be included
        assert sink.messages[0 * n_target].value.values.sum() == 2000
    service.step()
    assert len(sink.messages) == 1 * n_target
    app.publish_events(size=3000, time=4)
    service.step()
    assert len(sink.messages) == 2 * n_target
    if check_counts:
        assert sink.messages[1 * n_target].value.values.sum() == 5000

    # More events but the same time
    app.publish_events(size=1000, time=4)
    # Later time
    app.publish_events(size=1000, time=5)
    service.step()
    assert len(sink.messages) == 3 * n_target
    if check_counts:
        # Result should include previous events with duplicate time
        assert sink.messages[2 * n_target].value.values.sum() == 7000

    # Stop workflow
    command = JobCommand(action=JobAction.stop)
    app.publish_config_message(command)
    app.publish_events(size=1000, time=10)
    service.step()
    app.publish_events(size=1000, time=20)
    service.step()
    assert len(sink.messages) == 3 * n_target


def test_dream_powder_reduction_produces_tof_output(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """DREAM powder reduction outputs I(TOF) alongside I(d) and I(d, 2theta)."""
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='dream')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dream', 'powder_reduction')

    source_name = first_source_name['dream']
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id(source_name)
    )
    app.publish_config_message(workflow_config)
    service.step()
    # Powder reduction gates on the detector lookup table.
    app.publish_lookup_tables()
    service.step()

    app.publish_events(size=2000, time=2)
    service.step()

    outputs: dict[str, sc.DataArray] = {}
    for msg in sink.messages:
        result_key = json.loads(msg.stream.name)
        outputs[result_key['output_name']] = msg.value

    assert 'focussed_data_tof' in outputs
    tof_output = outputs['focussed_data_tof']
    assert isinstance(tof_output, sc.DataArray)
    assert tof_output.dims == ('tof',)
    assert 'tof' in tof_output.coords
    assert tof_output.coords['tof'].unit == 'us'
    assert len(tof_output.coords['tof']) > 0


def test_reduction_starts_over_when_the_source_rate_changes() -> None:
    """A change of the source pulse pattern resets a reduction job.

    The event data carry the pattern they were rebinned to, so results of two
    patterns cannot be summed. The job has to start over instead of failing on
    every batch that follows the change.
    """
    app = make_reduction_app(instrument='dream')
    workflow_id, _ = _get_workflow_from_registry('dream', 'powder_reduction')
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id, job_id=_job_id(first_source_name['dream'])
        )
    )
    app.step()
    # Powder reduction gates on the detector lookup table.
    app.publish_lookup_tables()
    app.step()
    app.publish_events(size=2000, time=2)
    app.step()
    app.publish_events(size=2000, time=3)
    app.step()
    at_14_hz = app.sink.messages[-1].value
    n_messages = len(app.sink.messages)

    stream = instrument_registry['dream'].source_pulse_stream
    for count in range(EVIDENCE_SPACINGS + 1):
        app.publish_log_message(source_name=stream, time=4 + count, value=count)
    app.step()
    app.publish_events(size=2000, time=20)
    app.step()

    assert len(app.sink.messages) > n_messages
    at_1_hz = app.sink.messages[-1].value
    assert sc.identical(at_1_hz.coords['source_period'], sc.scalar(1.0, unit='s'))
    assert at_1_hz.coords['start_time'] > at_14_hz.coords['time']


@pytest.mark.parametrize(
    "instrument",
    [
        'dream',
        pytest.param('loki', marks=pytest.mark.slow),
    ],
)
def test_can_configure_and_stop_workflow_with_detector_and_monitors(
    instrument: str, caplog: pytest.LogCaptureFixture
) -> None:
    if instrument == 'dream':
        # Note we are instead currently testing a workflow without monitors instead.
        # See above.
        pytest.skip("Dream requires upstream fixes for event-mode monitors.")
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument=instrument)
    sink = app.sink
    service = app.service
    workflow_name = {
        'dream': 'powder_reduction',
        'loki': 'i_of_q',
    }[instrument]
    n_target = {'dream': 2, 'loki': 2}[instrument]
    workflow_id, spec = _get_workflow_from_registry(instrument, workflow_name)

    source_name = first_source_name[instrument]
    # Get default aux_source_names from the workflow spec
    aux_source_names = {}
    if spec.aux_sources is not None:
        aux_source_names = spec.aux_sources.get_defaults()
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        aux_source_names=aux_source_names,
        job_id=_job_id(source_name),
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    service.step()
    sink.messages.clear()  # Clear the workflow status message(s), one per source name.

    # LOKI i_of_q is gated on the motors on the chains it reads. The synthesizer emits
    # a device only after all its substreams have arrived, so publish all of them,
    # then step so the gate is open before detector/monitor events arrive.
    if instrument == 'loki':
        config = instrument_registry[instrument]
        for motor in config.transform_streams.values():
            device = config.streams[motor]
            app.publish_log_message(source_name=device.target, time=1, value=0.0)
            app.publish_log_message(source_name=device.idle, time=1, value=1)
            app.publish_log_message(source_name=device.value, time=1, value=0.0)
        # i_of_q also gates on the detector and monitor lookup tables, so they
        # must arrive before detector and monitor events do.
        app.publish_lookup_tables()
        service.step()

    app.publish_events(size=2000, time=2)
    service.step()
    # No monitor data yet, so the workflow was not able to produce a result yet
    assert len(sink.messages) == 0

    # Monitor messages triggers and passes the workflow
    app.publish_monitor_events(size=2000, time=3)
    service.step()
    assert len(sink.messages) == 1 * n_target

    # Once we have monitor data the worklow works even if only detector data comes in.
    # There is currently no "smart" mechanism to check if we have monitor and detector
    # data for the same time (intervals).
    app.publish_events(size=3000, time=4)
    service.step()
    assert len(sink.messages) == 2 * n_target

    # More events but the same time
    app.publish_events(size=1000, time=4)
    # Later time
    app.publish_events(size=1000, time=5)
    service.step()
    assert len(sink.messages) == 3 * n_target

    # Stop workflow
    command = JobCommand(action=JobAction.stop)
    app.publish_config_message(command)
    app.publish_events(size=1000, time=10)
    service.step()
    app.publish_events(size=1000, time=20)
    service.step()
    assert len(sink.messages) == 3 * n_target


#: Motors on the chains a BIFROST Q-map reads: the tank angle moves the detector
#: and analyzers, the goniometers and the rotation stage move the sample.
BIFROST_QMAP_MOTORS = (
    'detector_tank_angle',
    'goniometer_upper',
    'goniometer_lower',
    'sample_rotation',
)


def _start_bifrost_qmap(app: LivedataApp) -> None:
    workflow_id, spec = _get_workflow_from_registry('bifrost', 'qmap')
    aux_source_names = (
        spec.aux_sources.get_defaults() if spec.aux_sources is not None else {}
    )
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        aux_source_names=aux_source_names,
        job_id=_job_id(first_source_name['bifrost']),
    )
    app.publish_config_message(workflow_config)
    app.service.step()
    app.sink.messages.clear()


def _publish_motor(app: LivedataApp, device: str, time: int) -> None:
    # The device synthesizer emits on the parent device name only once all
    # three substreams have arrived in a tick.
    for substream, value in (('target_value', 0.0), ('idle_flag', 1), ('value', 0.0)):
        app.publish_log_message(
            source_name=f'{device}/{substream}', time=time, value=value
        )


def _publish_bifrost_qmap_lookup_table(app: LivedataApp, time: int) -> None:
    # ``publish_events`` hits the first arc (2.7 meV). 5.5 Å is an incident energy
    # of 2.7 meV, so its events land inside the default energy-transfer edges.
    app.publish_lookup_tables(time=time, wavelength=5.5)


def _assert_cut_data_has_counts(app: LivedataApp) -> None:
    outputs = {
        json.loads(msg.stream.name)['output_name']: msg.value
        for msg in app.sink.messages
    }
    cut = outputs['cut_data']
    assert cut.sizes['arc'] == 5
    assert cut.sum().value > 0


@pytest.mark.slow
def test_bifrost_qmap_gate_drops_then_resumes_on_motor_and_table_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bifrost qmap is gated on its context until every stream has published,
    then produces output.

    The Q-map reads the motors on its transformation chains and the streamed
    detector lookup table. The JobManager-level context gate (ADR 0002) keeps
    the job in ``pending_context`` until all of them have arrived, rather than
    letting the first detector batch fail on a missing input.

    The device synthesizer emits on the parent device name only after it has
    merged all three substreams of a motor Device, so each motor publishes all
    three.
    """
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='bifrost')
    _start_bifrost_qmap(app)

    # Events arrive before any context — gate drops them. No crash, no output.
    app.publish_events(size=2000, time=2)
    app.service.step()
    assert len(app.sink.messages) == 0
    # A second batch confirms the gate keeps firing rather than crashing on
    # the second pass.
    app.publish_events(size=2000, time=3)
    app.service.step()
    assert len(app.sink.messages) == 0

    for device in BIFROST_QMAP_MOTORS:
        _publish_motor(app, device, time=4)
    _publish_bifrost_qmap_lookup_table(app, time=4)
    app.service.step()

    # Gate has opened; events arriving now produce output.
    app.sink.messages.clear()
    app.publish_events(size=2000, time=5)
    app.service.step()
    _assert_cut_data_has_counts(app)


@pytest.mark.slow
def test_bifrost_qmap_context_arriving_on_separate_ticks_is_not_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression: a context stream seen while gated must survive to finalize.

    When Bifrost qmap's context streams arrive on *separate* ticks, the first
    (``detector_tank_angle``) is seen while the job is still gated on the rest.
    The JobManager marks it seen but the gated job is skipped, so its value
    never reaches ``set_context`` on that tick. Unless the orchestrator
    re-presents it from the preprocessor's context cache when the gate finally
    opens, it is never fed and the workflow raises at finalize — producing no
    output.

    The sibling test publishes every stream in one tick and so never exercises
    this path. See :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
    """
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='bifrost')
    _start_bifrost_qmap(app)

    # Tick 1: only the first motor arrives. The job is still gated on the rest,
    # so this value is seen-but-not-delivered.
    first, *rest = BIFROST_QMAP_MOTORS
    _publish_motor(app, first, time=4)
    app.service.step()
    assert len(app.sink.messages) == 0

    # Tick 2: the remaining context arrives and the gate opens. The first motor
    # must be refilled from the cache so every stream reaches set_context at once.
    for device in rest:
        _publish_motor(app, device, time=5)
    _publish_bifrost_qmap_lookup_table(app, time=5)
    app.service.step()

    # Tick 3: events now produce output — proving no context landed as None.
    app.sink.messages.clear()
    app.publish_events(size=2000, time=6)
    app.service.step()
    _assert_cut_data_has_counts(app)


@pytest.mark.slow
def test_bifrost_elastic_monitor_qmap_maps_once_motors_and_table_arrive() -> None:
    """The elastic monitor Q-map reduces monitor events, gated on its context.

    Unlike the detector Q-maps its source is a monitor (``elastic_monitor``,
    cbm5), so this exercises the monitor route into ``data_reduction``. The
    tank angle places the monitor and is a4, the sample motors give a3, and the
    detector lookup table converts the events to wavelength.
    """
    app = make_reduction_app(instrument='bifrost')
    workflow_id, _ = _get_workflow_from_registry('bifrost', 'elastic_monitor_qmap')
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id, job_id=_job_id('elastic_monitor')
        )
    )
    app.service.step()
    app.sink.messages.clear()

    app.publish_monitor_events(size=2000, time=2)
    app.service.step()
    assert len(app.sink.messages) == 0

    for device in BIFROST_QMAP_MOTORS:
        _publish_motor(app, device, time=4)
    # At tank angle 0 the monitor scatters by about 149 deg, so 5.5 A gives
    # |Q| = 4 pi sin(74.5 deg) / 5.5 A = 2.2 1/A: both components, and so every
    # event, lie inside the default +-3 1/A edges.
    app.publish_lookup_tables(time=4, wavelength=5.5)
    app.service.step()

    app.sink.messages.clear()
    app.publish_monitor_events(size=2000, time=5)
    app.service.step()
    q_map = app.sink.messages[-1].value
    assert q_map.dims == ('Q_perpendicular', 'Q_parallel')
    assert q_map.sum().value == 2000


def test_can_clear_workflow_via_config(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy', 'total_counts')

    app.publish_events(size=1000, time=0)
    service.step()

    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id('panel_0')
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    app.publish_events(size=2000, time=1)
    app.publish_events(size=3000, time=2)
    service.step()
    # Only the data reduction result; the ack is on response_messages
    assert len(sink.messages) == 1
    assert sink.messages[-1].value.values.sum() == 5000

    model = JobCommand(action=JobAction.reset)
    app.publish_config_message(model)

    app.publish_events(size=1000, time=4)
    service.step()
    assert sink.messages[-1].value.values.sum() == 1000
    app.publish_events(size=1000, time=6)
    service.step()
    assert sink.messages[-1].value.values.sum() == 2000

    app.publish_config_message(model)

    app.publish_events(size=100, time=9)
    service.step()
    assert sink.messages[-1].value.values.sum() == 100
    app.publish_events(size=100, time=10)
    service.step()
    assert sink.messages[-1].value.values.sum() == 200


def test_can_reset_workflow_via_workflow_id_string_command() -> None:
    """A reset keyed by the workflow_id string (the NICOS path) clears the job.

    Exercises the full on-wire schema: a raw command JSON with workflow_id as the
    ``instrument/name/version`` string exported in device_contract.yaml, with no
    job_id and no message_id.
    """
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy', 'total_counts')

    app.publish_config_message(
        workflow_spec.WorkflowConfig(identifier=workflow_id, job_id=_job_id('panel_0'))
    )
    app.publish_events(size=2000, time=1)
    app.publish_events(size=3000, time=2)
    service.step()
    assert sink.messages[-1].value.values.sum() == 5000

    app.publish_command_json(
        json.dumps(
            {
                'kind': 'job_command',
                'action': 'reset',
                'workflow_id': str(workflow_id),
            }
        )
    )
    app.publish_events(size=1000, time=4)
    service.step()
    assert sink.messages[-1].value.values.sum() == 1000


def test_service_can_recover_after_bad_workflow_id_was_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _spec = _get_workflow_from_registry('dummy', 'total_counts')

    identifier = workflow_spec.WorkflowId(
        instrument='dummy', name='abcde12345', version=1
    )
    bad_workflow_id = workflow_spec.WorkflowConfig(
        identifier=identifier,  # Invalid workflow ID
        job_id=_job_id('panel_0'),
    )
    # Trigger workflow start
    app.publish_config_message(bad_workflow_id)

    app.publish_events(size=2000, time=2)
    service.step()
    service.step()
    app.publish_events(size=3000, time=4)
    service.step()

    # No error ack sent when message_id not set (error is logged server-side)
    assert len(sink.messages) == 0

    valid_workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id('panel_0')
    )
    # Trigger workflow start
    app.publish_config_message(valid_workflow_config)
    app.publish_events(size=1000, time=5)
    service.step()
    # Service recovered; data only -- the ack is on response_messages
    assert len(sink.messages) == 1


def test_service_can_recover_after_bad_workflow_param_was_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy', 'total_counts')

    bad_param_value = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        params={'does_not_exist': 1},
        job_id=_job_id('panel_0'),
    )
    # Trigger workflow start
    app.publish_config_message(bad_param_value)

    app.publish_events(size=2000, time=2)
    service.step()
    service.step()
    app.publish_events(size=3000, time=4)
    service.step()
    # No error ack sent when message_id not set (error is logged server-side)
    assert len(sink.messages) == 0

    valid_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, params={}, job_id=_job_id('panel_0')
    )
    # Trigger workflow start
    app.publish_config_message(valid_config)
    app.publish_events(size=1000, time=5)
    service.step()
    # Service recovered; data only -- the ack is on response_messages
    assert len(sink.messages) == 1


def test_active_workflow_keeps_running_when_bad_workflow_id_or_params_were_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy', 'total_counts')

    # Start a valid workflow first
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        job_id=_job_id(first_source_name['dummy']),
    )
    app.publish_config_message(workflow_config)
    service.step()
    # Config ack lands on response_messages, not the data sink
    assert len(sink.messages) == 0

    # Add events and verify workflow is running
    app.publish_events(size=2000, time=2)
    service.step()
    assert len(sink.messages) == 1
    assert sink.messages[0].value.values.sum() == 2000

    # Try to set an invalid workflow ID
    identifier = workflow_spec.WorkflowId(
        instrument='dummy', name='abcde12345', version=1
    )
    bad_workflow_id = workflow_spec.WorkflowConfig(
        identifier=identifier,  # Invalid workflow ID
        params={},
        job_id=_job_id(first_source_name['dummy']),
    )
    app.publish_config_message(bad_workflow_id)

    # Add more events and verify the original workflow is still running
    app.publish_events(size=3000, time=4)
    service.step()
    # No error ack without message_id, just data messages
    assert len(sink.messages) == 2
    assert sink.messages[1].value.values.sum() == 5000

    # Try to set a workflow with invalid parameters
    bad_param_value = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        params={'does_not_exist': 1},  # Invalid parameter
        job_id=_job_id(first_source_name['dummy']),
    )
    app.publish_config_message(bad_param_value)

    # Add more events and verify the original workflow is still running
    app.publish_events(size=1000, time=6)
    service.step()
    # No error ack without message_id, just data messages
    assert len(sink.messages) == 3
    assert sink.messages[2].value.values.sum() == 6000


@pytest.mark.parametrize(
    "data_before_config",
    [False, True],
    ids=["config_before_data", "data_before_config"],
)
def test_workflow_starts_with_specific_source_name(
    data_before_config: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, spec = _get_workflow_from_registry('dummy', 'total_counts')
    source_name = spec.source_names[0]

    # This branch ensures that the service configures the workflow even for source names
    # it has not "seen" yet.
    if data_before_config:
        app.publish_events(size=1000, time=0)
        service.step()
        assert len(sink.messages) == 0

    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id(source_name)
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    # Process config message before data arrives. Without calling step() the order of
    # processing of config vs data messages is not guaranteed.
    service.step()
    sink.messages.clear()  # Clear workflow status message

    app.publish_events(size=2000, time=2)
    service.step()
    assert len(sink.messages) == 1
    # Events before workflow config was published should not be included
    assert sink.messages[0].value.values.sum() == 2000


@pytest.fixture
def configured_dummy_reduction() -> LivedataApp:
    app = make_reduction_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy', 'total_counts')

    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id('panel_0')
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    # Process config message before data arrives. Without calling step() the order of
    # processing of config vs data messages is not guaranteed.
    service.step()
    sink.messages.clear()  # Clear workflow start message
    return app


@pytest.mark.parametrize('n_msg', [0, 1, 10, 100, 1_234])
@pytest.mark.parametrize('n_event', [0, 1, 10, 100, 1_000, 10_000, 100_000])
def test_fully_consumes_long_chain_of_event_messages(
    n_msg: int,
    n_event: int,
    configured_dummy_reduction: LivedataApp,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    app = configured_dummy_reduction
    sink = app.sink

    for i in range(n_msg):
        app.publish_events(size=n_event, time=i, reuse_events=True)
    n_step = 0
    while n_step < n_msg:
        app.step()
        n_step += 1
        accumulated_counts = sink.messages[-1].value.values.sum()
        if accumulated_counts == n_msg * n_event:
            break
    # Fuzzy limit, depends on how many messages the service can consume in one step.
    # Currently it is configured to consume up to 100.
    assert n_step <= max(1, n_msg // 20)


def test_message_with_unknown_schema_is_ignored(
    configured_dummy_reduction: LivedataApp,
) -> None:
    app = configured_dummy_reduction
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    # Unknown schema, should be skipped
    app.publish_data(topic=app.detector_topic, time=1, data=b'corrupt data')
    app.publish_events(size=1000, time=1, reuse_events=True)

    with capture_logs() as captured:
        app.step()

    assert len(sink.messages) == 1
    assert sink.messages[0].value.values.sum() == 2000

    # Check log messages for warnings
    warning_logs = [log for log in captured if log['log_level'] == 'warning']
    assert any("unknown schema" in log['event'] for log in warning_logs)


def test_message_that_cannot_be_decoded_is_ignored(
    configured_dummy_reduction: LivedataApp,
) -> None:
    app = configured_dummy_reduction
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    # Correct schema but invalid data, should be skipped
    app.publish_data(topic=app.detector_topic, time=1, data=b'1234ev44data')
    app.publish_events(size=1000, time=1, reuse_events=True)

    with capture_logs() as captured:
        app.step()

    assert len(sink.messages) == 1
    assert sink.messages[0].value.values.sum() == 2000

    # Check log messages for exceptions
    error_logs = [log for log in captured if log['log_level'] == 'error']
    assert any("Error adapting message" in log['event'] for log in error_logs)
    assert any("unpack_from requires a buffer" in str(log) for log in error_logs)


def test_message_with_bad_ev44_is_ignored(
    configured_dummy_reduction: LivedataApp,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = configured_dummy_reduction
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    bad_events = eventdata_ev44.serialise_ev44(
        source_name='panel_0',
        message_id=0,
        reference_time=[],
        reference_time_index=0,
        time_of_flight=[1, 2],
        pixel_id=[1],  # Invalid, should be the same length as time_of_flight
    )
    app.publish_data(topic=app.detector_topic, time=1, data=bad_events)
    app.publish_events(size=1000, time=1, reuse_events=True)

    # We should have valid data in the *same* batch of messages, but only the bad
    # message should be skipped.
    app.step()
    assert len(sink.messages) == 1
    assert sink.messages[0].value.values.sum() == 2000


def test_message_with_bad_timestamp_is_ignored(
    configured_dummy_reduction: LivedataApp,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = configured_dummy_reduction
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    bad_events = eventdata_ev44.serialise_ev44(
        source_name='panel_0',
        message_id=0,
        reference_time=[],
        reference_time_index=0,
        time_of_flight=[1, 2],
        pixel_id=[1, 2],
    )

    app.publish_data(topic=app.detector_topic, time=np.array([1, 2]), data=bad_events)
    app.publish_events(size=1000, time=1, reuse_events=True)

    # We should have valid data in the *same* batch of messages, but only the bad
    # message should be skipped.
    app.step()
    assert len(sink.messages) == 1
    assert sink.messages[0].value.values.sum() == 2000
