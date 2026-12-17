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
from ess.livedata.config.source_pulses import EVIDENCE_SPACINGS, TICK_NS
from ess.livedata.config.workflow_spec import JobId
from ess.livedata.core.job_manager import JobAction, JobCommand
from ess.livedata.core.message import StreamKind
from ess.livedata.kafka.message_adapter import FakeKafkaMessage
from ess.livedata.services.detector_data import make_detector_service_builder
from tests.helpers.livedata_app import LivedataApp


def _job_id(source: str) -> JobId:
    return JobId(source_name=source, job_number=uuid.uuid4())


def _data_messages(sink) -> list:
    """Workflow result messages, excluding the NICOS device stream."""
    return [m for m in sink.messages if m.stream.kind == StreamKind.LIVEDATA_DATA]


def _n_outputs(instrument: str, name: str | None = None) -> int:
    """Number of data messages one update publishes: one per declared output."""
    _, spec = _get_workflow_from_registry(instrument, name=name)
    return len(spec.outputs.model_fields)


def _get_workflow_from_registry(
    instrument: str, name: str | None = None
) -> tuple[workflow_spec.WorkflowId, workflow_spec.WorkflowSpec]:
    # Assume we can just use the first registered workflow.
    namespace = 'detector_data'
    instrument_config = instrument_registry[instrument]
    workflow_registry = instrument_config.workflow_factory
    for wid, spec in workflow_registry.items():
        if spec.group.name == namespace:
            if name is None or name == spec.name:
                return wid, spec
    raise ValueError(f"Namespace {namespace} not found in specs")


# Pixel weighting off, so that image sums equal the number of published events.
_UNWEIGHTED = {'pixel_weighting': {'enabled': False}}


def make_detector_app(instrument: str) -> LivedataApp:
    builder = make_detector_service_builder(instrument=instrument)
    return LivedataApp.from_service_builder(builder)


detector_source_name = {
    'dummy': 'panel_0',
    'dream': 'mantle_detector',
    'bifrost': 'unified_detector',
    'loki': 'loki_detector_0',
    'nmx': 'detector_panel_0',
    'beer': 'beer_detector_s2',
}


@pytest.mark.parametrize(
    "instrument", ['beer', 'bifrost', 'dummy', 'dream', 'loki', 'nmx']
)
def test_can_configure_and_stop_detector_workflow(
    instrument: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = make_detector_app(instrument)
    sink = app.sink
    service = app.service
    name = 'detector_projection' if instrument == 'dream' else None
    workflow_id, _ = _get_workflow_from_registry(instrument, name=name)

    source_name = detector_source_name[instrument]
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        job_id=_job_id(source_name),
        params=_UNWEIGHTED,
    )
    # Trigger workflow start
    app.publish_config_message(workflow_config)
    service.step()
    # Config ack lands on response_messages, not the data sink
    assert len(_data_messages(sink)) == 0

    if instrument == 'loki':
        # LOKI rear bank consumes the merged detector_carriage device stream;
        # the synthesizer emits only after all three substreams (RBV, VAL,
        # DMOV) have been observed at least once.
        app.publish_log_message(
            source_name='detector_carriage/target_value', time=1, value=5000.0
        )
        app.publish_log_message(
            source_name='detector_carriage/idle_flag', time=1, value=1
        )
        app.publish_log_message(
            source_name='detector_carriage/value', time=1, value=5000.0
        )
    n_out = _n_outputs(instrument, name=name)
    app.publish_events(size=2000, time=2)
    service.step()
    assert len(_data_messages(sink)) == n_out
    assert _data_messages(sink)[0].value.nansum().value == 2000  # cumulative
    assert _data_messages(sink)[1].value.nansum().value == 2000  # current
    # No data -> no data published
    service.step()
    assert len(_data_messages(sink)) == n_out

    app.publish_events(size=3000, time=4)
    service.step()
    assert len(_data_messages(sink)) == 2 * n_out
    assert _data_messages(sink)[n_out].value.nansum().value == 5000  # cumulative
    assert _data_messages(sink)[n_out + 1].value.nansum().value == 3000  # current

    # More events but the same time
    app.publish_events(size=1000, time=4)
    # Later time
    app.publish_events(size=1000, time=5)
    service.step()
    assert len(_data_messages(sink)) == 3 * n_out
    assert _data_messages(sink)[2 * n_out].value.nansum().value == 7000  # cumulative
    assert _data_messages(sink)[2 * n_out + 1].value.nansum().value == 2000  # current

    # Stop workflow
    command = JobCommand(action=JobAction.stop)
    app.publish_config_message(command)
    app.publish_events(size=1000, time=10)
    service.step()
    app.publish_events(size=1000, time=20)
    service.step()
    assert len(_data_messages(sink)) == 3 * n_out


def test_loki_cumulative_resets_when_detector_carriage_moves() -> None:
    """A detector move resets the cumulative histogram in TOA mode.

    LOKI's rear bank (``loki_detector_0``) rides the ``detector_carriage``, whose
    f144 position patches the ``depends_on`` transform live. The geometric xy
    projection stamps that transform as the ``DETECTOR_TRANSFORM`` coord, so a
    move resets the cumulative accumulator instead of summing across the shifted
    screen edges. The view is in its default TOA mode -- position matters here
    even without wavelength, because the move shifts the projection's screen bins.
    """
    app = make_detector_app('loki')
    sink = app.sink
    service = app.service
    # The movable xy projection, not tube_view (which ignores carriage position).
    workflow_id, _ = _get_workflow_from_registry('loki', name='detector_xy_projection')

    source_name = 'loki_detector_0'
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        job_id=_job_id(source_name),
        params=_UNWEIGHTED,
    )
    app.publish_config_message(workflow_config)
    service.step()

    def prime_carriage(*, position: float, time: int) -> None:
        # The rear bank consumes the merged detector_carriage device stream; the
        # synthesizer emits only once all three substreams (RBV, VAL, DMOV) have
        # been observed at least once.
        app.publish_log_message(
            source_name='detector_carriage/target_value', time=time, value=position
        )
        app.publish_log_message(
            source_name='detector_carriage/idle_flag', time=time, value=1
        )
        app.publish_log_message(
            source_name='detector_carriage/value', time=time, value=position
        )

    def move_carriage(*, position: float, time: int) -> None:
        # Once primed, the readback (VAL) alone drives the position. Each substream
        # update emits a merged sample, so the move must use a fresh timestamp: a
        # sample whose time equals the last one is dropped (see ToNXlog.add).
        app.publish_log_message(
            source_name='detector_carriage/value', time=time, value=position
        )

    n_out = _n_outputs('loki', name='detector_xy_projection')

    # Cycle 1: park, accumulate a first batch.
    prime_carriage(position=5000.0, time=1)
    app.publish_events(size=2000, time=2)
    service.step()
    assert len(_data_messages(sink)) == n_out
    assert _data_messages(sink)[0].value.nansum().value == 2000  # cumulative
    assert _data_messages(sink)[1].value.nansum().value == 2000  # current

    # Cycle 2: no move -> cumulative keeps accumulating (no reset).
    app.publish_events(size=3000, time=4)
    service.step()
    assert len(_data_messages(sink)) == 2 * n_out
    assert _data_messages(sink)[n_out].value.nansum().value == 5000  # cumulative
    assert _data_messages(sink)[n_out + 1].value.nansum().value == 3000  # current

    # Cycle 3: move the carriage, then accumulate -> cumulative resets.
    move_carriage(position=6000.0, time=10)
    app.publish_events(size=1000, time=11)
    service.step()
    assert len(_data_messages(sink)) == 3 * n_out
    cumulative = _data_messages(sink)[2 * n_out].value
    current = _data_messages(sink)[2 * n_out + 1].value
    # The pre-move 5000 counts are discarded: cumulative restarts from the move.
    assert cumulative.nansum().value == 1000
    assert sc.allclose(cumulative.data, current.data)


def test_odin_cumulative_resets_when_the_readout_resolution_changes() -> None:
    """A readout reconfiguration resets the cumulative image.

    ODIN's Timepix3 is ingested at reduced resolution: event ids are remapped
    onto a 512x512 grid in the preprocessor, using a stride derived from the
    resolution the detector is currently streaming. That resolution is
    reconfigurable and is not announced on any stream, so it is inferred from
    the ids -- which means it can be revised while a job runs. Counts remapped
    with the old stride land in different pixels than counts remapped with the
    new one, so summing across the revision would produce a blended image.
    ``DownsamplePixelIds`` stamps the resolution as a coord and the cumulative
    accumulator resets on it, exactly as it does on a detector move.
    """
    app = make_detector_app('odin')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('odin')

    source_name = 'timepix3'
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id, job_id=_job_id(source_name), params=_UNWEIGHTED
        )
    )
    service.step()

    n_out = _n_outputs('odin')
    # Only the first rows of the 4096x4096 panel light up, so the ids seen so
    # far are consistent with a much smaller readout.
    app.publish_events(size=2000, time=2, id_range=(1, 100 * 4096))
    service.step()
    assert _data_messages(sink)[0].value.nansum().value == 2000  # cumulative

    # Still nothing above the inferred resolution -> plain accumulation.
    app.publish_events(size=3000, time=4, id_range=(1, 100 * 4096))
    service.step()
    assert _data_messages(sink)[n_out].value.nansum().value == 5000  # cumulative

    # An id from the far corner proves the panel is the full 4096, so the
    # stride changes and the 5000 counts mapped with the old one are discarded.
    app.publish_events(size=1000, time=6, id_range=(4000 * 4096, 4096 * 4096))
    service.step()
    cumulative = _data_messages(sink)[2 * n_out].value
    current = _data_messages(sink)[2 * n_out + 1].value
    assert cumulative.nansum().value == 1000
    assert sc.allclose(cumulative.data, current.data)


def test_magic_projection_stays_gated_until_rotation_readback_arrives() -> None:
    """MAGIC's banks ride rotation stages, so the projection waits for the readback.

    The binding names the merged ``detector_a_rotation`` device stream, which the
    synthesizer emits only once all three substreams have been seen -- exactly what
    the dev fake log producer publishes.
    """
    app = make_detector_app('magic')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('magic', name='detector_projection')

    source_name = 'magic_detector_a'
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id, job_id=_job_id(source_name)
        )
    )
    service.step()

    # Without the rotation context the job is gated: events accumulate, nothing is
    # published.
    app.publish_events(size=1000, time=1)
    service.step()
    assert len(_data_messages(sink)) == 0

    for substream, value in (
        ('detector_a_rotation/target_value', 0.0),
        ('detector_a_rotation/idle_flag', 1.0),
        ('detector_a_rotation/value', 0.0),
    ):
        app.publish_log_message(source_name=substream, time=2, value=value)
    app.publish_events(size=1000, time=3)
    service.step()
    assert len(_data_messages(sink)) > 0


def test_service_can_recover_after_bad_workflow_id_was_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    app = make_detector_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy')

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
    assert len(_data_messages(sink)) == 0

    good_workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id, job_id=_job_id('panel_0')
    )
    # Trigger workflow start
    app.publish_config_message(good_workflow_config)
    app.publish_events(size=1000, time=5)
    service.step()
    # Service recovered; data only -- the ack is on response_messages
    assert len(_data_messages(sink)) == _n_outputs('dummy')


def test_active_workflow_keeps_running_when_bad_workflow_id_was_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    app = make_detector_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy')
    n_out = _n_outputs('dummy')

    # Start a valid workflow first
    workflow_config = workflow_spec.WorkflowConfig(
        identifier=workflow_id,
        job_id=_job_id(detector_source_name['dummy']),
    )
    app.publish_config_message(workflow_config)
    service.step()
    # Config ack lands on response_messages, not the data sink
    assert len(_data_messages(sink)) == 0

    # Add events and verify workflow is running
    app.publish_events(size=2000, time=2)
    service.step()
    assert len(_data_messages(sink)) == n_out
    assert _data_messages(sink)[0].value.values.sum() == 2000

    # Try to set an invalid workflow ID
    bad_workflow_id = workflow_spec.WorkflowConfig(
        identifier=workflow_spec.WorkflowId(
            instrument='dummy', name='abcde12345', version=1
        ),  # Invalid workflow ID
        job_id=_job_id(detector_source_name['dummy']),
    )
    app.publish_config_message(bad_workflow_id)

    # Add more events and verify the original workflow is still running
    app.publish_events(size=3000, time=4)
    service.step()
    # No error ack without message_id, just data messages (two updates)
    assert len(_data_messages(sink)) == 2 * n_out
    assert _data_messages(sink)[n_out].value.values.sum() == 5000  # cumulative


@pytest.fixture
def configured_dummy_detector() -> LivedataApp:
    app = make_detector_app(instrument='dummy')
    sink = app.sink
    service = app.service
    workflow_id, _ = _get_workflow_from_registry('dummy')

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


def test_detector_counts_are_published_as_a_nicos_device(
    configured_dummy_detector: LivedataApp,
) -> None:
    """A running detector view exposes its bank total on the NICOS device topic.

    The device is keyed by the contracted device name rather than by the
    ``ResultKey``, so the job's random ``job_number`` does not reach NICOS, and it
    carries ``start_time`` as the generation marker (see ADR 0006).
    """
    app = configured_dummy_detector
    app.publish_events(size=2000, time=2)
    app.step()

    devices = [
        m for m in app.sink.messages if m.stream.kind == StreamKind.LIVEDATA_NICOS_DATA
    ]
    assert [m.stream.name for m in devices] == [
        'panel_0_counts_total',
        'panel_0_image',
    ]
    counts_total = devices[0].value
    assert counts_total.value == 2000
    assert 'start_time' in counts_total.coords
    assert 'end_time' in counts_total.coords


def test_message_with_unknown_schema_is_ignored(
    configured_dummy_detector: LivedataApp,
) -> None:
    app = configured_dummy_detector
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    # Unknown schema, should be skipped
    app.publish_data(topic=app.detector_topic, time=1, data=b'corrupt data')
    app.publish_events(size=1000, time=1, reuse_events=True)

    with capture_logs() as captured:
        app.step()

    assert len(_data_messages(sink)) == _n_outputs('dummy')
    assert _data_messages(sink)[0].value.values.sum() == 2000

    # Check log messages for warnings
    warning_logs = [log for log in captured if log['log_level'] == 'warning']
    assert any("unknown schema" in log['event'] for log in warning_logs)


def test_message_that_cannot_be_decoded_is_ignored(
    configured_dummy_detector: LivedataApp,
) -> None:
    app = configured_dummy_detector
    sink = app.sink

    app.publish_events(size=1000, time=0, reuse_events=True)
    # Correct schema but invalid data, should be skipped
    app.publish_data(topic=app.detector_topic, time=1, data=b'1234ev44data')
    app.publish_events(size=1000, time=1, reuse_events=True)

    with capture_logs() as captured:
        app.step()

    assert len(_data_messages(sink)) == _n_outputs('dummy')
    assert _data_messages(sink)[0].value.values.sum() == 2000

    # Check log messages for exceptions
    error_logs = [log for log in captured if log['log_level'] == 'error']
    assert any("Error adapting message" in log['event'] for log in error_logs)
    assert any("unpack_from requires a buffer" in str(log) for log in error_logs)


#: An exact tick, small enough for the float seconds of the log helper.
_START_NS = 1000 * 1_000_000_000
_SECOND_NS = 1_000_000_000


def _publish_timing(app: LivedataApp, times_ns: list[int]) -> None:
    """Updates of the timing stream counting the beam pulses at ``times_ns``."""
    stream = instrument_registry[app.instrument].source_pulse_stream
    for count, time_ns in enumerate(times_ns):
        # The PV is timestamped a few ns after the ETZ of the beam tick.
        app.publish_log_message(
            source_name=stream, time=(time_ns + 11) / 1e9, value=count
        )
    app.service.step()


def _publish_regular_timing(app: LivedataApp, *, ticks_per_pulse: int) -> int:
    """Establish a pattern with a pulse every ``ticks_per_pulse`` ticks.

    Returns the ETZ of its newest pulse.
    """
    times_ns = [
        _START_NS + round(k * ticks_per_pulse * TICK_NS)
        for k in range(EVIDENCE_SPACINGS + 1)
    ]
    _publish_timing(app, times_ns)
    return times_ns[-1]


def _publish_1_hz_timing(app: LivedataApp) -> int:
    """Establish a 1 Hz pattern. Returns the ETZ of its newest pulse."""
    return _publish_regular_timing(app, ticks_per_pulse=14)


def _publish_events_after_pulse(
    app: LivedataApp, source_name: str, *, pulse_ns: int, toa_ns: np.ndarray
) -> None:
    """Events arriving ``toa_ns`` after a pulse, one message per 14 Hz tick."""
    detector_number = instrument_registry[app.instrument].get_detector_number(
        source_name
    )
    pixel_id = np.resize(detector_number.values.ravel(), len(toa_ns))
    tick = (toa_ns // TICK_NS).astype(int)
    for k in np.unique(tick):
        etz = pulse_ns + round(k * TICK_NS)
        selected = tick == k
        app.consumer.add_message(
            FakeKafkaMessage(
                value=eventdata_ev44.serialise_ev44(
                    source_name=source_name,
                    message_id=int(k),
                    reference_time=[etz],
                    reference_time_index=[0],
                    time_of_flight=np.round(toa_ns[selected] - k * TICK_NS),
                    pixel_id=pixel_id[selected].astype('int32'),
                ),
                topic=app.detector_topic,
                timestamp=etz,
            )
        )
    app.service.step()


def _latest_outputs(app: LivedataApp, view: str) -> dict[str, sc.DataArray]:
    """The outputs of the newest update of ``view``, by output name."""
    messages = _data_messages(app.sink)
    names = [
        json.loads(m.stream.name)['output_name']
        for m in messages[-_n_outputs(app.instrument, name=view) :]
    ]
    return dict(zip(names, (m.value for m in messages[-len(names) :]), strict=True))


class TestTblFollowsTheSourcePulseStream:
    """TBL derives its source pulse pattern from the accelerator timing stream.

    Without an override in the environment, the service rebins event data to the
    pattern of the timing stream it receives. The TOA view's default edges span
    one source period of the data, and a change of the pattern resets the job.
    """

    SOURCE_NAME = 'he3_bank_0'
    VIEW = 'he3_detector_view'

    @pytest.fixture
    def app(self) -> LivedataApp:
        app = make_detector_app('tbl')
        assert instrument_registry['tbl'].source_pulses_override is None
        workflow_id, _ = _get_workflow_from_registry('tbl', name=self.VIEW)
        app.publish_config_message(
            workflow_spec.WorkflowConfig(
                identifier=workflow_id,
                job_id=_job_id(self.SOURCE_NAME),
                params=_UNWEIGHTED,
            )
        )
        # The view waits for the detector's distance readback.
        app.publish_log_message(
            source_name=f'{self.SOURCE_NAME}/z_distance',
            time=_START_NS / 1e9,
            value=1.0,
        )
        app.service.step()
        return app

    # 3 s between pulses exceeds the int32 ns that event messages carry offsets in.
    @pytest.mark.parametrize('ticks_per_pulse', [14, 7, 42], ids=['1Hz', '2Hz', '3s'])
    def test_toa_view_spans_the_source_period(
        self, app: LivedataApp, ticks_per_pulse: int
    ) -> None:
        period_ns = ticks_per_pulse * TICK_NS
        pulse_ns = _publish_regular_timing(app, ticks_per_pulse=ticks_per_pulse)
        toa_ns = np.linspace(1e6, period_ns - 1e6, 400)
        _publish_events_after_pulse(
            app, self.SOURCE_NAME, pulse_ns=pulse_ns, toa_ns=toa_ns
        )

        spectrum = _latest_outputs(app, self.VIEW)['spectrum_view']
        edges = spectrum.coords['time_of_arrival'].to(unit='ms')
        assert sc.identical(edges[0], sc.scalar(0.0, unit='ms'))
        assert sc.allclose(edges[-1], sc.scalar(period_ns / 1e6, unit='ms'))
        assert spectrum.sum().value == len(toa_ns)

    def test_change_of_source_rate_resets_the_job(self, app: LivedataApp) -> None:
        pulse_ns = _publish_1_hz_timing(app)
        _publish_events_after_pulse(
            app,
            self.SOURCE_NAME,
            pulse_ns=pulse_ns,
            toa_ns=np.linspace(1e6, 999e6, 400),
        )
        assert _latest_outputs(app, self.VIEW)['counts_total_cumulative'].value == 400

        back_to_14_hz = pulse_ns + _SECOND_NS
        _publish_timing(
            app,
            [back_to_14_hz + round(k * TICK_NS) for k in range(EVIDENCE_SPACINGS + 1)],
        )
        toa_ns = np.linspace(1e6, 70e6, 100)
        _publish_events_after_pulse(
            app,
            self.SOURCE_NAME,
            pulse_ns=back_to_14_hz + round((EVIDENCE_SPACINGS + 1) * TICK_NS),
            toa_ns=toa_ns,
        )

        outputs = _latest_outputs(app, self.VIEW)
        assert outputs['counts_total_cumulative'].value == len(toa_ns)
        edges = outputs['spectrum_view'].coords['time_of_arrival'].to(unit='ms')
        assert sc.allclose(edges[-1], sc.scalar(1000 / 14, unit='ms'))


def test_geometric_view_spans_the_second_after_a_pulse_at_1_hz() -> None:
    """A geometric projection resolves its TOA edges like a logical view.

    The projection re-bins the events, so the source period stamped on them has
    to survive it. Otherwise the view would cover one tick of the period only.
    """
    source_name, view = 'mantle_detector', 'detector_projection'
    app = make_detector_app('dream')
    workflow_id, _ = _get_workflow_from_registry('dream', name=view)
    app.publish_config_message(
        workflow_spec.WorkflowConfig(
            identifier=workflow_id, job_id=_job_id(source_name), params=_UNWEIGHTED
        )
    )
    app.service.step()
    pulse_ns = _publish_1_hz_timing(app)
    toa_ns = np.linspace(1e6, 999e6, 400)

    _publish_events_after_pulse(app, source_name, pulse_ns=pulse_ns, toa_ns=toa_ns)

    outputs = _latest_outputs(app, view)
    edges = outputs['roi_spectra_cumulative'].coords['time_of_arrival'].to(unit='ms')
    assert sc.allclose(edges[-1], sc.scalar(1000.0, unit='ms'))
    assert outputs['counts_total_cumulative'].value == len(toa_ns)
    assert outputs['cumulative'].sum().value == len(toa_ns)
