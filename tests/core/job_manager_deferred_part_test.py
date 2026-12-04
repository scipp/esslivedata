# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""The deferred part of a job waits behind its own context gate.

A factory returning a :class:`SplitWorkflow` yields a job whose primary part
gates the job as usual, while the deferred part waits for its own context
(here the lookup table ``lut``) without holding back the primary outputs. See
the 2026-12-04 amendment of
:doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
"""

import uuid

import pytest
import scipp as sc

from ess.livedata.config.workflow_spec import (
    JobId,
    JobSchedule,
    WorkflowConfig,
    WorkflowId,
)
from ess.livedata.core.job import JobResult, JobState
from ess.livedata.core.job_manager import JobFactory, JobManager, WorkflowData
from ess.livedata.core.message import StreamId
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.workflows.workflow_factory import SplitWorkflow

from .job_manager_test import (
    FakeContextCache,
    SimpleTestOutputs,
    _build_instrument_with_streams,
)
from .job_test import NamedOutputProcessor

SOURCE = 'detector1'


class _Lut:
    """Workflow key of the context only the deferred part consumes."""


class _Temp:
    """Workflow key of the context both parts consume."""


class _Roi:
    """Workflow key of the context both parts consume, with a binding default."""


ROI_DEFAULT = 'no roi'


class CountingContextCache(FakeContextCache):
    """Context cache recording how often the gate reads it."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def __call__(self, names: set[str]) -> dict[StreamId, object]:
        self.reads += 1
        return super().__call__(names)


@pytest.fixture
def primary() -> NamedOutputProcessor:
    return NamedOutputProcessor(source=SOURCE, output='toa')


@pytest.fixture
def deferred() -> NamedOutputProcessor:
    processor = NamedOutputProcessor(source=SOURCE, output='wavelength')
    processor.requests_context_streams = {_Lut}
    return processor


@pytest.fixture
def workflow_id_and_factory(
    primary: NamedOutputProcessor, deferred: NamedOutputProcessor
) -> tuple[WorkflowId, JobFactory]:
    instrument = _build_instrument_with_streams()
    instrument.offer_context_stream(workflow_key=_Lut, stream_name='lut')
    handle = instrument.register_spec(
        name='split',
        version=1,
        title='Split',
        source_names=[SOURCE],
        outputs=SimpleTestOutputs,
    )
    handle.add_context_binding(stream_name='temp', workflow_key=_Temp)
    handle.add_context_binding(
        stream_name='roi', workflow_key=_Roi, default=ROI_DEFAULT
    )
    handle.attach_factory()(lambda: SplitWorkflow(primary=primary, deferred=deferred))
    return handle.workflow_id, JobFactory(instrument, service_name='data_reduction')


@pytest.fixture
def cache() -> CountingContextCache:
    return CountingContextCache()


@pytest.fixture(params=[1, 2], ids=['sequential', 'thread_pool'])
def manager(
    request: pytest.FixtureRequest,
    workflow_id_and_factory: tuple[WorkflowId, JobFactory],
    cache: CountingContextCache,
):
    _, factory = workflow_id_and_factory
    manager = JobManager(factory, context_reader=cache, job_threads=request.param)
    yield manager
    manager.shutdown()


@pytest.fixture
def schedule(
    manager: JobManager, workflow_id_and_factory: tuple[WorkflowId, JobFactory]
):
    workflow_id, _ = workflow_id_and_factory

    def schedule(end_time: int | None = None) -> JobId:
        end = None if end_time is None else Timestamp.from_ns(end_time)
        return manager.schedule_job(
            WorkflowConfig(
                identifier=workflow_id,
                job_id=JobId(source_name=SOURCE, job_number=uuid.uuid4()),
                schedule=JobSchedule(end_time=end),
            )
        )

    return schedule


def tick(manager: JobManager, start: int, **context: object) -> list[JobResult]:
    """Push one batch of primary data, plus ``context`` arriving on this tick."""
    data = {StreamId(name=SOURCE): sc.DataArray(sc.scalar(1.0))}
    data.update({StreamId(name=name): value for name, value in context.items()})
    _, results = manager.process_jobs(
        WorkflowData(
            start_time=Timestamp.from_ns(start),
            end_time=Timestamp.from_ns(start + 100),
            data=data,
        )
    )
    return results


def at(ns: int) -> sc.Variable:
    return Timestamp.from_ns(ns).to_scipp()


def output_names(results: list[JobResult]) -> set[str]:
    (result,) = results
    assert result.error_message is None
    return set(result.data)


class TestJobFactorySplitWorkflow:
    def test_each_part_gates_on_bound_streams_and_its_own_requests(
        self,
        workflow_id_and_factory: tuple[WorkflowId, JobFactory],
        primary: NamedOutputProcessor,
        deferred: NamedOutputProcessor,
    ) -> None:
        workflow_id, factory = workflow_id_and_factory
        job_id = JobId(source_name=SOURCE, job_number=uuid.uuid4())

        job = factory.create(
            job_id=job_id, config=WorkflowConfig(identifier=workflow_id, job_id=job_id)
        )

        assert job.gating_streams == {'temp', 'roi'}
        assert job.deferred_gating_streams == {'temp', 'roi', 'lut'}
        assert job.input_stream_names == {'temp', 'roi', 'lut'}
        assert primary.context_keys == {'temp': _Temp, 'roi': _Roi}
        assert deferred.context_keys == {'temp': _Temp, 'roi': _Roi, 'lut': _Lut}


class TestDeferredPartGate:
    def test_primary_outputs_do_not_wait_for_deferred_context(
        self, manager, schedule, cache, deferred
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        job_id = schedule()

        for start in (100, 200):
            assert output_names(tick(manager, start)) == {'toa'}

        status = manager.get_job_status(job_id)
        assert status.state == JobState.warning
        assert status.error_message is None
        assert status.warning_message == (
            'Some outputs are waiting for context streams: lut'
        )
        assert deferred.accumulate_calls == []

    def test_deferred_gate_opens_from_the_cache_with_all_its_context(
        self, manager, schedule, cache, primary, deferred
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        job_id = schedule()
        tick(manager, 100)

        cache.values['lut'] = sc.scalar(1.0)
        results = tick(manager, 200)

        assert output_names(results) == {'toa', 'wavelength'}
        (result,) = results
        assert result.data['toa'].coords['start_time'] == at(100)
        assert result.data['wavelength'].coords['start_time'] == at(200)
        assert {'temp', 'lut'} <= deferred.accumulate_calls[0].keys()
        # Opening re-delivers the shared context to the primary part once.
        assert ['temp' in call for call in primary.accumulate_calls] == [True, True]
        status = manager.get_job_status(job_id)
        assert status.state == JobState.active
        assert status.warning_message is None

    def test_deferred_gate_opens_on_a_stream_arriving_in_the_batch(
        self, manager, schedule, cache, deferred
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        schedule()
        tick(manager, 100)

        results = tick(manager, 200, lut=sc.scalar(1.0))

        assert output_names(results) == {'toa', 'wavelength'}
        assert {'temp', 'lut'} <= deferred.accumulate_calls[0].keys()

    def test_binding_default_is_delivered_when_the_deferred_gate_opens_later(
        self, manager, schedule, cache, primary, deferred
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        schedule()
        tick(manager, 100)
        assert primary.accumulate_calls[0]['roi'] == ROI_DEFAULT

        cache.values['lut'] = sc.scalar(1.0)
        results = tick(manager, 200)

        assert output_names(results) == {'toa', 'wavelength'}
        assert deferred.accumulate_calls[0]['roi'] == ROI_DEFAULT

    def test_deferred_gate_opens_on_the_same_tick_as_the_primary_gate(
        self, manager, schedule, cache, primary, deferred
    ) -> None:
        job_id = schedule()
        assert tick(manager, 100) == []
        assert manager.get_job_status(job_id).state == JobState.pending_context

        cache.values['temp'] = sc.scalar(20.0)
        cache.values['lut'] = sc.scalar(1.0)
        results = tick(manager, 200)

        assert output_names(results) == {'toa', 'wavelength'}
        ((primary_call,), (deferred_call,)) = (
            primary.accumulate_calls,
            deferred.accumulate_calls,
        )
        assert 'temp' in primary_call
        assert {'temp', 'lut'} <= deferred_call.keys()
        assert manager.get_job_status(job_id).state == JobState.active

    def test_deferred_gate_satisfied_before_the_job_exists(
        self, manager, schedule, cache
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        cache.values['lut'] = sc.scalar(1.0)
        job_id = schedule()

        assert output_names(tick(manager, 100)) == {'toa', 'wavelength'}
        status = manager.get_job_status(job_id)
        assert status.state == JobState.active
        assert status.warning_message is None

    def test_reset_clears_both_parts_and_keeps_the_deferred_gate_open(
        self, manager, schedule, cache, deferred
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        cache.values['lut'] = sc.scalar(1.0)
        job_id = schedule()
        tick(manager, 100)

        manager.reset_job(job_id)
        results = tick(manager, 300)

        assert output_names(results) == {'toa', 'wavelength'}
        (result,) = results
        for name in ('toa', 'wavelength'):
            assert sc.identical(result.data[name].data, sc.scalar(1.0))
            assert result.data[name].coords['start_time'] == at(300)
        # An open gate is not refilled: the context is not delivered again.
        assert 'lut' not in deferred.accumulate_calls[-1]

    def test_reset_keeps_the_deferred_wait_warning(
        self, manager, schedule, cache
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        job_id = schedule()
        tick(manager, 100)

        manager.reset_job(job_id)

        status = manager.get_job_status(job_id)
        assert status.state == JobState.warning
        assert 'lut' in status.warning_message

    def test_job_finishing_with_closed_deferred_gate_publishes_primary_outputs(
        self, manager, schedule, cache
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        job_id = schedule(end_time=250)
        tick(manager, 100)

        results = tick(manager, 200)

        assert output_names(results) == {'toa'}
        assert manager.get_job_status(job_id) is None

    @pytest.mark.parametrize(
        ('failure', 'message'),
        [
            ('should_fail_accumulate', 'Deferred part failed to process'),
            ('should_fail_finalize', 'Deferred part failed to compute result'),
        ],
    )
    def test_deferred_failure_keeps_primary_outputs_and_warns(
        self, manager, schedule, cache, deferred, failure: str, message: str
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        cache.values['lut'] = sc.scalar(1.0)
        job_id = schedule()
        setattr(deferred, failure, True)

        results = tick(manager, 100)

        assert output_names(results) == {'toa'}
        status = manager.get_job_status(job_id)
        assert status.state == JobState.warning
        assert status.error_message is None
        assert message in status.warning_message

    def test_context_cache_is_not_read_once_every_gate_is_open(
        self, manager, schedule, cache
    ) -> None:
        cache.values['temp'] = sc.scalar(20.0)
        schedule()
        tick(manager, 100)
        cache.values['lut'] = sc.scalar(1.0)
        tick(manager, 200)
        reads = cache.reads

        tick(manager, 300)
        tick(manager, 400)

        assert cache.reads == reads


def test_reset_of_pending_job_warns_only_of_streams_without_default(
    manager, schedule
) -> None:
    job_id = schedule()
    tick(manager, 100)

    manager.reset_job(job_id)

    status = manager.get_job_status(job_id)
    assert status.state == JobState.pending_context
    assert status.warning_message == 'Waiting for context streams: temp'
