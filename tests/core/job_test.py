# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import uuid
from copy import deepcopy
from typing import Any

import pytest
import scipp as sc
from ess.reduce.nexus.types import SourcePulsePattern

from ess.livedata.config.source_pulses import source_pulse_coords
from ess.livedata.config.workflow_spec import JobSchedule, WorkflowId
from ess.livedata.core.job import Job, JobData, JobId, JobResult
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.workflows.workflow_factory import Workflow


class TestJobResult:
    def test_stream_name_uses_default_output_name(self):
        """stream_name uses default output_name; UnrollingSinkAdapter replaces it."""
        workflow_id = WorkflowId(
            instrument="TEST",
            name="test_workflow",
            version=1,
        )
        job_number = uuid.uuid4()
        job_id = JobId(source_name="test_source", job_number=job_number)
        result = JobResult(
            job_id=job_id,
            workflow_id=workflow_id,
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            data=sc.DataGroup({'out': sc.DataArray(sc.scalar(3.14))}),
            error_message=None,
        )
        assert result.stream_name == (
            '{"workflow_id":{"instrument":"TEST",'
            '"name":"test_workflow","version":1},"job_id":{"source_name":"test_source",'
            '"job_number":"' + str(job_number) + '"},"output_name":"result"}'
        )


class FakeProcessor(Workflow):
    """Fake implementation of Workflow for testing."""

    def __init__(self, context_keys: dict[str, Any] | None = None):
        # Implements the optional ``SupportsContext`` capability so JobFactory
        # can inject resolved ContextBinding records after creation. The
        # ``Workflow`` protocol itself stays free of context — see ADR 0003
        # § "Workflow protocol stays pure". JobFactory derives the gate set
        # from ContextBinding records, independent of this capability.
        self.context_keys: dict[str, Any] = dict(context_keys or {})
        # Declared context streams this fake claims its graph asks for; a real
        # workflow derives them from the built graph, a test states them.
        self.requests_context_streams: set[Any] = set()
        self.offered_context_streams: dict[Any, str] = {}
        self.build_calls = 0
        self.data: dict[str, Any] = {}
        self.accumulate_calls = []
        self.finalize_calls = 0
        self.clear_calls = 0
        self.should_fail_accumulate = False
        self.should_fail_finalize = False
        self.fail_finalize_when_empty = False

    def build(
        self,
        *,
        context_keys: dict[str, Any] | None = None,
        transform_streams: dict[str, str] | None = None,
        offered_context_streams: dict[Any, str] | None = None,
    ) -> None:
        if context_keys:
            self.context_keys.update(context_keys)
        self.offered_context_streams = dict(offered_context_streams or {})
        self.context_keys.update(
            {
                self.offered_context_streams[key]: key
                for key in self.requests_context_streams
                if key in self.offered_context_streams
            }
        )
        self.build_calls += 1

    @property
    def requested_context_streams(self) -> frozenset[str]:
        return frozenset(
            self.offered_context_streams[key]
            for key in self.requests_context_streams
            if key in self.offered_context_streams
        )

    def accumulate(
        self, data: dict[str, Any], *, start_time: int, end_time: int
    ) -> None:
        if self.should_fail_accumulate:
            raise RuntimeError("Accumulate failure")
        self.accumulate_calls.append(data.copy())
        for key, value in data.items():
            if key in self.data:
                self.data[key] += value
            else:
                self.data[key] = deepcopy(value)

    def finalize(self) -> dict[str, Any]:
        if self.should_fail_finalize:
            raise RuntimeError("Finalize failure")
        if self.fail_finalize_when_empty and not self.data:
            raise RuntimeError("No data has been added")
        self.finalize_calls += 1
        return self.data.copy()

    def clear(self) -> None:
        self.clear_calls += 1
        self.data.clear()
        self.accumulate_calls.clear()


@pytest.fixture
def fake_processor():
    return FakeProcessor()


@pytest.fixture
def sample_workflow_id():
    return WorkflowId(
        instrument="TEST",
        name="test_workflow",
        version=1,
    )


@pytest.fixture
def sample_job(fake_processor: FakeProcessor, sample_workflow_id: WorkflowId):
    job_id = JobId(source_name="test_source", job_number=1)
    return Job(
        job_id=job_id,
        workflow_id=sample_workflow_id,
        workflow=fake_processor,
        source_names=["test_source"],
        input_streams={"aux_source"},
        gating_streams=set(),
    )


@pytest.fixture
def sample_job_data():
    return JobData(
        start_time=Timestamp.from_ns(100),
        end_time=Timestamp.from_ns(200),
        primary_data={"test_source": sc.scalar(42.0)},
        aux_data={"aux_source": sc.scalar(10.0)},
    )


class TestJobSchedule:
    def test_valid_schedule_with_start_and_end(self):
        """Test creating a valid schedule with start and end times."""
        schedule = JobSchedule(
            start_time=Timestamp.from_ns(100), end_time=Timestamp.from_ns(200)
        )
        assert schedule.start_time == Timestamp.from_ns(100)
        assert schedule.end_time == Timestamp.from_ns(200)

    def test_valid_schedule_with_immediate_start_and_end(self):
        """Test creating a valid schedule with immediate start (-1) and end time."""
        schedule = JobSchedule(
            start_time=Timestamp.from_ns(-1), end_time=Timestamp.from_ns(100)
        )
        assert schedule.start_time == Timestamp.from_ns(-1)
        assert schedule.end_time == Timestamp.from_ns(100)

    def test_valid_schedule_with_no_end_time(self):
        """Test creating a valid schedule with no end time (None)."""
        schedule = JobSchedule(start_time=Timestamp.from_ns(100), end_time=None)
        assert schedule.start_time == Timestamp.from_ns(100)
        assert schedule.end_time is None

    def test_valid_schedule_defaults(self):
        """Test creating a schedule with default values."""
        schedule = JobSchedule()
        assert schedule.start_time is None
        assert schedule.end_time is None

    def test_invalid_schedule_end_before_start(self):
        """Test that end_time < start_time raises ValueError."""
        with pytest.raises(
            ValueError,
            match=r"Job end_time=Timestamp.*must be greater than start_time",
        ):
            JobSchedule(
                start_time=Timestamp.from_ns(200), end_time=Timestamp.from_ns(100)
            )

    def test_invalid_schedule_end_equals_start(self):
        """Test that end_time == start_time raises ValueError."""
        with pytest.raises(
            ValueError,
            match=r"Job end_time=Timestamp.*must be greater than start_time",
        ):
            JobSchedule(
                start_time=Timestamp.from_ns(100), end_time=Timestamp.from_ns(100)
            )

    def test_valid_schedule_negative_start_times_other_than_minus_one(self):
        """Test that negative start times other than -1 are treated as regular times."""
        schedule = JobSchedule(
            start_time=Timestamp.from_ns(-100), end_time=Timestamp.from_ns(200)
        )
        assert schedule.start_time == Timestamp.from_ns(-100)
        assert schedule.end_time == Timestamp.from_ns(200)

    def test_invalid_schedule_negative_start_with_equal_end(self):
        """Test that negative start time (not -1) with equal end time still raises."""
        with pytest.raises(
            ValueError,
            match=r"Job end_time=Timestamp.*must be greater than start_time",
        ):
            JobSchedule(
                start_time=Timestamp.from_ns(-50), end_time=Timestamp.from_ns(-50)
            )


class TestJob:
    def test_initial_state(self, sample_job):
        """Test initial state of a Job."""
        assert sample_job.start_time is None
        assert sample_job.end_time is None

    def test_add_data_sets_times(self, sample_job, sample_job_data):
        """Test that adding data sets start and end times."""
        status = sample_job.add(sample_job_data)

        assert not status.has_error
        assert status.error_message is None
        assert sample_job.start_time == Timestamp.from_ns(100)
        assert sample_job.end_time == Timestamp.from_ns(200)

    def test_add_data_multiple_times_updates_end_time(self, sample_job):
        """Test that adding data multiple times only updates end time."""
        data1 = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(150),
            primary_data={"test_source": sc.scalar(10.0)},
            aux_data={},
        )
        data2 = JobData(
            start_time=Timestamp.from_ns(120),
            end_time=Timestamp.from_ns(250),
            primary_data={"test_source": sc.scalar(20.0)},
            aux_data={},
        )

        status1 = sample_job.add(data1)
        assert not status1.has_error
        assert sample_job.start_time == Timestamp.from_ns(100)
        assert sample_job.end_time == Timestamp.from_ns(150)

        status2 = sample_job.add(data2)
        assert not status2.has_error
        assert sample_job.start_time == Timestamp.from_ns(100)  # Should not change
        assert sample_job.end_time == Timestamp.from_ns(250)  # Should update

    def test_start_time_relatches_when_data_ends_before_it(self, sample_job):
        """A start time later than the newest data is contradicted by the data.

        A batch built from a single far-future message anchors on that message,
        so the job's first start time can land outside its stream's timeline.
        Keeping it would leave every later result with start_time > end_time.
        """
        poisoned = JobData(
            start_time=Timestamp.from_ns(10**18),
            end_time=Timestamp.from_ns(10**18),
            primary_data={"test_source": sc.scalar(10.0)},
            aux_data={},
        )
        real = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(20.0)},
            aux_data={},
        )

        sample_job.add(poisoned)
        assert sample_job.start_time == Timestamp.from_ns(10**18)

        sample_job.add(real)
        assert sample_job.start_time == Timestamp.from_ns(100)
        assert sample_job.end_time == Timestamp.from_ns(200)

    def test_start_time_survives_end_time_moving_backwards_within_the_job(
        self, sample_job
    ):
        """Only a contradiction re-latches: the batchers legitimately move
        ``end_time`` backwards when recovering a misplaced window, and the job
        start must survive that."""
        first = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(500),
            primary_data={"test_source": sc.scalar(10.0)},
            aux_data={},
        )
        rewound = JobData(
            start_time=Timestamp.from_ns(300),
            end_time=Timestamp.from_ns(400),
            primary_data={"test_source": sc.scalar(20.0)},
            aux_data={},
        )

        sample_job.add(first)
        sample_job.add(rewound)
        assert sample_job.start_time == Timestamp.from_ns(100)
        assert sample_job.end_time == Timestamp.from_ns(400)

    def test_add_data_processes_all_provided_data(self, sample_job, fake_processor):
        """Test that add() processes all provided data."""
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={"aux_source": sc.scalar(10.0)},
        )

        status = sample_job.add(data)
        assert not status.has_error

        # Check that processor received all data
        assert len(fake_processor.accumulate_calls) == 1
        accumulated = fake_processor.accumulate_calls[0]
        assert "test_source" in accumulated
        assert "aux_source" in accumulated
        assert accumulated["test_source"] == sc.scalar(42.0)
        assert accumulated["aux_source"] == sc.scalar(10.0)
        assert len(accumulated) == 2

    def test_add_data_with_no_primary_data_does_not_set_times(self, sample_job):
        """Test that adding data with no primary data doesn't set start/end times."""
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={},
            aux_data={"aux_source": sc.scalar(10.0)},
        )

        status = sample_job.add(data)
        assert not status.has_error
        # Times should remain None since no primary data was provided
        assert sample_job.start_time is None
        assert sample_job.end_time is None

    def test_add_data_error_handling(self, fake_processor, sample_workflow_id):
        """Test error handling during data processing."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Make processor fail
        fake_processor.should_fail_accumulate = True

        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )

        status = job.add(data)
        assert status.has_error
        assert status.job_id == job_id
        assert "Job failed to process latest data" in status.error_message
        assert "Accumulate failure" in status.error_message

    def test_add_data_error_recovery(self, fake_processor, sample_workflow_id):
        """Test that job can recover after an error."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )

        # First, cause an error
        fake_processor.should_fail_accumulate = True
        status1 = job.add(data)
        assert status1.has_error

        # Then fix the processor and try again
        fake_processor.should_fail_accumulate = False
        status2 = job.add(data)
        assert not status2.has_error
        assert status2.error_message is None

        # Job should now return successful result
        result = job.get()
        assert result.error_message is None
        assert result.data is not None

    def test_get_returns_job_result(self, sample_job, sample_job_data):
        """Test that get() returns a proper JobResult."""
        sample_job.add(sample_job_data)
        result = sample_job.get()

        assert isinstance(result, JobResult)
        assert result.job_id.source_name == "test_source"
        assert result.job_id.job_number == 1
        assert result.workflow_id.name == "test_workflow"
        assert result.start_time == Timestamp.from_ns(100)
        assert result.end_time == Timestamp.from_ns(200)
        assert isinstance(result.data, sc.DataGroup)
        assert result.error_message is None

    def test_get_adds_time_coords_to_data_arrays(
        self, fake_processor, sample_workflow_id
    ):
        """Test that get() adds start_time and time coords to DataArrays."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Set up processor to return a DataArray
        fake_processor.data = {
            "output": sc.DataArray(data=sc.array(dims=["x"], values=[1, 2, 3]))
        }

        # Add data to set job times
        data = JobData(
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        result = job.get()
        output = result.data["output"]

        assert output.coords["start_time"].value == 1000
        assert output.coords["time"].value == 2000
        assert output.coords["start_time"].unit == "ns"
        assert output.coords["time"].unit == "ns"

    def test_get_preserves_existing_time_coords_on_data_arrays(
        self, fake_processor, sample_workflow_id
    ):
        """Test that get() skips DataArrays that already have time coords.

        This allows workflows to set their own time coords for outputs that
        represent different time ranges (e.g., delta outputs that only cover
        the period since the last finalize, not the entire job duration).
        """
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Set up processor to return DataArrays: one with existing time coords,
        # one without
        workflow_start = sc.scalar(500, unit='ns')
        workflow_end = sc.scalar(1500, unit='ns')
        fake_processor.data = {
            "delta_output": sc.DataArray(
                data=sc.scalar(1.0),
                coords={'start_time': workflow_start, 'time': workflow_end},
            ),
            "cumulative_output": sc.DataArray(data=sc.scalar(2.0)),
        }

        # Add data to set job times (different from workflow times)
        data = JobData(
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        result = job.get()

        # Delta output should preserve workflow-set times
        delta = result.data["delta_output"]
        assert delta.coords["start_time"].value == 500
        assert delta.coords["time"].value == 1500

        # Cumulative output should get job-level times
        cumulative = result.data["cumulative_output"]
        assert cumulative.coords["start_time"].value == 1000
        assert cumulative.coords["time"].value == 2000

    def test_get_does_not_add_time_coords_to_data_with_time_coordinate(
        self, fake_processor, sample_workflow_id
    ):
        """A series output's 'time' is per-sample data, not a bound to overwrite.

        Stamping the job's own scalars would also cause structural issues in
        TemporalBuffer (scalar coord vs multi-element time dim).
        """
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Timeseries-like output: data indexed by wall-clock timestamps
        fake_processor.data = {
            "delta": sc.DataArray(
                data=sc.array(dims=["time"], values=[1.0, 2.0, 3.0]),
                coords={
                    "time": sc.array(dims=["time"], values=[100, 200, 300], unit="ns")
                },
            ),
        }

        data = JobData(
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        result = job.get()
        output = result.data["delta"]

        assert "start_time" not in output.coords
        assert sc.identical(
            output.coords["time"],
            sc.array(dims=["time"], values=[100, 200, 300], unit="ns"),
        )

    def test_get_does_not_add_time_coords_to_data_with_scalar_time_coordinate(
        self, fake_processor, sample_workflow_id
    ):
        """A workflow that stamped its own 'time' keeps it, bounds and all."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        fake_processor.data = {
            "delta": sc.DataArray(
                data=sc.scalar(1.0),
                coords={"time": sc.scalar(100, unit="ns")},
            ),
        }

        data = JobData(
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        result = job.get()
        output = result.data["delta"]

        assert "start_time" not in output.coords
        assert output.coords["time"].value == 100

    def test_get_without_accumulated_data_reports_the_missing_bounds(
        self, fake_processor, sample_workflow_id
    ):
        """Finalizing before any primary data arrived is a fault, not an empty result.

        The JobManager only finalizes jobs that accumulated primary data, so
        this is unreachable in production. Emitting untimestamped outputs
        instead would push the failure to the dashboard, where TemporalBuffer
        rejects them far from the cause.
        """
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )
        fake_processor.data = {
            "output": sc.DataArray(data=sc.array(dims=["x"], values=[1, 2, 3]))
        }

        result = job.get()

        assert result.data is None
        assert "no time bounds" in result.error_message

    def test_get_calls_processor_finalize(self, sample_job, fake_processor):
        """Test that get() calls processor.finalize()."""
        sample_job.get()
        assert fake_processor.finalize_calls == 1

    def test_get_with_finalize_error(self, fake_processor, sample_workflow_id):
        """Test get() handles finalize errors."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Add some data successfully
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        # Make finalize fail
        fake_processor.should_fail_finalize = True

        result = job.get()
        assert result.error_message is not None
        assert "Job failed to compute result" in result.error_message
        assert "Finalize failure" in result.error_message
        assert result.data is None

    def test_get_with_none_value_in_result_reports_warning(
        self, fake_processor, sample_workflow_id
    ):
        """Test that a None value in workflow result is reported as a warning.

        Workflows should not return None values, but if they do, the job should
        filter them out, return the valid outputs, and report a warning rather
        than crashing the backend when serializing.
        """
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )

        # Add some data successfully
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        # Make processor return a dict with None value
        fake_processor.data = {
            "valid_output": sc.DataArray(sc.scalar(1.0)),
            "invalid_output": None,  # This should cause a warning
        }

        result = job.get()
        # Should not be an error
        assert result.error_message is None
        # Should have a warning
        assert result.warning_message is not None
        assert "invalid_output" in result.warning_message
        # Valid data should be returned
        assert result.data is not None
        assert "valid_output" in result.data
        assert "invalid_output" not in result.data

    def test_reset_clears_processor_and_times(
        self, sample_job, sample_job_data, fake_processor
    ):
        """Test that reset() clears processor and resets times."""
        sample_job.add(sample_job_data)
        assert sample_job.start_time == Timestamp.from_ns(100)
        assert sample_job.end_time == Timestamp.from_ns(200)

        sample_job.reset()

        assert fake_processor.clear_calls == 1
        assert sample_job.start_time is None
        assert sample_job.end_time is None

    @staticmethod
    def _event_batch(source_pulses: SourcePulsePattern, start_ns: int) -> JobData:
        """A batch of event data rebinned to ``source_pulses`` by the service."""
        table = sc.DataArray(sc.ones(dims=['event'], shape=[2], unit='counts'))
        begin = sc.array(dims=['detector_number'], values=[0], unit=None)
        events = sc.DataArray(
            sc.bins(begin=begin, dim='event', data=table),
            coords=source_pulse_coords(source_pulses),
        )
        return JobData(
            start_time=Timestamp.from_ns(start_ns),
            end_time=Timestamp.from_ns(start_ns + 100),
            primary_data={"test_source": events},
            aux_data={},
        )

    def test_change_of_source_pulse_pattern_resets_before_accumulating(
        self, sample_job, fake_processor
    ):
        """Data rebinned to another pattern start the job over, times included."""
        one_hz = SourcePulsePattern(
            rate=sc.scalar(1.0, unit='Hz'),
            reference=sc.datetime('2026-01-01T00:00:00', unit='ns'),
        )
        sample_job.add(self._event_batch(SourcePulsePattern(), start_ns=100))
        sample_job.add(self._event_batch(SourcePulsePattern(), start_ns=200))
        assert fake_processor.clear_calls == 0

        sample_job.add(self._event_batch(one_hz, start_ns=300))

        assert fake_processor.clear_calls == 1
        # The fake drops its accumulated batches on clear: only the new one is left.
        assert len(fake_processor.accumulate_calls) == 1
        assert sample_job.start_time == Timestamp.from_ns(300)

    def test_batch_without_event_data_keeps_the_source_pulse_pattern(
        self, sample_job, sample_job_data, fake_processor
    ):
        """Log-only batches carry no pattern and must not look like a change."""
        sample_job.add(self._event_batch(SourcePulsePattern(), start_ns=100))
        sample_job.add(sample_job_data)
        sample_job.add(self._event_batch(SourcePulsePattern(), start_ns=300))

        assert fake_processor.clear_calls == 0

    def test_can_get_after_error_in_add(self, fake_processor, sample_workflow_id):
        """Adding bad data should not directly affect get()."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["test_source"],
            input_streams=set(),
            gating_streams=set(),
        )
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"test_source": sc.scalar(42.0)},
            aux_data={},
        )
        job.add(data)

        # Cause an error on a later batch: the job still holds the earlier data.
        fake_processor.should_fail_accumulate = True
        job.add(data)

        result = job.get()
        # No error, provided that the processor does not fail finalize
        assert result.error_message is None


class TestJobAuxSourceMapping:
    """Tests for auxiliary source routing into the workflow."""

    def test_aux_data_passes_through_by_stream_name(
        self, fake_processor: FakeProcessor, sample_workflow_id: WorkflowId
    ):
        """aux_data reaches the workflow keyed by on-disk stream name.

        Aux roles are resolved to stream names at workflow construction, so the
        Job performs no remapping: incoming stream-named data is forwarded as-is,
        and the role names never reappear.
        """
        job_id = JobId(source_name="detector1", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
            gating_streams=set(),
        )

        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"detector1": sc.scalar(100.0)},
            aux_data={
                "monitor1": sc.scalar(10.0),
                "monitor2": sc.scalar(20.0),
            },
        )
        job.add(data)

        assert len(fake_processor.accumulate_calls) == 1
        accumulated = fake_processor.accumulate_calls[0]
        assert accumulated["detector1"] == sc.scalar(100.0)
        assert accumulated["monitor1"] == sc.scalar(10.0)
        assert accumulated["monitor2"] == sc.scalar(20.0)
        # The Job does not remap to roles.
        assert "incident_monitor" not in accumulated
        assert "transmission_monitor" not in accumulated

    def test_input_stream_names_returns_stream_names(
        self, fake_processor: FakeProcessor, sample_workflow_id: WorkflowId
    ):
        """Test that input_stream_names returns stream names for routing."""
        job_id = JobId(source_name="detector1", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
            gating_streams=set(),
        )

        assert job.input_stream_names == {"monitor1", "monitor2"}

    def test_empty_input_streams(
        self, fake_processor: FakeProcessor, sample_workflow_id: WorkflowId
    ):
        """Test handling of empty input_streams."""
        job_id = JobId(source_name="detector1", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["detector1"],
            input_streams=set(),
            gating_streams=set(),
        )

        assert job.input_stream_names == set()

        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"detector1": sc.scalar(100.0)},
            aux_data={},
        )
        job.add(data)

        # Should work fine with no aux data
        assert len(fake_processor.accumulate_calls) == 1

    def test_partial_aux_data_passes_through(
        self, fake_processor: FakeProcessor, sample_workflow_id: WorkflowId
    ):
        """Only the aux streams present in a batch are forwarded."""
        job_id = JobId(source_name="detector1", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            workflow=fake_processor,
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
            gating_streams=set(),
        )

        # Send data with only one of the two aux streams.
        data = JobData(
            start_time=Timestamp.from_ns(100),
            end_time=Timestamp.from_ns(200),
            primary_data={"detector1": sc.scalar(100.0)},
            aux_data={"monitor1": sc.scalar(10.0)},
        )
        job.add(data)

        assert len(fake_processor.accumulate_calls) == 1
        accumulated = fake_processor.accumulate_calls[0]
        assert accumulated["monitor1"] == sc.scalar(10.0)
        assert "monitor2" not in accumulated
