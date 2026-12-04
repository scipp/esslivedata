# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import uuid
from copy import deepcopy
from typing import Any

import pytest
import scipp as sc

from ess.livedata.config.workflow_spec import JobSchedule, WorkflowId
from ess.livedata.core.job import Job, JobData, JobId, JobPart, JobResult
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


class NamedOutputProcessor(FakeProcessor):
    """Fake workflow publishing the sum of one input stream under a fixed name.

    Two of them with different output names stand in for the parts of a split
    workflow, whose outputs must not clash.
    """

    def __init__(self, *, source: str, output: str) -> None:
        super().__init__()
        self._source = source
        self._output = output

    def finalize(self) -> dict[str, Any]:
        data = super().finalize()
        return {self._output: data[self._source]} if self._source in data else {}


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
        primary=JobPart(workflow=fake_processor, gating_streams=set()),
        source_names=["test_source"],
        input_streams={"aux_source"},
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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

    def test_can_get_after_error_in_add(self, fake_processor, sample_workflow_id):
        """Adding bad data should not directly affect get()."""
        job_id = JobId(source_name="test_source", job_number=1)
        job = Job(
            job_id=job_id,
            workflow_id=sample_workflow_id,
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["test_source"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["detector1"],
            input_streams=set(),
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
            primary=JobPart(workflow=fake_processor, gating_streams=set()),
            source_names=["detector1"],
            input_streams={"monitor1", "monitor2"},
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


def _batch(start: int, value: float = 1.0) -> JobData:
    return JobData(
        start_time=Timestamp.from_ns(start),
        end_time=Timestamp.from_ns(start + 100),
        primary_data={"src": sc.DataArray(sc.scalar(value))},
        aux_data={},
    )


class TestJobWithDeferredPart:
    """A job's deferred part receives data only once its gate is open."""

    @pytest.fixture
    def primary(self) -> NamedOutputProcessor:
        return NamedOutputProcessor(source="src", output="toa")

    @pytest.fixture
    def deferred(self) -> NamedOutputProcessor:
        return NamedOutputProcessor(source="src", output="wavelength")

    @pytest.fixture
    def job(
        self,
        primary: NamedOutputProcessor,
        deferred: NamedOutputProcessor,
        sample_workflow_id: WorkflowId,
    ) -> Job:
        return Job(
            job_id=JobId(source_name="src", job_number=uuid.uuid4()),
            workflow_id=sample_workflow_id,
            primary=JobPart(workflow=primary, gating_streams=set()),
            deferred=JobPart(workflow=deferred, gating_streams={"lut"}),
            source_names=["src"],
            input_streams={"lut"},
        )

    def test_closed_deferred_part_receives_nothing_and_publishes_nothing(
        self, job: Job, deferred: NamedOutputProcessor
    ) -> None:
        reply, result = job.process(_batch(100))

        assert not reply.has_error
        assert set(result.data) == {"toa"}
        assert result.warning_message is None
        assert deferred.accumulate_calls == []
        assert job.deferred_gate_closed

    def test_open_deferred_part_outputs_start_when_it_opened(self, job: Job) -> None:
        job.process(_batch(100))
        job.open_deferred()

        _, result = job.process(_batch(200))

        assert set(result.data) == {"toa", "wavelength"}
        toa = result.data["toa"]
        wavelength = result.data["wavelength"]
        assert toa.coords["start_time"] == Timestamp.from_ns(100).to_scipp()
        assert wavelength.coords["start_time"] == Timestamp.from_ns(200).to_scipp()
        assert toa.coords["time"] == wavelength.coords["time"]
        assert result.start_time == Timestamp.from_ns(100)
        assert not job.deferred_gate_closed

    def test_deferred_part_without_data_since_opening_publishes_nothing(
        self, job: Job
    ) -> None:
        job.process(_batch(100))
        job.open_deferred()

        result = job.get()

        assert result.error_message is None
        assert set(result.data) == {"toa"}

    def test_deferred_accumulate_failure_is_a_warning(
        self, job: Job, deferred: NamedOutputProcessor
    ) -> None:
        job.open_deferred()
        deferred.should_fail_accumulate = True

        reply, result = job.process(_batch(100))

        assert not reply.has_error
        assert "Deferred part failed to process" in reply.warning_message
        assert set(result.data) == {"toa"}

    def test_deferred_finalize_failure_is_a_warning(
        self, job: Job, deferred: NamedOutputProcessor
    ) -> None:
        job.open_deferred()
        deferred.should_fail_finalize = True

        _, result = job.process(_batch(100))

        assert result.error_message is None
        assert set(result.data) == {"toa"}
        assert "Deferred part failed to compute result" in result.warning_message

    def test_primary_accumulate_failure_skips_the_deferred_part(
        self, job: Job, primary: NamedOutputProcessor, deferred: NamedOutputProcessor
    ) -> None:
        job.open_deferred()
        primary.should_fail_accumulate = True

        reply, result = job.process(_batch(100))

        assert reply.has_error
        assert result is None
        assert deferred.accumulate_calls == []

    def test_shared_output_name_fails_the_result(
        self, primary: NamedOutputProcessor, sample_workflow_id: WorkflowId
    ) -> None:
        clashing = NamedOutputProcessor(source="src", output="toa")
        job = Job(
            job_id=JobId(source_name="src", job_number=uuid.uuid4()),
            workflow_id=sample_workflow_id,
            primary=JobPart(workflow=primary, gating_streams=set()),
            deferred=JobPart(workflow=clashing, gating_streams=set()),
            source_names=["src"],
            input_streams=set(),
        )
        job.open_deferred()

        _, result = job.process(_batch(100))

        assert result.data is None
        assert "both produce output(s): toa" in result.error_message

    def test_reset_clears_both_parts_and_keeps_the_gate_open(
        self, job: Job, primary: NamedOutputProcessor, deferred: NamedOutputProcessor
    ) -> None:
        job.open_deferred()
        job.process(_batch(100, value=5.0))

        job.reset()
        _, result = job.process(_batch(300, value=1.0))

        assert (primary.clear_calls, deferred.clear_calls) == (1, 1)
        assert not job.deferred_gate_closed
        for name in ("toa", "wavelength"):
            assert sc.identical(result.data[name].data, sc.scalar(1.0))
            assert (
                result.data[name].coords["start_time"]
                == Timestamp.from_ns(300).to_scipp()
            )

    def test_open_deferred_without_deferred_part_raises(self, sample_job: Job) -> None:
        assert not sample_job.deferred_gate_closed
        with pytest.raises(ValueError, match="no deferred part"):
            sample_job.open_deferred()
