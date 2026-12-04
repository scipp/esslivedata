# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

import bisect
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal

import pydantic
import scipp as sc
import structlog

from ess.livedata.config.instrument import Instrument
from ess.livedata.config.workflow_spec import (
    JobId,
    JobSchedule,
    WorkflowConfig,
    WorkflowId,
    WorkflowSpec,
)
from ess.livedata.workflows.workflow_factory import (
    SplitWorkflow,
    SupportsContext,
    Workflow,
)

from .job import Job, JobData, JobPart, JobReply, JobResult, JobState, JobStatus
from .log_throttle import LogThrottle
from .message import RunStart, RunStop, StreamId, StreamKind
from .timestamp import Timestamp

logger = structlog.get_logger(__name__)


@dataclass(slots=True, kw_only=True)
class WorkflowData:
    """
    Data to be processed by a workflow.

    All timestamps are in nanoseconds since the epoch (UTC) and reference the timestamps
    of the raw data being processed (as opposed to when it was processed).
    """

    start_time: Timestamp
    end_time: Timestamp
    data: dict[StreamId, Any]


class DifferentInstrument(Exception):
    """
    Raised when a workflow id does not match the instrument of this worker.

    This is not considered an error, but rather a signal that the workflow should be
    handled by a different worker.
    """


class WorkflowNotFoundError(Exception):
    """Raised when a workflow specification is not found in this worker."""


class JobAction(StrEnum):
    pause = "pause"
    resume = "resume"
    reset = "reset"
    stop = "stop"


class JobCommand(pydantic.BaseModel):
    kind: Literal['job_command'] = 'job_command'
    message_id: str = pydantic.Field(
        default_factory=lambda: str(uuid.uuid4()),
        description=(
            "Unique identifier for command correlation. An initiator that tracks the "
            "reply sets this; one that does not may omit it, in which case an id is "
            "generated for the ack it ignores. The owning backend echoes it in the "
            "CommandAcknowledgement."
        ),
    )
    job_id: JobId | None = pydantic.Field(
        default=None, description="ID of the job to control."
    )
    workflow_id: WorkflowId | None = pydantic.Field(
        default=None, description="Workflow ID to cancel jobs for."
    )
    action: JobAction = pydantic.Field(description="Action to perform on the job.")


Command = Annotated[WorkflowConfig | JobCommand, pydantic.Field(discriminator='kind')]
"""
Wire type for the ``livedata_commands`` topic.

Discriminated union of all command payloads sent from the dashboard to backend
services. The ``kind`` literal field selects the variant. Use
:class:`pydantic.TypeAdapter(Command)` for JSON validation/serialization.
"""


class JobFactory:
    def __init__(self, instrument: Instrument, *, service_name: str) -> None:
        self._instrument = instrument
        self._service_name = service_name

    def get_workflow_spec(self, workflow_id: WorkflowId) -> WorkflowSpec | None:
        """Get the workflow specification for a given workflow ID."""
        return self._instrument.workflow_factory.get(workflow_id)

    def enrich_result(self, result: JobResult) -> JobResult:
        """
        Enrich a job result by setting human-readable names on output DataArrays.

        This method looks up the workflow specification and uses the output metadata
        to set the `.name` attribute on DataArrays based on their title field.

        Parameters
        ----------
        result:
            The job result to enrich with human-readable names.

        Returns
        -------
        :
            The enriched job result (modified in-place, but also returned).
        """
        # Skip enrichment if result has an error or no data
        if result.error_message is not None or result.data is None:
            return result

        # Get workflow spec to access output metadata
        workflow_spec = self.get_workflow_spec(result.workflow_id)
        if workflow_spec is None:
            return result

        for output_name, value in result.data.items():
            if isinstance(value, sc.DataArray):
                field_info = workflow_spec.outputs.model_fields.get(output_name)
                if field_info is not None and field_info.title is not None:
                    value.name = field_info.title

        return result

    def create(self, *, job_id: JobId, config: WorkflowConfig) -> Job:
        """Build a Job from its workflow config.

        Validates the config's params, then collects the job's context streams
        from both sides: the spec-scope ``ContextBinding`` declarations matching
        this ``(spec, source)``, and the offered context and motor streams the
        built workflow turns out to request (ADRs 0003, 0010). Together
        they populate the job's ``context_keys`` (wired into ``set_context``)
        and ``gating_streams`` (the JobManager gates the job until each is
        available; see ADR 0002).

        A factory returning a :class:`SplitWorkflow` yields a job with a
        deferred part. Each part gates on the bound streams plus the streams
        its own graph requests.
        """
        workflow_id = config.identifier
        if workflow_id is None:
            raise ValueError("WorkflowConfig must have an identifier to create a Job")
        factory = self._instrument.workflow_factory
        if (workflow_id.instrument != self._instrument.name) or (
            factory.get_service(workflow_id) != self._service_name
        ):
            raise DifferentInstrument()

        registration = factory.registration(workflow_id)
        if registration is None:
            raise WorkflowNotFoundError(f"WorkflowSpec with Id {workflow_id} not found")
        workflow_spec = registration.spec

        if workflow_spec.aux_sources is not None:
            rendered_aux_names = workflow_spec.aux_sources.render(
                selections=config.aux_source_names if config.aux_source_names else None
            )
        else:
            rendered_aux_names = dict(config.aux_source_names or {})

        params = factory.validate_params(config)
        context_keys = self._instrument.bound_context_keys(
            workflow_id, job_id.source_name
        )
        # Context wire names equal their stream names — no per-job suffixing.
        aux_streams = {**rendered_aux_names, **{name: name for name in context_keys}}

        # Note that this initializes the job immediately, i.e., we pay startup cost now.
        created = factory.create(
            source_name=job_id.source_name,
            config=config,
            params=params,
            aux_source_names=aux_streams,
            context_keys=context_keys,
            transform_streams=self._instrument.transform_streams,
            offered_context_streams=self._instrument.offered_context_streams,
        )
        bound_gate = self._instrument.bound_gating_streams(
            workflow_id, job_id.source_name
        )
        if isinstance(created, SplitWorkflow):
            primary = _gated_part(created.primary, bound_gate)
            deferred = _gated_part(created.deferred, bound_gate)
            gating_streams = primary.gating_streams | deferred.gating_streams
        else:
            primary = _gated_part(created, bound_gate)
            deferred = None
            gating_streams = primary.gating_streams
        return Job(
            job_id=job_id,
            workflow_id=workflow_id,
            primary=primary,
            source_names=[job_id.source_name],
            input_streams=set(aux_streams.values()) | gating_streams,
            deferred=deferred,
            context_defaults=self._instrument.bound_context_defaults(
                workflow_id, job_id.source_name
            ),
            reset_on_run_transition=workflow_spec.reset_on_run_transition,
            supports_reset=workflow_spec.supports_reset,
        )


def _gated_part(workflow: Workflow, bound_gate: set[str]) -> JobPart:
    """Pair a built workflow with its gate: the bound streams plus those it requests.

    Offered context streams reach every job; only the built graph knows which
    of them it asks for, so that half of the gate is read back off the workflow
    rather than predicted (ADR 0010). Each part of a split workflow thereby
    gates on exactly the context its own graph consumes.
    """
    requested = (
        workflow.requested_context_streams
        if isinstance(workflow, SupportsContext)
        else frozenset()
    )
    return JobPart(workflow=workflow, gating_streams=bound_gate | requested)


class JobPhase(StrEnum):
    """Lifecycle position of a job within the :class:`JobManager`.

    Orthogonal to processing health (carried by the error/warning messages of
    :class:`_JobRecord`) and to the transient ``finishing`` flag. The phase
    advances one way: ``scheduled`` -> ``pending_context`` -> ``active``
    (the context step is skipped for ungated jobs).

    A ``pending_context`` job has reached its start time but is gated on context
    streams with no value yet (ADR 0002). It is never processed while pending and
    graduates to ``active`` via :meth:`JobManager._open_context_gates` once every
    gating stream has been seen.

    See :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
    """

    scheduled = "scheduled"
    pending_context = "pending_context"
    active = "active"


@dataclass(slots=True)
class _JobRecord:
    """All per-job state, so the manager keeps a single ``dict[JobId, _JobRecord]``.

    The wire-facing :class:`JobState` is *derived* from these fields (see
    :attr:`state`) rather than stored separately, so phase, health, and reported
    status cannot drift apart.
    """

    job: Job
    schedule: JobSchedule
    phase: JobPhase
    # Marked when the job reaches its end time; it gets one final compute (if
    # active) and is then removed. An overlay rather than a phase: a finishing
    # job retains its active/pending_context phase, which determines whether it
    # is still processed before removal.
    finishing: bool = False
    error_message: str | None = None
    warning_message: str | None = None
    # Missing context of a deferred part whose gate is closed. Kept apart from
    # warning_message, which every push result sets or clears.
    deferred_wait_message: str | None = None
    # Received primary data since the last successful compute_results.
    has_primary_data: bool = False
    # The last finalize failed and the job has accepted no data since. Finalize
    # is deterministic in the accumulated state, so retrying before new data
    # arrives would fail identically.
    finalize_failed: bool = False
    # A failing push or finalize recurs on every batch carrying data for the
    # job. Time-based rather than reset on success, so a job failing on every
    # other batch is limited too.
    push_log_throttle: LogThrottle = field(default_factory=LogThrottle)
    finalize_log_throttle: LogThrottle = field(default_factory=LogThrottle)

    @property
    def finalize_due(self) -> bool:
        """Accumulated primary data awaits a finalize that could succeed."""
        return self.has_primary_data and not self.finalize_failed

    @property
    def state(self) -> JobState:
        """Wire-facing state derived from phase, health, and the finishing flag."""
        if self.finishing:
            return JobState.finishing
        if self.phase is JobPhase.scheduled:
            return JobState.scheduled
        if self.phase is JobPhase.pending_context:
            return JobState.pending_context
        if self.error_message is not None:
            return JobState.error
        if self.reported_warning is not None:
            return JobState.warning
        return JobState.active

    @property
    def reported_warning(self) -> str | None:
        """The processing warning and the deferred-part wait, as one message."""
        messages = [m for m in (self.warning_message, self.deferred_wait_message) if m]
        return '\n\n'.join(messages) or None

    def to_status(self) -> JobStatus:
        """Render the wire-facing status for this job."""
        return JobStatus(
            job_id=self.job.job_id,
            workflow_id=self.job.workflow_id,
            state=self.state,
            error_message=self.error_message,
            warning_message=self.reported_warning,
            start_time=self.job.start_time,
            end_time=self.job.end_time,
        )


class JobManager:
    def __init__(
        self,
        job_factory: JobFactory,
        *,
        context_reader: Callable[[set[str]], dict[StreamId, Any]],
        job_threads: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """
        Parameters
        ----------
        job_factory:
            Factory used to build jobs from workflow configs.
        context_reader:
            Reads current values from the preprocessor's context cache for the
            given stream names; streams without a value yet are absent from the
            result. The context gate (ADR 0002) treats this cache as the single
            source of truth for which gating streams are available: a gate opens
            when the cache, the batch or a binding default supplies each of its
            streams, and the cached values are delivered into the batch on that
            tick, so a gate cannot open without its values being deliverable.
        job_threads:
            Number of worker threads for job processing (1 = sequential).
        clock:
            Monotonic seconds, for rate limiting job failure logs.
        """
        self._last_update: int = 0
        self._job_factory = job_factory
        self._context_reader = context_reader
        self._clock = clock
        # Single source of truth for every job and all its per-job state.
        self._jobs: dict[JobId, _JobRecord] = {}
        # Pending reset times, kept sorted via bisect.insort
        self._pending_reset_times: list[Timestamp] = []
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=job_threads) if job_threads > 1 else None
        )

    @property
    def all_jobs(self) -> list[Job]:
        """Get a list of all jobs, regardless of phase."""
        return [record.job for record in self._jobs.values()]

    @property
    def active_jobs(self) -> list[Job]:
        """Get the list of active jobs.

        Includes jobs marked ``finishing`` while still in the active phase: they
        receive one final batch and compute before removal.
        """
        return [
            record.job
            for record in self._jobs.values()
            if record.phase is JobPhase.active
        ]

    def _start_job(self, job_id: JobId) -> None:
        """Move a scheduled job to active, or to pending-context if it is gated.

        A job whose ``gating_streams`` are not all available yet enters the
        ``pending_context`` phase and graduates to active via
        :meth:`_open_context_gates` once they are (ADR 0002).
        """
        record = self._jobs[job_id]
        job = record.job
        if job.gating_streams:
            record.phase = JobPhase.pending_context
            record.warning_message = pending_context_warning(job.gating_streams)
            logger.info(
                "job_pending_context",
                job_id=str(job_id),
                workflow_id=str(job.workflow_id),
            )
        else:
            record.phase = JobPhase.active
            logger.info(
                "job_activated", job_id=str(job_id), workflow_id=str(job.workflow_id)
            )

    def _activate_pending_job(self, job_id: JobId) -> None:
        """Graduate a pending-context job to active once its context is complete."""
        record = self._jobs[job_id]
        record.phase = JobPhase.active
        record.warning_message = None
        logger.info(
            "job_activated", job_id=str(job_id), workflow_id=str(record.job.workflow_id)
        )

    def _open_deferred_part(self, record: _JobRecord) -> None:
        """Start feeding the deferred part of an active job, dropping its wait."""
        record.job.open_deferred()
        record.deferred_wait_message = None
        logger.info(
            "job_deferred_part_opened",
            job_id=str(record.job.job_id),
            workflow_id=str(record.job.workflow_id),
        )

    def _advance_to_time(self, start_time: Timestamp, end_time: Timestamp) -> None:
        """Fire pending resets, activate jobs, and mark jobs that should finish."""
        self._fire_pending_resets(end_time)
        to_activate = [
            job_id
            for job_id, record in self._jobs.items()
            if record.phase is JobPhase.scheduled
            and record.schedule.should_start(start_time)
        ]

        # Activate jobs first
        for job_id in to_activate:
            self._start_job(job_id)

        # Now mark jobs to finish (including newly activated ones). A job still
        # gated on context can also reach its end time and must finish.
        for record in self._jobs.values():
            if record.phase in (JobPhase.active, JobPhase.pending_context):
                end = record.schedule.end_time
                if end is not None and end <= end_time:
                    record.finishing = True

    def schedule_job(self, config: WorkflowConfig) -> JobId:
        """
        Schedule a new job based on the provided configuration.
        """
        job_id = config.job_id
        job = self._job_factory.create(job_id=job_id, config=config)
        self._jobs[job_id] = _JobRecord(
            job=job, schedule=config.schedule, phase=JobPhase.scheduled
        )
        logger.info(
            "job_scheduled",
            job_id=str(job_id),
            workflow_id=str(config.identifier),
            schedule=str(config.schedule),
        )
        return job_id

    def stop_job(self, job_id: JobId) -> None:
        """Stop a job and remove it from the system."""
        if self._jobs.pop(job_id, None) is None:
            raise KeyError(f"Job {job_id} not found.")
        logger.info("job_stopped", job_id=str(job_id))

    def job_command(self, command: JobCommand) -> int:
        """Apply a command and return the number of jobs it acted on.

        The count is zero when no job on this worker matches the command's
        selector. Backend services share the commands topic but each owns a
        disjoint set of workflows, so a worker that matches nothing must stay
        silent rather than acknowledge (see :class:`JobManagerAdapter`).
        """
        logger.info(
            "job_command_received",
            action=command.action.value,
            job_id=str(command.job_id) if command.job_id else None,
            workflow_id=str(command.workflow_id) if command.workflow_id else None,
        )
        if command.job_id is not None:
            self._perform_job_action(job_id=command.job_id, action=command.action)
            return 1
        elif command.workflow_id is not None:
            return self._perform_action(
                action=command.action,
                sel=lambda job: job.workflow_id == command.workflow_id,
            )
        else:
            return self._perform_action(action=command.action, sel=lambda job: True)

    def _perform_action(self, action: JobAction, sel: Callable[[Job], bool]) -> int:
        jobs_to_control = [job.job_id for job in self.all_jobs if sel(job)]
        for job_id in jobs_to_control:
            self._perform_job_action(job_id=job_id, action=action)
        return len(jobs_to_control)

    def _perform_job_action(self, job_id: JobId, action: JobAction) -> None:
        match action:
            case JobAction.reset:
                self.reset_job(job_id)
            case JobAction.stop:
                self.stop_job(job_id)
            case JobAction.pause:
                raise NotImplementedError("Pause action not implemented yet")
            case JobAction.resume:
                raise NotImplementedError("Resume action not implemented yet")
            case _:
                raise ValueError(f"Unknown job action: {action}")

    def reset_job(self, job_id: JobId) -> None:
        """
        Reset a job with the given ID.
        This will clear the processor and reset the start and end times.

        Raises for jobs whose spec declares ``supports_reset=False``: the
        dashboard does not offer reset for them, so any command reaching this
        point is a programming error (see the spec sites for why resetting
        such jobs would corrupt downstream data).
        """
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(f"Job {job_id} not found.")
        if not record.job.supports_reset:
            raise ValueError(f"Job {job_id} does not support reset.")
        record.job.reset()

        # Drop retry state: a finalize error keeps has_primary_data set so that
        # the next accepted data retries finalization. After a reset the
        # accumulator is cleared and _start_time is None, so a forced finalize
        # would emit a spurious zero-valued result. The cleared accumulator has
        # nothing to finalize until new primary data arrives.
        record.has_primary_data = False
        record.finalize_failed = False

        # Clear error/warning state when resetting. The phase is unchanged, so a
        # gated job stays gated: context is sticky and independent of run
        # boundaries, so its warning is re-armed from the streams still missing
        # in the context cache.
        record.error_message = None
        record.warning_message = None
        if record.phase is JobPhase.pending_context:
            gate = record.job.gating_streams
            cached = {s.name for s in self._context_reader(gate)}
            if missing := _missing_context(record.job, gate, cached):
                record.warning_message = pending_context_warning(missing)

    def on_run_start(self, info: RunStart) -> None:
        """Handle a run-start event by scheduling deferred resets."""
        logger.info("run_start", run_name=info.run_name, start_time=info.start_time)
        self._schedule_reset(info.start_time)
        if info.stop_time is not None:
            self._schedule_reset(info.stop_time)

    def on_run_stop(self, info: RunStop) -> None:
        """Handle a run-stop event by scheduling a deferred reset."""
        logger.info("run_stop", run_name=info.run_name, stop_time=info.stop_time)
        self._schedule_reset(info.stop_time)

    def _schedule_reset(self, time_ns: Timestamp) -> None:
        bisect.insort(self._pending_reset_times, time_ns)

    def _fire_pending_resets(self, end_time: Timestamp) -> None:
        """Fire pending resets whose scheduled time has been reached by data."""
        if not self._pending_reset_times:
            return
        triggered = bisect.bisect_right(self._pending_reset_times, end_time)
        if triggered:
            self._pending_reset_times = self._pending_reset_times[triggered:]
            self._reset_eligible_jobs()

    def _reset_eligible_jobs(self) -> None:
        for job in list(self.active_jobs):
            if job.reset_on_run_transition:
                self.reset_job(job.job_id)

    def peek_pending_streams(self, start_time: int) -> set[str]:
        """Return all stream names needed by jobs that would activate at start_time.

        Includes both primary and auxiliary stream names. This is a read-only
        query with no side effects. It does not activate jobs or mutate any state.

        Active jobs are not included — refilling their cached context into
        ``WorkflowData.data`` every tick would cause ``set_context`` to fire
        unnecessarily and trigger eager downstream recompute on unchanged
        values. Pending-context jobs are not included either: the context gate
        refills their gating streams itself (:meth:`_open_context_gates`).
        """
        names: set[str] = set()
        for record in self._jobs.values():
            if record.phase is JobPhase.scheduled and record.schedule.should_start(
                start_time
            ):
                names.update(record.job.source_names)
                names.update(record.job.input_stream_names)
        return names

    def push_data(self, data: WorkflowData) -> list[JobReply]:
        """Push data into the active jobs and return status for each job.

        Unlike ``process_jobs`` called via ``OrchestratingProcessor.process``,
        this method does not seed context data for newly activated jobs.
        Callers are responsible for providing complete ``WorkflowData`` —
        except for the gating streams of context-gated jobs, which
        :meth:`_open_context_gates` refills into ``data`` from the context
        cache.
        """
        self._advance_to_time(data.start_time, data.end_time)
        self._open_context_gates(data)
        replies = []
        for job in self.active_jobs:
            job_data = _filter_data_for_job(job, data)
            if not job_data.is_empty():
                reply = job.add(job_data)
                self._record_push_result(job, job_data, reply)
                replies.append(reply)
        return replies

    def compute_results(self) -> list[JobResult]:
        """Compute results from jobs holding primary data not yet finalized.

        A job whose last finalize failed is skipped until it accepts new data.
        """
        results = []
        for record in self._jobs.values():
            if record.phase is not JobPhase.active or not record.finalize_due:
                continue
            result = record.job.get()
            result = self._job_factory.enrich_result(result)
            results.append(result)
            self._record_compute_result(record.job, result)
        self._finish_jobs()
        return results

    def process_jobs(
        self, data: WorkflowData
    ) -> tuple[list[JobReply], list[JobResult]]:
        """Push data and compute results in a single pass over active jobs.

        When a thread pool is configured, each job's accumulation and
        finalization run as a single task, avoiding two fan-out/fan-in cycles.
        """
        self._advance_to_time(data.start_time, data.end_time)
        self._open_context_gates(data)

        # Build work items (cheap, sequential)
        work_items: list[tuple[Job, JobData, bool]] = []
        for job in self.active_jobs:
            job_data = _filter_data_for_job(job, data)
            record = self._jobs[job.job_id]
            if not job_data.is_empty() or record.finalize_due:
                # Finalizing on has_primary_data rather than finalize_due lets
                # data accepted in this push retry a failed finalize.
                work_items.append((job, job_data, record.has_primary_data))

        # Run push+finalize per job — parallelized when executor is available
        outcomes = self._map(_process_job, work_items)

        # Bookkeeping (cheap, sequential)
        all_replies: list[JobReply] = []
        all_results: list[JobResult] = []
        for (job, job_data, _), (reply, result) in zip(
            work_items, outcomes, strict=True
        ):
            self._record_push_result(job, job_data, reply)
            all_replies.append(reply)
            if result is not None:
                result = self._job_factory.enrich_result(result)
                all_results.append(result)
                self._record_compute_result(job, result)

        self._finish_jobs()
        return all_replies, all_results

    def _open_context_gates(self, data: WorkflowData) -> None:
        """Open the context gates whose streams all have a value.

        Covers the gate of every pending-context job and the gate of every
        deferred part still closed in an active job, including a job activated
        on this tick. The preprocessor's context cache (``context_reader``)
        says which context streams have a value, and :attr:`Job.context_defaults`
        stands in for what the cache cannot supply. A gate opens exactly when
        all its streams are then available, and its values are delivered into
        ``data`` on that tick (:func:`_fill_gate`). Because gate opening and
        value delivery read the same values, the gate-opening batch
        structurally carries every context value the part needs — a gate
        cannot open without its values being deliverable to ``set_context``.
        A gate still closed gets an up-to-date warning: the pending-context
        warning for the job, the deferred-wait message for a deferred part.

        The cache holds every context value ever received, so availability is
        sticky across ticks (a motor position published once stays available)
        and opening is one-way: an open gate is never re-checked here. Only
        opening delivers cached values. Re-presenting cached context every
        tick would re-fire ``set_context`` and force eager downstream recompute
        on unchanged values. This keeps the scan cheap once every gate is open.

        See :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
        """
        gated = [
            record
            for record in self._jobs.values()
            if record.phase is JobPhase.pending_context
            or (record.phase is JobPhase.active and record.job.deferred_gate_closed)
        ]
        if not gated:
            return
        present = {s.name for s in data.data}
        needed: set[str] = set()
        for record in gated:
            needed |= record.job.gating_streams | record.job.deferred_gating_streams
        cached = {
            stream.name: (stream, value)
            for stream, value in self._context_reader(needed - present).items()
        }
        for record in gated:
            job = record.job
            if record.phase is JobPhase.pending_context:
                gate = job.gating_streams
                if missing := _fill_gate(data, present, cached, job, gate):
                    record.warning_message = pending_context_warning(missing)
                    continue
                self._activate_pending_job(job.job_id)
            if job.deferred_gate_closed:
                # Context shared by both parts is delivered again when the
                # deferred gate opens after the primary one, so the primary
                # part (and any other job consuming it) sees it once more.
                gate = job.deferred_gating_streams
                if missing := _fill_gate(data, present, cached, job, gate):
                    record.deferred_wait_message = deferred_context_warning(missing)
                else:
                    self._open_deferred_part(record)

    def _record_push_result(self, job: Job, job_data: JobData, reply: JobReply) -> None:
        record = self._jobs[job.job_id]
        # Track primary data updates only after successful add, so that a
        # failed push does not trigger a finalize attempt on empty accumulators.
        # Any accepted data, primary or aux, may fix a failed finalize.
        if not reply.has_error and not job_data.is_empty():
            record.finalize_failed = False
            if job_data.is_active():
                record.has_primary_data = True

        # Track warnings from job operations, or clear them on success
        message = reply.error_message or reply.warning_message
        if message is not None:
            # Pushing new data puts the job into "warning" state: Processing the latest
            # data failed, but the job may still be able to finalize previous data.
            # A failing deferred part does the same, while the primary part's
            # outputs still go out.
            record.warning_message = message
            suppressed = record.push_log_throttle.take(self._clock())
            if suppressed is not None:
                logger.warning(
                    "job_warning",
                    job_id=str(job.job_id),
                    workflow_id=str(job.workflow_id),
                    error_message=message,
                    suppressed_reports=suppressed,
                )
        else:
            # Clear warning state on successful data processing.
            record.warning_message = None

    def _record_compute_result(self, job: Job, result: JobResult) -> None:
        record = self._jobs[job.job_id]
        # Track errors from job finalization, or clear them on success
        if result.error_message is not None:
            # Finalizing failed, put job into error state, cannot compute results.
            # Keep has_primary_data set so that the next accepted data retries,
            # e.g. an aux stream delivering the value the workflow was missing.
            record.finalize_failed = True
            record.error_message = result.error_message
            suppressed = record.finalize_log_throttle.take(self._clock())
            if suppressed is not None:
                logger.error(
                    "job_error",
                    job_id=str(job.job_id),
                    workflow_id=str(job.workflow_id),
                    error_message=result.error_message,
                    suppressed_reports=suppressed,
                )
        else:
            # Clear error state on successful finalization.
            record.error_message = None
            # Track warnings from job finalization (e.g., None values in result);
            # otherwise preserve any existing warning from data processing.
            if result.warning_message is not None:
                record.warning_message = result.warning_message
            # Clear the primary-data flag only on a successful compute.
            record.has_primary_data = False
            record.finalize_failed = False

    def shutdown(self) -> None:
        """Shut down the thread pool executor, if one was created."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _map(self, fn: Callable, items: list) -> list:
        if self._executor is not None:
            return list(self._executor.map(fn, items))
        return [fn(item) for item in items]

    def _finish_jobs(self):
        finishing = [
            job_id for job_id, record in self._jobs.items() if record.finishing
        ]
        for job_id in finishing:
            del self._jobs[job_id]

    def get_job_status(self, job_id: JobId) -> JobStatus | None:
        """Get the status of a specific job by its ID."""
        record = self._jobs.get(job_id)
        return record.to_status() if record is not None else None

    def get_all_job_statuses(self) -> list[JobStatus]:
        """Get the status of all jobs in the manager."""
        return [record.to_status() for record in self._jobs.values()]

    def get_jobs_by_workflow(self, workflow_id: WorkflowId) -> list[JobStatus]:
        """Get all jobs for a specific workflow ID."""
        return [
            status
            for status in self.get_all_job_statuses()
            if status.workflow_id == workflow_id
        ]

    def get_jobs_by_state(self, state: JobState) -> list[JobStatus]:
        """Get all jobs in a specific state."""
        return [
            status for status in self.get_all_job_statuses() if status.state == state
        ]


def _filter_data_for_job(job: Job, data: WorkflowData) -> JobData:
    """Filter workflow data for a specific job."""
    job_data = JobData(
        start_time=data.start_time,
        end_time=data.end_time,
        primary_data={},
        aux_data={},
    )
    for stream, value in data.data.items():
        if stream.name in job.source_names:
            job_data.primary_data[stream.name] = value
        elif stream.name in job.input_stream_names:
            job_data.aux_data[stream.name] = value
    return job_data


def _process_job(
    item: tuple[Job, JobData, bool],
) -> tuple[JobReply, JobResult | None]:
    """Push data and optionally finalize a single job.

    Used as a map target for thread pool execution.
    """
    job, job_data, has_pending_primary = item
    return job.process(job_data, finalize=has_pending_primary)


def _fill_gate(
    data: WorkflowData,
    present: set[str],
    cached: dict[str, tuple[StreamId, Any]],
    job: Job,
    gate: set[str],
) -> set[str]:
    """Deliver the values of an open gate into ``data``, or name what it misses.

    Parameters
    ----------
    data:
        The batch, receiving the values of the gate's streams absent from it.
    present:
        Names of the streams in ``data``; updated with the delivered ones.
    cached:
        Context cache entries by stream name.
    job:
        The job owning the gate, for its context defaults.
    gate:
        The gating streams of one part of ``job``.

    Returns
    -------
    :
        The streams with no value, empty if the gate is open.
    """
    if missing := _missing_context(job, gate, present | cached.keys()):
        return missing
    absent = gate - present
    for name in absent:
        # A stream the cache cannot supply falls back to the binding's declared
        # default, which is what lets a job whose producer may never publish
        # start anyway. Injected into the batch rather than handed to the job
        # directly, so it travels the path a cached value takes and is seen
        # once, on opening. Only the name is read downstream
        # (_filter_data_for_job), so the synthetic StreamId needs no more.
        if name in cached:
            stream, value = cached[name]
        else:
            stream = StreamId(kind=StreamKind.LIVEDATA_CONTEXT, name=name)
            value = job.context_defaults[name]
        data.data[stream] = value
    present |= absent
    return set()


def _missing_context(job: Job, gate: set[str], available: set[str]) -> set[str]:
    """Streams of ``gate`` with neither a value in ``available`` nor a default.

    A gate opens exactly when this is empty. A missing stream is a parametric
    input with no value yet, so running the part would crash or produce data
    attributed to an uninitialised context. A binding default
    (:attr:`Job.context_defaults`) stands in for a value. See
    :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.

    Parameters
    ----------
    job:
        The job owning the gate, for its context defaults.
    gate:
        The gating streams of one part of ``job``.
    available:
        Names of the streams with a value, in the batch or the context cache.
    """
    return gate - available - job.context_defaults.keys()


def pending_context_warning(missing: set[str]) -> str:
    """Human-readable warning message for a job gated on missing context streams."""
    return f"Waiting for context streams: {', '.join(sorted(missing))}"


def deferred_context_warning(missing: set[str]) -> str:
    """Human-readable warning for a job whose deferred part waits for context."""
    return f"Some outputs are waiting for context streams: {', '.join(sorted(missing))}"
