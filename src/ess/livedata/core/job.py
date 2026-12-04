# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from enum import StrEnum, auto
from typing import Any, Protocol, runtime_checkable

import scipp as sc
import structlog

from ess.livedata.workflows.workflow_factory import Workflow

from ..config.workflow_spec import JobId, ResultKey, WorkflowId
from .timestamp import Timestamp

logger = structlog.get_logger(__name__)


@dataclass(slots=True, kw_only=True)
class JobData:
    start_time: Timestamp
    end_time: Timestamp
    primary_data: dict[str, Any]
    aux_data: dict[str, Any]

    def is_empty(self) -> bool:
        """Check if there is no data in both primary and auxiliary data."""
        return not (self.primary_data or self.aux_data)

    def is_active(self) -> bool:
        """Check if there is any primary data, meaning the job is truly "active"."""
        return bool(self.primary_data)


@dataclass(slots=True, kw_only=True)
class JobResult:
    job_id: JobId
    workflow_id: WorkflowId
    # Should this be included in the data instead?
    start_time: Timestamp | None
    end_time: Timestamp | None
    data: sc.DataGroup | None = None
    error_message: str | None = None
    warning_message: str | None = None

    @property
    def stream_name(self) -> str:
        """Get the stream name associated with this job result.

        The output_name in the ResultKey is a placeholder. UnrollingSinkAdapter
        unpacks the DataGroup and replaces it with the actual output names.
        """
        return ResultKey(
            workflow_id=self.workflow_id,
            job_id=self.job_id,
        ).model_dump_json()


@dataclass
class JobStatus:
    """Complete status information for a job."""

    job_id: JobId
    workflow_id: WorkflowId
    state: JobState
    error_message: str | None = None
    warning_message: str | None = None
    start_time: Timestamp | None = None
    end_time: Timestamp | None = None

    @property
    def has_error(self) -> bool:
        """Check if the job status indicates an error."""
        return self.state == JobState.error

    @property
    def has_warning(self) -> bool:
        """Check if the job status indicates a warning."""
        return self.state == JobState.warning or self.warning_message is not None


@dataclass
class JobReply:
    """Reply of a job to adding new data, in particular an error message."""

    job_id: JobId
    error_message: str | None = None
    # The data reached the primary part but the deferred part failed on it. Not
    # an error: the job still computes the outputs of its primary part.
    warning_message: str | None = None

    @property
    def has_error(self) -> bool:
        """Check if the job reply indicates an error."""
        return self.error_message is not None


class JobState(StrEnum):
    scheduled = "scheduled"
    active = "active"
    finishing = "finishing"
    error = "error"
    warning = "warning"
    pending_context = "pending_context"
    stopped = "stopped"


class ServiceState(StrEnum):
    """State of a backend service worker."""

    starting = auto()  # Service initializing
    running = auto()  # Normal operation
    stopped = auto()  # Service shut down
    error = auto()  # Service encountered fatal error


@dataclass(frozen=True, slots=True)
class StreamStat:
    """Message count for a single (topic, source_name) combination."""

    topic: str
    source_name: str
    stream: str | None  # Resolved stream name, or None if unmapped
    count: int


@dataclass(frozen=True, slots=True)
class StreamStats:
    """Per-stream message counts collected over a time window."""

    window_seconds: float
    streams: tuple[StreamStat, ...]


# Defaults chosen against realistic ESS conditions: inter-host NTP/chrony skew
# stays in the single-digit-millisecond range and Kafka CreateTime has only
# millisecond resolution, so 100 ms comfortably clears clock noise while a real
# "payload from the future" anomaly (seconds) trips the ERROR band. The WARNING
# band flags data already seconds stale at publish time.
LAG_WARN_THRESHOLD_S = 2.0
LAG_FUTURE_TOLERANCE_S = 0.1


@dataclass(frozen=True, slots=True)
class StreamLag:
    """Lag statistics for one (topic, source, schema) over a time window.

    Lag is ``kafka_create_time - payload_timestamp`` in seconds: how stale a
    payload already was when the broker recorded it, isolating upstream producer
    staleness from this service's own consumption delay.

    ``max_out_of_order_s`` is the largest distance by which a consumed payload
    time lay behind the newest payload time consumed before it for the same
    stream, and ``out_of_order_partition`` the Kafka partition of that message
    (None if every message was in order).  A narrow lag range together with a
    large out-of-order distance means the producer published in order and the
    reordering happened during consumption, e.g. across partitions.
    """

    topic: str
    source: str
    schema: str
    min_s: float
    max_s: float
    count: int
    max_out_of_order_s: float
    out_of_order_partition: int | None


@dataclass(frozen=True, slots=True)
class StreamLagReport:
    """Per-stream lag for one window, ordered stably by (topic, source, schema)."""

    streams: tuple[StreamLag, ...]
    warn_threshold_s: float
    future_tolerance_s: float

    def level(self, lag: StreamLag) -> int:
        """Python logging level reflecting a single stream's lag.

        ERROR if the payload is meaningfully in the future (clock/logic fault),
        WARNING if it is more than ``warn_threshold_s`` stale at publish time,
        otherwise INFO.
        """
        if lag.min_s < -self.future_tolerance_s:
            return logging.ERROR
        if lag.max_s > self.warn_threshold_s:
            return logging.WARNING
        return logging.INFO


@runtime_checkable
class StreamStatsProvider(Protocol):
    """Provides accumulated per-stream message counts and lag."""

    def drain(self, window_seconds: float) -> StreamStats:
        """Return accumulated counts and reset."""
        ...

    def drain_lag(self) -> StreamLagReport | None:
        """Return accumulated per-stream lag and reset, or None if empty."""
        ...


@dataclass
class ServiceStatus:
    """Complete status information for a backend service worker."""

    instrument: str
    service_name: str
    worker_id: str  # UUID as string
    state: ServiceState
    started_at: Timestamp
    active_job_count: int
    version: str = '0.0.0'
    error: str | None = None
    batch_interval_s: float = 1.0
    stream_stats: StreamStats | None = None


def _add_time_coords(
    data: dict[str, Any], start_time: Timestamp | None, end_time: Timestamp | None
) -> dict[str, Any]:
    """
    Add start_time and time as 0-D coordinates to all DataArrays in ``data``.

    ``time`` is the instant the value refers to — here, the latest observation
    of the :class:`JobPart` that computed it — and ``start_time`` says since
    when the value accumulated. The dashboard buffers and plots against ``time``
    and derives lag from it (lag = current_time - time).

    DataArrays already carrying ``start_time`` or ``time`` are skipped. One rule,
    two reasons:

    - A workflow may stamp its own bounds for an output covering a different
      interval than the job (a window output, whose ``time`` is when the
      interval closed rather than when the job last saw data). We have no idea
      what those bounds mean, so pairing one of ours with one of theirs would be
      inconsistent — hence skipping on ``start_time`` alone, too.
    - A series output's ``time`` is per-sample data, not a bound. Adding scalar
      coords there would also cause a dimension mismatch in TemporalBuffer,
      which accumulates data along the 'time' dimension.

    Raises
    ------
    ValueError
        If there are no time bounds. Every output must be stamped or the
        dashboard cannot buffer it, and a job finalizing before it accumulated
        any primary data is a scheduling fault rather than a state to paper over
        by emitting untimestamped data.
    """
    if start_time is None or end_time is None:
        raise ValueError(
            "Job has no time bounds to stamp on its outputs: finalized before "
            "accumulating any primary data."
        )
    start_coord = start_time.to_scipp()
    time_coord = end_time.to_scipp()

    def maybe_add_coords(val: sc.DataArray) -> sc.DataArray:
        if 'start_time' in val.coords or 'time' in val.coords:
            return val
        return val.assign_coords(start_time=start_coord, time=time_coord)

    return {
        key: (maybe_add_coords(val) if isinstance(val, sc.DataArray) else val)
        for key, val in data.items()
    }


@dataclass(slots=True)
class JobPart:
    """A workflow running inside a :class:`Job` behind its own context gate.

    A job has a *primary* part, and a *deferred* part if its factory returned a
    :class:`~ess.livedata.workflows.workflow_factory.SplitWorkflow`. The
    primary part gates the whole job (ADR 0002). The deferred part gates only
    itself: it receives no data until the :class:`JobManager` opens its gate.
    Each part tracks the time bounds of the primary data it accumulated and
    stamps its own outputs with them, so the outputs of a deferred part start
    when its gate opened.

    Parameters
    ----------
    workflow:
        The workflow the part runs.
    gating_streams:
        Context stream names whose value must be available before the part
        receives data.
    """

    workflow: Workflow
    gating_streams: set[str]
    start_time: Timestamp | None = field(default=None, init=False)
    end_time: Timestamp | None = field(default=None, init=False)

    def accumulate(self, data: JobData, *, job_id: JobId) -> None:
        """Accumulate ``data`` and extend the time bounds if it holds primary data."""
        # Primary and aux data are both keyed by canonical stream name, which
        # is exactly how the workflow's dynamic/context keys are keyed (aux
        # roles are resolved at workflow construction). No remapping needed.
        self.workflow.accumulate(
            {**data.primary_data, **data.aux_data},
            start_time=data.start_time,
            end_time=data.end_time,
        )
        if not data.is_active():
            return
        if self.start_time is None:
            self.start_time = data.start_time
        elif data.end_time < self.start_time:
            # A part cannot begin after its accumulation ends, so the latched
            # start is provably wrong: it came from a batch anchored on a
            # timestamp outside this stream's timeline (plausible_anchor has
            # nothing to weigh a lone message against). The start is sticky,
            # so without this it would pin that value -- and an inconsistent
            # time pair on every result -- for the job's lifetime.
            logger.warning(
                'job_start_time_relatched',
                job_id=str(job_id),
                previous_start_time=str(self.start_time),
                start_time=str(data.start_time),
                end_time=str(data.end_time),
            )
            self.start_time = data.start_time
        self.end_time = data.end_time

    def finalize(self) -> dict[str, Any]:
        """Finalize the workflow and stamp its outputs with this part's bounds."""
        outputs = {str(key): val for key, val in self.workflow.finalize().items()}
        return _add_time_coords(outputs, self.start_time, self.end_time)

    def clear(self) -> None:
        """Clear the accumulated state and the time bounds."""
        self.workflow.clear()
        self.start_time = None
        self.end_time = None


class Job:
    def __init__(
        self,
        *,
        job_id: JobId,
        workflow_id: WorkflowId,
        primary: JobPart,
        source_names: list[str],
        input_streams: set[str],
        deferred: JobPart | None = None,
        context_defaults: dict[str, Any] | None = None,
        reset_on_run_transition: bool = True,
        supports_reset: bool = True,
    ) -> None:
        """
        Initialize a Job with the given parameters.

        Parameters
        ----------
        job_id:
            The unique identifier for this job.
        workflow_id:
            The identifier of the workflow this job is running.
        primary:
            The primary part. Its gating streams gate the job (ADR 0002), and
            its time bounds are the job's.
        source_names:
            The names of the primary data sources for this job.
        input_streams:
            Canonical stream names of every non-primary input the job subscribes
            to (see :attr:`input_stream_names`) — user-selected ``AuxSources``
            and framework-routed ``ContextBinding`` wire streams alike, and the
            gating streams of both parts. Incoming data already arrives keyed by
            stream name — the same key the workflow expects, so :meth:`add`
            needs no remapping. The role→stream mapping is consumed at workflow
            construction; only the names matter here.
        deferred:
            The deferred part, if any. It receives data only after
            :meth:`open_deferred`. Its outputs must not share names with the
            primary part's.
        context_defaults:
            ``{stream name: value}`` for the gating streams whose absence is a
            representable state, from
            :attr:`~ess.livedata.config.stream.ContextBinding.default`. The
            :class:`JobManager` satisfies the gate with these when the context
            cache has nothing, so the job starts on the first tick instead of
            waiting for a producer that may never publish.
        reset_on_run_transition:
            Whether this job should be reset when a run transition occurs.
        supports_reset:
            Whether this job supports the manual reset action. See
            :attr:`WorkflowSpec.supports_reset`.
        """
        self._job_id = job_id
        self._workflow_id = workflow_id
        self._primary = primary
        self._deferred = deferred
        self._deferred_open = False
        self._source_names = source_names
        self._reset_on_run_transition = reset_on_run_transition
        self._supports_reset = supports_reset
        self._input_streams: set[str] = input_streams
        self._context_defaults: dict[str, Any] = context_defaults or {}

    @property
    def job_id(self) -> JobId:
        return self._job_id

    @property
    def workflow_id(self) -> WorkflowId:
        return self._workflow_id

    @property
    def start_time(self) -> Timestamp | None:
        """Start of the primary part's accumulation."""
        return self._primary.start_time

    @property
    def end_time(self) -> Timestamp | None:
        """End of the primary part's accumulation."""
        return self._primary.end_time

    @property
    def source_names(self) -> list[str]:
        return self._source_names

    @property
    def input_stream_names(self) -> set[str]:
        """Every non-primary stream name this job consumes."""
        return self._input_streams

    @property
    def gating_streams(self) -> set[str]:
        """Context stream names whose value must be available before running.

        These gate the primary part, and with it the job. See
        :meth:`missing_context` and
        :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
        """
        return self._primary.gating_streams

    @property
    def deferred_gate_closed(self) -> bool:
        """The job has a deferred part whose gate has not opened yet."""
        return self._deferred is not None and not self._deferred_open

    @property
    def deferred_gating_streams(self) -> set[str]:
        """Context stream names gating the deferred part; empty without one."""
        return self._deferred.gating_streams if self._deferred is not None else set()

    def open_deferred(self) -> None:
        """Deliver data to the deferred part from the next :meth:`add` on.

        One-way: :meth:`reset` leaves the gate open, as the context cache that
        opened it only grows.
        """
        if self._deferred is None:
            raise ValueError(f"Job {self._job_id} has no deferred part.")
        self._deferred_open = True

    @property
    def context_defaults(self) -> dict[str, Any]:
        """Cold-start values for gating streams whose absence is representable.

        Cover the gating streams of both parts. See
        :attr:`~ess.livedata.config.stream.ContextBinding.default`.
        """
        return self._context_defaults

    def missing_context(self, available: set[str]) -> set[str]:
        """
        Gating-stream names that have no value available yet.

        The :class:`JobManager` consults this each tick (against the stream
        names present after refilling the batch from the context cache) to
        decide whether to gate the job: any missing gating stream indicates a
        parametric input
        whose accumulator has not produced a value, so running the workflow
        would either crash or silently produce data attributed to an
        uninitialised context. Dynamic aux (e.g. monitor streams that
        accumulate over time) is not in this set and does not gate.
        See :doc:`/developer/adr/0002-context-stream-gating-at-jobmanager`.
        """
        return self.gating_streams - available

    @property
    def reset_on_run_transition(self) -> bool:
        return self._reset_on_run_transition

    @property
    def supports_reset(self) -> bool:
        return self._supports_reset

    @property
    def _open_deferred(self) -> JobPart | None:
        return self._deferred if self._deferred_open else None

    def add(self, data: JobData) -> JobReply:
        """Accumulate ``data`` into the primary part and, if open, the deferred part.

        A failure of the primary part is an error and keeps the deferred part
        from seeing the data. A failure of the deferred part is a warning: the
        primary part accepted the data and the job can still finalize it.
        """
        try:
            self._primary.accumulate(data, job_id=self._job_id)
        except Exception:
            tb = traceback.format_exc()
            message = f"Job failed to process latest data.\n\n{tb}"
            return JobReply(job_id=self._job_id, error_message=message)
        if (deferred := self._open_deferred) is not None:
            try:
                deferred.accumulate(data, job_id=self._job_id)
            except Exception:
                tb = traceback.format_exc()
                message = f"Deferred part failed to process latest data.\n\n{tb}"
                return JobReply(job_id=self._job_id, warning_message=message)
        return JobReply(job_id=self._job_id)

    def process(
        self, data: JobData, *, finalize: bool = False
    ) -> tuple[JobReply, JobResult | None]:
        """Accumulate data and optionally finalize.

        Parameters
        ----------
        data:
            The data to accumulate. If empty, accumulation is skipped.
        finalize:
            If True, finalize even if this push did not deliver primary data
            (e.g., to retry after a previous finalization failure). A failed
            push never finalizes.
        """
        if data.is_empty():
            reply = JobReply(job_id=self._job_id)
        else:
            reply = self.add(data)
        finalize = not reply.has_error and (finalize or data.is_active())
        result = self.get() if finalize else None
        return reply, result

    def get(self) -> JobResult:
        """Finalize and merge the outputs of the primary and the open deferred part.

        A deferred part that has not accumulated primary data since its gate
        opened (or since a reset) contributes no outputs. Its failure is
        reported as a warning, alongside the primary part's outputs. Output
        names shared by both parts are a programming error and fail the result.
        """
        try:
            outputs = self._primary.finalize()
            warnings = []
            deferred = self._open_deferred
            if deferred is not None and deferred.start_time is not None:
                try:
                    deferred_outputs = deferred.finalize()
                except Exception:
                    tb = traceback.format_exc()
                    warnings.append(f"Deferred part failed to compute result.\n\n{tb}")
                else:
                    if shared := outputs.keys() & deferred_outputs.keys():
                        raise ValueError(
                            "Primary and deferred part both produce output(s): "
                            f"{', '.join(sorted(shared))}"
                        )
                    outputs.update(deferred_outputs)
            if none_keys := [key for key, val in outputs.items() if val is None]:
                warnings.insert(
                    0,
                    f"Workflow returned None for output(s): {', '.join(none_keys)}. "
                    "These outputs were excluded from the result.",
                )
            data = sc.DataGroup(
                {key: val for key, val in outputs.items() if val is not None}
            )
            return JobResult(
                job_id=self._job_id,
                workflow_id=self._workflow_id,
                start_time=self.start_time,
                end_time=self.end_time,
                data=data,
                warning_message='\n\n'.join(warnings) or None,
            )
        except Exception:
            tb = traceback.format_exc()
            message = f"Job failed to compute result.\n\n{tb}"
            return JobResult(
                job_id=self._job_id,
                workflow_id=self._workflow_id,
                start_time=self.start_time,
                end_time=self.end_time,
                error_message=message,
            )

    def reset(self) -> None:
        """Clear the accumulated state of every part.

        An open deferred gate stays open, as the primary part stays active.
        """
        self._primary.clear()
        if self._deferred is not None:
            self._deferred.clear()
