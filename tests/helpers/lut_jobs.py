# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Create and run jobs of real instruments the way the backend does.

Jobs are processed directly, without a ``JobManager``. Tests therefore supply
the context the ``JobManager`` would add, in particular the defaults of the
bindings that no producer has published (ADR 0002).
"""

from __future__ import annotations

import uuid

import scipp as sc

from ess.livedata.config.chopper import delay_setpoint_stream, speed_setpoint_stream
from ess.livedata.config.instrument import Instrument
from ess.livedata.config.workflow_spec import JobId, WorkflowConfig, WorkflowId
from ess.livedata.core.job import Job, JobData, JobResult
from ess.livedata.core.job_manager import JobFactory
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.workflows.wavelength_lut_workflow_specs import (
    CHOPPER_CASCADE_SOURCE,
)


def nxlog(value: float, unit: str | None) -> sc.DataArray:
    """A constant NXlog with three samples."""
    time = sc.epoch(unit='ns') + sc.arange('time', 3, unit='ns')
    return sc.DataArray(
        sc.full(value=value, sizes={'time': 3}, unit=unit), coords={'time': time}
    )


def spec_id(instrument: Instrument, name: str) -> WorkflowId:
    return next(w for w in instrument.workflow_factory if w.name == name)


def create_job(
    instrument: Instrument,
    name: str,
    source_name: str,
    params=None,
    aux_source_names: dict[str, str] | None = None,
) -> Job:
    """Create a job the way the backend does, params and all.

    Job creation is where a gate is decided, so a test that wants to know what
    a job waits for has to build one: which context streams a job requests is a
    property of the graph its params produce, not of its spec (ADR 0010).
    """
    workflow_id = spec_id(instrument, name)
    job_id = JobId(source_name=source_name, job_number=uuid.uuid4())
    config = WorkflowConfig.from_params(
        workflow_id=workflow_id,
        job_id=job_id,
        params=None if params is None else params.model_dump(),
        aux_source_names=aux_source_names,
    )
    service = instrument.workflow_factory.get_service(workflow_id)
    return JobFactory(instrument, service_name=service).create(
        job_id=job_id, config=config
    )


def run_lut_job(
    instrument: Instrument,
    *,
    delays: dict[str, float],
    speeds: dict[str, float] | None = None,
    params=None,
    timing_log: sc.DataArray | None = None,
) -> JobResult:
    """Run the lookup-table job once and return its result.

    ``speeds`` overrides individual chopper rotation-speed setpoints; the rest
    run at the source frequency. ``delays`` gives chopper delays in
    nanoseconds; the rest are zero. ``timing_log`` is the timing stream, if the
    job binds it, else the job sees the binding's default.
    """
    speeds = speeds or {}
    job = create_job(instrument, 'wavelength_lut', CHOPPER_CASCADE_SOURCE, params)
    aux = instrument.bound_context_defaults(
        spec_id(instrument, 'wavelength_lut'), CHOPPER_CASCADE_SOURCE
    )
    if timing_log is not None:
        aux[instrument.source_pulse_stream] = timing_log
    for chopper in instrument.choppers:
        aux[speed_setpoint_stream(chopper)] = nxlog(
            speeds.get(chopper, 14.0),
            instrument.streams[speed_setpoint_stream(chopper)].units,
        )
        aux[delay_setpoint_stream(chopper)] = nxlog(
            delays.get(chopper, 0.0),
            instrument.streams[delay_setpoint_stream(chopper)].units,
        )
    data = JobData(
        start_time=Timestamp.from_ns(0),
        end_time=Timestamp.from_ns(1),
        primary_data={CHOPPER_CASCADE_SOURCE: nxlog(1.0, None)},
        aux_data=aux,
    )
    reply, result = job.process(data, finalize=True)
    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    return result
