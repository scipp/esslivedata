# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""End-to-end test of the streamed wavelength lookup table on real instruments.

Runs the real chain with real specs: the lookup-table job computes the detector
and monitor tables, they are extracted as context messages, serialized to da00,
ingested back through the Kafka route, and delivered to a wavelength-mode
monitor job as context. Nothing here is stubbed except the transport itself,
which is exercised by round-tripping the actual serializer and adapter.

This is the test that fails if any single link in ADR 0010's feedback edge is
mis-wired -- the stream name, the da00 source name, the ingest route, the block
selection, the reassembly provider, or the gate.
"""

from __future__ import annotations

import sys
import uuid

import numpy as np
import pytest
import scipp as sc
from structlog.testing import capture_logs

from ess.livedata.config.chopper import delay_setpoint_stream, speed_setpoint_stream
from ess.livedata.config.instrument import Instrument, instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.config.models import ROI, Interval, RectangleROI
from ess.livedata.config.source_pulses import RATE_ENV_VAR, REFERENCE_ENV_VAR
from ess.livedata.config.streams import get_stream_mapping
from ess.livedata.config.workflow_spec import JobId, WorkflowConfig
from ess.livedata.core.context_outputs import ContextOutputExtractor
from ess.livedata.core.job import JobData, JobReply, JobResult
from ess.livedata.core.job_manager import JobFactory
from ess.livedata.core.message import StreamId, StreamKind
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.kafka.message_adapter import FakeKafkaMessage
from ess.livedata.kafka.routes import RoutingAdapterBuilder
from ess.livedata.kafka.sink_serializers import make_default_sink_serializer
from ess.livedata.parameter_models import (
    DspacingEdges,
    DspacingUnit,
    WavelengthEdges,
    WavelengthRange,
    WavelengthUnit,
)
from ess.livedata.preprocessors.data_reduction import ReductionPreprocessorFactory
from ess.livedata.preprocessors.detector_data import (
    DetectorPreprocessorFactory,
    get_nexus_geometry_filename,
)
from ess.livedata.preprocessors.to_nxevent_data import DetectorEvents, MonitorEvents
from ess.livedata.workflows.detector_view_specs import CoordinateModeSettings
from ess.livedata.workflows.lut_blocks import block_ranges, select_block
from ess.livedata.workflows.lut_ranges import component_ltotal_range
from ess.livedata.workflows.wavelength_lut_workflow_specs import (
    CHOPPER_CASCADE_SOURCE,
    DETECTOR_LUT_OUTPUT,
    LUT_STREAM_NAMES,
    MONITOR_LUT_OUTPUT,
    SourceWavelengthRange,
)

pytestmark = pytest.mark.slow

MONITOR = 'monitor_bunker'
DETECTOR = 'high_resolution_detector'
DETECTOR_STREAM = LUT_STREAM_NAMES[DETECTOR_LUT_OUTPUT]
MONITOR_STREAM = LUT_STREAM_NAMES[MONITOR_LUT_OUTPUT]


@pytest.fixture(scope='module')
def dream() -> Instrument:
    get_config('dream')
    instrument = instrument_registry['dream']
    instrument.load_factories()
    return instrument


def _nxlog(value: float, unit) -> sc.DataArray:
    time = sc.epoch(unit='ns') + sc.arange('time', 3, unit='ns')
    return sc.DataArray(
        sc.full(value=value, sizes={'time': 3}, unit=unit), coords={'time': time}
    )


def _spec_id(instrument: Instrument, name: str):
    return next(w for w in instrument.workflow_factory if w.name == name)


def _params_model(instrument: Instrument, name: str):
    registration = instrument.workflow_factory.registration(_spec_id(instrument, name))
    return registration.spec.params


def _create_job(
    instrument: Instrument,
    name: str,
    source_name: str,
    params=None,
    aux_source_names: dict[str, str] | None = None,
):
    """Create a job the way the backend does, params and all.

    Job creation is where a gate is decided, so a test that wants to know what
    a job waits for has to build one: which context streams a job requests is a
    property of the graph its params produce, not of its spec (ADR 0010).
    """
    workflow_id = _spec_id(instrument, name)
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


#: A DREAM phasing whose cascade transmits, in nanoseconds of chopper delay at
#: 14 Hz. Zero delay throughout closes the beam, giving an all-NaN table under
#: which every event is dropped, so the consumer half of this chain needs a
#: cascade that actually lets neutrons through to show that events are
#: converted. The phasing depends on each chopper's ``beam_position`` and axle
#: position in the geometry artifact. If a new artifact changes either and these
#: stop working, re-derive them by scanning each chopper's delay over one
#: rotation in beam order and keeping what maximises transmission downstream.
_DREAM_TRANSMITTING_DELAYS_NS = {
    'pulse_shaping_chopper2': 7_281_000.0,
    'pulse_shaping_chopper1': 32_831_000.0,
    'overlap_chopper': 14_462_000.0,
    'band_chopper': 30_203_000.0,
    'T0_chopper': 22_331_000.0,
}


def _events_across_one_frame(count: int = 200) -> sc.DataArray:
    """Binned events spanning a pulse, in the shape ``ToNXevent_data`` hands over.

    Spread across the whole frame so some fall in whatever window the cascade
    leaves open; events bunched at the start of the frame convert to NaN under
    any realistic phasing and would say nothing about the table.
    """
    toa = sc.linspace('event', 0.0, 1e9 / 14.0, count, unit='ns')
    events = sc.DataArray(
        data=sc.ones(sizes={'event': count}, dtype='float64', unit='counts'),
        coords={'event_time_offset': toa},
    )
    sizes = sc.array(dims=['event_time_zero'], values=[count], unit=None, dtype='int64')
    return sc.DataArray(
        sc.bins(begin=sc.cumsum(sizes, mode='exclusive'), dim='event', data=events)
    )


def _detector_events_across_one_frame(count: int = 200) -> sc.DataArray:
    """Like :func:`_events_across_one_frame`, but hitting one detector pixel.

    Carries the pulse time as ``ToNXevent_data`` does, which converting at a
    pulse stride above one needs.
    """
    constituents = _events_across_one_frame(count).bins.constituents
    events = constituents['data'].copy()
    # First pixel of DREAM's high-resolution bank.
    events.coords['event_id'] = sc.full(
        dims=['event'], shape=[count], value=1122337, unit=None, dtype='int32'
    )
    binned = sc.DataArray(
        sc.bins(
            begin=constituents['begin'],
            end=constituents['end'],
            dim='event',
            data=events,
        )
    )
    binned.coords['event_time_zero'] = sc.datetimes(
        dims=['event_time_zero'], values=['2026-09-10T08:00:00'], unit='ns'
    )
    return binned


def _run_lut_job(
    instrument: Instrument,
    *,
    delays: dict[str, float],
    speeds: dict[str, float] | None = None,
    params=None,
):
    """Run the lookup-table job once and return its result.

    ``speeds`` overrides individual chopper rotation-speed setpoints; the rest
    run at the source frequency. ``delays`` gives chopper delays in
    nanoseconds; the rest are zero.
    """
    speeds = speeds or {}
    job = _create_job(instrument, 'wavelength_lut', CHOPPER_CASCADE_SOURCE, params)
    aux = {}
    for chopper in instrument.choppers:
        aux[speed_setpoint_stream(chopper)] = _nxlog(
            speeds.get(chopper, 14.0),
            instrument.streams[speed_setpoint_stream(chopper)].units,
        )
        aux[delay_setpoint_stream(chopper)] = _nxlog(
            delays.get(chopper, 0.0),
            instrument.streams[delay_setpoint_stream(chopper)].units,
        )
    data = JobData(
        start_time=Timestamp.from_ns(0),
        end_time=Timestamp.from_ns(1),
        primary_data={CHOPPER_CASCADE_SOURCE: _nxlog(1.0, None)},
        aux_data=aux,
    )
    reply, result = job.process(data, finalize=True)
    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    return result


def _detector_events(detector_number: sc.Variable) -> sc.DataArray:
    """One event per pixel, spread over a pulse period, as ToNXevent_data hands
    them to a detector view."""
    ids = detector_number.flatten(to='event').copy()
    n = ids.sizes['event']
    toa = sc.linspace('event', 0.0, 71e6, num=n, unit='ns')
    events = sc.DataArray(
        sc.ones(sizes={'event': n}, dtype='float32', unit='counts'),
        coords={'event_time_offset': toa, 'event_id': ids},
    )
    sizes = sc.array(dims=['event_time_zero'], values=[n], unit=None, dtype='int64')
    return sc.DataArray(
        sc.bins(begin=sc.cumsum(sizes, mode='exclusive'), dim='event', data=events)
    )


def _ingest(instrument: Instrument, result) -> dict[str, sc.DataArray]:
    """Put a lookup-table result on the wire and take it off again."""
    messages = ContextOutputExtractor(registry=instrument.workflow_factory).extract(
        [result]
    )
    serializer = make_default_sink_serializer(instrument=instrument.name)
    adapter = (
        RoutingAdapterBuilder(
            stream_mapping=get_stream_mapping(instrument=instrument.name, dev=True)
        )
        .with_livedata_context_route()
        .build()
    )
    out = {}
    for message in messages:
        serialized = serializer.serialize(message)
        received = adapter.adapt(
            FakeKafkaMessage(value=serialized.value, topic=serialized.topic)
        )
        assert received.stream.kind == StreamKind.LIVEDATA_CONTEXT
        out[received.stream.name] = received.value
    return out


@pytest.fixture(scope='module')
def ingested(dream: Instrument) -> dict[str, sc.DataArray]:
    """The group tables as they arrive at a consuming service."""
    return _ingest(dream, _run_lut_job(dream, delays=_DREAM_TRANSMITTING_DELAYS_NS))


def test_publishes_one_table_per_group(ingested: dict[str, sc.DataArray]) -> None:
    # Two messages for seven components: what the components share is a
    # beamline, and a table is a function of position on it.
    assert set(ingested) == {DETECTOR_STREAM, MONITOR_STREAM}


def test_tables_survive_the_wire_with_their_scalar_fields(
    ingested: dict[str, sc.DataArray],
) -> None:
    table = ingested[MONITOR_STREAM]

    assert table.dims == ('distance', 'event_time_offset')
    assert table.unit == 'angstrom'
    for coord in (
        'pulse_period',
        'pulse_stride',
        'distance_resolution',
        'time_resolution',
    ):
        assert coord in table.coords, coord


def test_detectors_share_one_dense_block(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    """DREAM's five banks sit within two metres of each other, so one block
    covers them all -- against four metres of range if each got its own."""
    (block,) = block_ranges(ingested[DETECTOR_STREAM])

    assert (block[1] - block[0]) < sc.scalar(2.5, unit='m')


def test_monitors_get_a_block_each_with_nothing_in_between(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    """The bunker monitor sits ~6.6 m from the source and the cave monitor
    ~72 m; a table spanning both would be 65 m of empty rows."""
    blocks = block_ranges(ingested[MONITOR_STREAM])

    assert len(blocks) == len(set(dream.monitors) & dream.lut_components)
    assert all((upper - lower) < sc.scalar(1.0, unit='m') for lower, upper in blocks)


def test_each_monitor_selects_its_own_block_off_the_wire(
    ingested: dict[str, sc.DataArray],
) -> None:
    """What replaces a stream per monitor: the roles differ by flight path, not
    by the stream they bind."""
    table = ingested[MONITOR_STREAM]
    bunker, cave = block_ranges(table)

    near = select_block(table, 0.5 * (bunker[0] + bunker[1]))
    far = select_block(table, 0.5 * (cave[0] + cave[1]))

    assert near.coords['distance'].max() < far.coords['distance'].min()


def test_every_placeable_component_has_a_block_covering_it(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    """The invariant the two sides never exchange: producer and consumer derive
    the same flight paths from the same artifact, in different services. A
    component whose block went missing would gate fine and then fail at every
    recompute."""
    filename = str(get_nexus_geometry_filename('dream'))
    for names, stream, is_monitor in (
        (dream.detector_names, DETECTOR_STREAM, False),
        (dream.monitors, MONITOR_STREAM, True),
    ):
        for name in set(names) & dream.lut_components:
            lower, upper = component_ltotal_range(
                filename,
                name,
                is_monitor=is_monitor,
                axis_ranges=dream.axis_ranges,
            )
            block = select_block(ingested[stream], 0.5 * (lower + upper))
            assert block.sizes['distance'] > 1, name


def test_wavelength_job_gates_on_its_table_and_toa_job_does_not(
    dream: Instrument,
) -> None:
    """Nothing declares this: one params model reaches the table provider and
    the other reduces straight from time of arrival, and the gate follows."""
    params_model = _params_model(dream, 'monitor_histogram')

    toa = _create_job(dream, 'monitor_histogram', MONITOR, params_model())
    wavelength = _create_job(
        dream,
        'monitor_histogram',
        MONITOR,
        params_model(coordinate_mode=CoordinateModeSettings(mode='wavelength')),
    )

    assert toa.gating_streams == set()
    assert wavelength.gating_streams == {MONITOR_STREAM}


def _run_wavelength_monitor_job(
    instrument: Instrument, table: sc.DataArray
) -> tuple[JobReply, JobResult]:
    """Feed one frame of monitor events to a wavelength-mode monitor job."""
    params_model = _params_model(instrument, 'monitor_histogram')
    job = _create_job(
        instrument,
        'monitor_histogram',
        MONITOR,
        params_model(coordinate_mode=CoordinateModeSettings(mode='wavelength')),
    )
    data = JobData(
        start_time=Timestamp.from_ns(0),
        end_time=Timestamp.from_ns(1),
        primary_data={MONITOR: _events_across_one_frame()},
        aux_data={MONITOR_STREAM: table},
    )
    return job.process(data, finalize=True)


def test_wavelength_monitor_job_consumes_the_streamed_table(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    """The whole chain: a job created in wavelength mode takes the table that
    came off the wire as context and reduces with it, with no file anywhere."""
    reply, result = _run_wavelength_monitor_job(dream, ingested[MONITOR_STREAM])

    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    assert result.data['cumulative'].unit == 'counts'
    # Events were actually converted, not dropped as NaN. Without this the test
    # passes on a table that assigns no wavelength at all, which is what it did
    # while the cascade was closed.
    assert result.data['cumulative'].sum().value > 0


def _run_wavelength_detector_view(
    instrument: Instrument, table: sc.DataArray
) -> tuple[JobReply, JobResult]:
    """Feed one frame of detector events to a wavelength-mode detector view.

    The job is driven directly, so the cold-start context the ``JobManager``
    would deliver (the empty ROI requests) is fed alongside the table.
    """
    params_model = _params_model(instrument, 'detector_projection')
    job = _create_job(
        instrument,
        'detector_projection',
        DETECTOR,
        params_model(coordinate_mode=CoordinateModeSettings(mode='wavelength')),
    )
    data = JobData(
        start_time=Timestamp.from_ns(0),
        end_time=Timestamp.from_ns(1),
        primary_data={DETECTOR: _detector_events_across_one_frame(count=200)},
        aux_data={
            **instrument.bound_context_defaults(
                _spec_id(instrument, 'detector_projection'), DETECTOR
            ),
            DETECTOR_STREAM: table,
        },
    )
    return job.process(data, finalize=True)


def test_wavelength_detector_view_counts_only_events_with_a_wavelength(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    """A detector view over the full wavelength range still omits events the
    table assigns no wavelength, unlike a time-of-arrival view, which shows
    them all."""
    reply, result = _run_wavelength_detector_view(dream, ingested[DETECTOR_STREAM])

    assert not reply.has_error, reply.error_message
    assert 0 < result.data['counts_total'].value < 200


_POWDER_AUX = {'cave_monitor': 'monitor_cave'}


def test_powder_reduction_gates_on_the_detector_table(dream: Instrument) -> None:
    """Powder has no time-of-arrival mode to fall back to, so every job waits
    for the table. Normalization is by proton charge, so no output converts the
    cave monitor and the monitor table is not requested."""
    job = _create_job(dream, 'powder_reduction', DETECTOR, aux_source_names=_POWDER_AUX)

    assert job.gating_streams == {DETECTOR_STREAM}


def test_powder_reduction_consumes_the_streamed_table(
    dream: Instrument, ingested: dict[str, sc.DataArray]
) -> None:
    params_model = _params_model(dream, 'powder_reduction')
    # The test phasing transmits wavelengths outside the default range, so open
    # the wavelength and d-spacing ranges to see every converted event.
    params = params_model(
        wavelength_range=WavelengthRange(
            start=0.01, stop=50.0, unit=WavelengthUnit.ANGSTROM
        ),
        dspacing_edges=DspacingEdges(
            start=0.01, stop=100.0, num_bins=100, unit=DspacingUnit.ANGSTROM
        ),
    )
    job = _create_job(
        dream, 'powder_reduction', DETECTOR, params, aux_source_names=_POWDER_AUX
    )
    data = JobData(
        start_time=Timestamp.from_ns(0),
        end_time=Timestamp.from_ns(1),
        primary_data={DETECTOR: _detector_events_across_one_frame(count=200)},
        aux_data={
            'monitor_cave': _events_across_one_frame(),
            DETECTOR_STREAM: ingested[DETECTOR_STREAM],
        },
    )
    reply, result = job.process(data, finalize=True)

    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    assert result.data['focussed_data_dspacing'].sum().value > 0


def test_chopper_out_of_phase_empties_the_consumer(dream: Instrument) -> None:
    """The out-of-phase mechanism in isolation, end to end (#1309).

    Every other chopper runs at the source frequency, so the 5 Hz overlap
    chopper is the only reason the table blocks; see
    ``test_dream_prod_setpoints_empty_the_consumer`` for the configuration as
    actually observed.

    An overlap chopper at 5 Hz cannot be phase-locked to a 14 Hz source. The
    lookup-table job publishes a table that lets nothing through rather than
    raising, so the consumer replaces the table it had and keeps publishing
    with no counts: the same result as an opening too narrow to catch any
    neutrons.
    """
    table = _ingest(
        dream,
        _run_lut_job(
            dream,
            speeds={'overlap_chopper': 5.0},
            delays=_DREAM_TRANSMITTING_DELAYS_NS,
        ),
    )

    reply, result = _run_wavelength_monitor_job(dream, table[MONITOR_STREAM])

    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    assert result.data['current'].sum().value == 0


#: DREAM's rotation-speed setpoints as the timeseries service received them on
#: 2026-09-10 (#1309), in Hz. The overlap chopper is not phase-locked to the
#: 14 Hz source, and the T0 chopper is parked.
_DREAM_PROD_SPEEDS = {
    'pulse_shaping_chopper1': 7.0,
    'pulse_shaping_chopper2': 7.0,
    'band_chopper': 14.0,
    'overlap_chopper': 5.0,
    'T0_chopper': 0.0,
}

#: A phasing that transmits at ``_DREAM_PROD_SPEEDS`` once the overlap chopper
#: is brought into sync at 7 Hz, derived the same way as
#: ``_DREAM_TRANSMITTING_DELAYS_NS``. That phasing itself blocks the beam at
#: these speeds, so a test using it would empty the table whatever the overlap
#: chopper did. The parked T0 chopper needs no delay.
_DREAM_PROD_TRANSMITTING_DELAYS_NS = {
    'pulse_shaping_chopper2': 40_389_000.0,
    'pulse_shaping_chopper1': 137_092_000.0,
    'overlap_chopper': 97_953_000.0,
    'band_chopper': 4_775_000.0,
}


def test_dream_prod_setpoints_empty_the_consumer(dream: Instrument) -> None:
    """DREAM's PROD failure at the setpoints actually observed (#1309).

    essreduce treats the parked T0 chopper as open, so it is the overlap
    chopper that empties the table: in sync at 7 Hz the same cascade
    transmits. Both are named in the log: whether a parked disc really sits
    open is not knowable from its speed (#1312). The pulse-shaping choppers are
    not named: they set the pulse stride to 2, at which they are in sync.

    Consumed by a detector view rather than a monitor job: the pulse-shaping
    choppers at 7 Hz make the pulse stride 2, and a wavelength-mode monitor job
    cannot convert at a stride above one because its events do not carry
    ``event_time_zero``.
    """
    in_sync = _ingest(
        dream,
        _run_lut_job(
            dream,
            speeds={**_DREAM_PROD_SPEEDS, 'overlap_chopper': 7.0},
            delays=_DREAM_PROD_TRANSMITTING_DELAYS_NS,
        ),
    )
    assert np.isfinite(in_sync[DETECTOR_STREAM].values).any()

    with capture_logs() as captured:
        result = _run_lut_job(
            dream,
            speeds=_DREAM_PROD_SPEEDS,
            delays=_DREAM_PROD_TRANSMITTING_DELAYS_NS,
        )
    logged = {
        entry['event']: entry['choppers']
        for entry in captured
        if entry['event'].startswith('choppers_')
    }
    assert logged == {
        'choppers_out_of_sync_with_frame': {'overlap_chopper': 5.0},
        'choppers_stopped': ['T0_chopper'],
    }

    table = _ingest(dream, result)
    assert not np.isfinite(table[DETECTOR_STREAM].values).any()
    reply, result = _run_wavelength_detector_view(dream, table[DETECTOR_STREAM])

    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    assert result.data['current'].nansum().value == 0


@pytest.fixture(scope='module')
def loki() -> Instrument:
    get_config('loki')
    instrument = instrument_registry['loki']
    instrument.load_factories()
    return instrument


class TestLokiMotionAndRoles:
    """LOKI exercises the two cases DREAM cannot.

    Its rear bank rides a declared axis, and ``beam_monitor_m4`` rides an
    undeclared one; and its I(Q) reduction needs a table per sciline
    ``Component`` rather than one per source.
    """

    def test_declared_axis_makes_the_rear_bank_placeable(
        self, loki: Instrument
    ) -> None:
        assert 'loki_detector_0' in loki.lut_components

    def test_component_on_an_undeclared_axis_has_no_table(
        self, loki: Instrument
    ) -> None:
        # No nominal position, so no range, so no table -- and therefore no
        # binding anywhere, rather than a table placed at a guessed distance.
        assert 'beam_monitor_m4' not in loki.lut_components

    @pytest.mark.parametrize(
        'monitors',
        [
            {
                'incident_monitor': 'beam_monitor_m2',
                'transmission_monitor': 'beam_monitor_m3',
            },
            {
                'incident_monitor': 'beam_monitor_m1',
                'transmission_monitor': 'beam_monitor_m3',
            },
        ],
        ids=['default_monitors', 'other_incident_monitor'],
    )
    def test_reduction_gates_on_one_stream_per_group(
        self, loki: Instrument, monitors: dict[str, str]
    ) -> None:
        """Two streams for three components, whichever monitors are selected.

        Both monitor roles read blocks of the shared monitor table, so the gate
        is a property of the groups the graph reaches, not of the aux selection.
        A reduction has no coordinate mode to opt out with either: it always
        reduces to wavelength, so it always waits for both tables.
        """
        job = _create_job(
            loki,
            'i_of_q',
            'loki_detector_0',
            _params_model(loki, 'i_of_q')(),
            aux_source_names=monitors,
        )

        assert {
            name for name in job.gating_streams if name.startswith('wavelength_lut/')
        } == {DETECTOR_STREAM, MONITOR_STREAM}

    def test_selecting_a_monitor_without_a_table_fails_at_job_creation(
        self, loki: Instrument
    ) -> None:
        """``beam_monitor_m4`` has no block in the monitor table. The gate would
        open on the table's arrival and the job would then fail at every
        recompute, so the factory rejects the selection before the job exists."""
        registration = loki.workflow_factory.registration(_spec_id(loki, 'i_of_q'))

        with pytest.raises(ValueError, match='beam_monitor_m4'):
            registration.factory(
                'loki_detector_0',
                registration.spec.params(),
                {
                    'incident_monitor': 'beam_monitor_m4',
                    'transmission_monitor': 'beam_monitor_m3',
                },
            )

    @pytest.mark.parametrize('mode', ['toa', 'wavelength'])
    def test_monitor_view_needs_a_table_only_in_wavelength_mode(
        self, loki: Instrument, mode: str
    ) -> None:
        """Same failure as above, for a job on the monitor itself."""
        name = 'monitor_histogram'
        params = _params_model(loki, name)(
            coordinate_mode=CoordinateModeSettings(mode=mode)
        )

        _create_job(loki, name, 'beam_monitor_m1', params)
        if mode == 'toa':
            _create_job(loki, name, 'beam_monitor_m4', params)
        else:
            with pytest.raises(ValueError, match='beam_monitor_m4'):
                _create_job(loki, name, 'beam_monitor_m4', params)

    def test_default_monitor_selection_is_placeable(self, loki: Instrument) -> None:
        """A default naming an unplaceable monitor would break I(Q) for anyone
        who never touches the monitor selectors, so the defaults must stay on
        the placeable side of the guard above."""
        aux_sources = loki.workflow_factory.registration(
            _spec_id(loki, 'i_of_q')
        ).spec.aux_sources

        defaults = {inp.default for inp in aux_sources.inputs.values()}

        assert defaults <= loki.lut_components


_LOKI_SAMPLE_MOTORS = {
    'linear_sample_changer',
    'sample_stack_x',
    'sample_stack_y',
    'sample_stack_z',
}
#: Front-left bank, out to 42 degrees scattering angle.
_LOKI_FRONT_BANK = 'loki_detector_6'


def _loki_xy_projection(loki: Instrument, mode: str):
    params_model = _params_model(loki, 'detector_xy_projection')
    return _create_job(
        loki,
        'detector_xy_projection',
        _LOKI_FRONT_BANK,
        params_model(coordinate_mode=CoordinateModeSettings(mode=mode)),
    )


class TestLokiSampleMove:
    """``Ltotal`` runs source -> sample -> pixel, so a wavelength view depends on
    the sample position and a time-of-arrival view does not."""

    @pytest.mark.parametrize('mode', ['toa', 'wavelength'])
    def test_detector_view_waits_for_the_sample_only_in_wavelength_mode(
        self, loki: Instrument, mode: str
    ) -> None:
        job = _loki_xy_projection(loki, mode)

        expected = _LOKI_SAMPLE_MOTORS if mode == 'wavelength' else set()
        assert job.gating_streams & _LOKI_SAMPLE_MOTORS == expected

    def test_wavelength_view_resets_when_the_sample_moves(
        self, loki: Instrument
    ) -> None:
        """Summing across a sample move would mix two wavelength calibrations.

        At this bank's angles a 20 cm move along the beam shifts the wavelength by
        up to 0.2 %, which moves some events across the edge of the wavelength
        range: the counts per update change, which shows the move took effect.
        """
        tables = _ingest(loki, _run_lut_job(loki, delays={}))
        job = _loki_xy_projection(loki, 'wavelength')
        events = _detector_events(loki.get_detector_number(_LOKI_FRONT_BANK))

        def update(*, z: float, cold_start: bool = False) -> sc.DataGroup:
            context = {
                **loki.bound_context_defaults(
                    _spec_id(loki, 'detector_xy_projection'), _LOKI_FRONT_BANK
                ),
                DETECTOR_STREAM: tables[DETECTOR_STREAM],
            }
            motors = {
                name: _nxlog(z if name == 'sample_stack_z' else 0.0, 'mm')
                for name in _LOKI_SAMPLE_MOTORS
            }
            data = JobData(
                start_time=Timestamp.from_ns(0),
                end_time=Timestamp.from_ns(1),
                primary_data={_LOKI_FRONT_BANK: events},
                aux_data={**(context if cold_start else {}), **motors},
            )
            reply, result = job.process(data, finalize=True)
            assert not reply.has_error, reply.error_message
            assert result.error_message is None, result.error_message
            return result.data

        first = update(z=0.0, cold_start=True)
        unmoved = update(z=0.0)
        moved = update(z=200.0)

        per_update = first['counts_total'].value
        assert per_update > 0
        assert unmoved['counts_total_cumulative'].value == 2 * per_update
        assert moved['counts_total'].value != per_update
        assert moved['counts_total_cumulative'].value == moved['counts_total'].value


@pytest.fixture(scope='module')
def estia() -> Instrument:
    get_config('estia')
    instrument = instrument_registry['estia']
    instrument.load_factories()
    return instrument


@pytest.fixture(scope='module')
def estia_tables(estia):
    # A 30 ms bandwidth-chopper delay transmits the reduction's wavelength band.
    return _ingest(estia, _run_lut_job(estia, delays={'bwc': 30_000_000.0}))


class TestEstiaReflectometry:
    @pytest.fixture
    def reduction(self, estia, estia_tables):
        rng = np.random.default_rng(seed=1)
        n_events = 2000
        pixels = estia.get_detector_number('multiblade_detector').values.flatten()
        events = sc.DataArray(
            data=sc.ones(sizes={'event': n_events}, dtype='float32', unit='counts'),
            coords={
                'event_time_offset': sc.array(
                    dims=['event'], values=rng.uniform(1e7, 6e7, n_events), unit='ns'
                ),
                'event_id': sc.array(
                    dims=['event'],
                    values=rng.choice(pixels, n_events),
                    unit=None,
                ),
            },
        )
        sizes = sc.array(dims=['event_time_zero'], values=[n_events], unit=None)
        binned = sc.DataArray(
            sc.bins(begin=sc.cumsum(sizes, mode='exclusive'), dim='event', data=events),
            coords={
                'event_time_zero': sc.datetimes(
                    dims=['event_time_zero'], values=[10**9], unit='ns'
                )
            },
        )
        values = {
            'detector_arm_rotation': 0.0,
            'sample_rotation': 0.8,
            'sample_lateral_adjustment': 0.0,
            'source/pulse_charge': 1.0,
            **{f'hexapod_{axis}': 0.0 for axis in ('rx', 'ry', 'rz', 'tx', 'ty', 'tz')},
        }
        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={'multiblade_detector': binned},
            aux_data={
                DETECTOR_STREAM: estia_tables[DETECTOR_STREAM],
                **{
                    stream: _nxlog(value, estia.streams[stream].units)
                    for stream, value in values.items()
                },
            },
        )
        return _create_job(
            estia, 'reflectometry_reduction', 'multiblade_detector'
        ), data

    def test_logical_view_does_not_wait_for_reduction_context(self, estia):
        job = _create_job(
            estia, 'estia_multiblade_detector_view', 'multiblade_detector'
        )
        assert not job.gating_streams

    def test_pulse_charge_routes_to_consuming_services(self, estia):
        from ess.livedata.config.route_derivation import gather_source_names

        services = ('data_reduction', 'detector_data', 'monitor_data', 'timeseries')
        subscribers = {
            service
            for service in services
            if 'source/pulse_charge' in gather_source_names(estia, service)
        }
        # Timeseries consumes the log as a primary input for plotting.
        assert subscribers == {'data_reduction', 'timeseries'}

    def test_publishes_detector_and_monitor_tables(self, estia_tables):
        assert set(estia_tables) == {DETECTOR_STREAM, MONITOR_STREAM}

    def test_reduction_uses_streamed_table_and_changing_charge(self, reduction):
        job, data = reduction
        assert job.gating_streams == set(data.aux_data)
        reply, result = job.process(data, finalize=True)
        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        assert result.data['i_of_wavelength'].sum().value > 0
        assert result.data['i_of_wavelength'].unit == sc.Unit('counts/uC')

        data.aux_data['source/pulse_charge'] = _nxlog(2.0, 'uC')
        second_reply, second_result = job.process(data, finalize=True)
        assert not second_reply.has_error, second_reply.error_message
        assert second_result.error_message is None, second_result.error_message
        # Independent batches add their variances as well as their intensities.
        first = result.data['i_of_wavelength'].data
        assert sc.allclose(
            second_result.data['i_of_wavelength'].data,
            first + first / 2,
        )

    def test_reduction_accumulates_after_motor_move(self, estia, reduction):
        job, data = reduction
        reply, first = job.process(data, finalize=True)
        assert not reply.has_error, reply.error_message
        data.aux_data['sample_rotation'] = _nxlog(0.9, 'deg')
        data.aux_data['detector_arm_rotation'] = _nxlog(0.1, 'deg')
        fresh_job = _create_job(estia, 'reflectometry_reduction', 'multiblade_detector')
        fresh_reply, fresh_result = fresh_job.process(data, finalize=True)
        assert not fresh_reply.has_error, fresh_reply.error_message
        reply, accumulated = job.process(data, finalize=True)
        assert not reply.has_error, reply.error_message
        expected = (
            first.data['i_of_theta_wavelength']
            + fresh_result.data['i_of_theta_wavelength']
        )
        assert sc.allclose(
            accumulated.data['i_of_theta_wavelength'].data, expected.data
        )

    def test_monitor_reduces_to_wavelength(self, estia, estia_tables):
        params_model = _params_model(estia, 'monitor_histogram')
        job = _create_job(
            estia,
            'monitor_histogram',
            'beam_monitor',
            params_model(coordinate_mode=CoordinateModeSettings(mode='wavelength')),
        )
        assert job.gating_streams == {MONITOR_STREAM}

        frame_time = sc.linspace('frame_time', 0, 71_000_000, num=1001, unit='ns')
        histogram = sc.DataArray(
            sc.ones(sizes={'frame_time': 1000}, unit='counts'),
            coords={'frame_time': frame_time},
        )
        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={'beam_monitor': histogram},
            aux_data={MONITOR_STREAM: estia_tables[MONITOR_STREAM]},
        )
        reply, result = job.process(data, finalize=True)

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        cumulative = result.data['cumulative']
        assert 'wavelength' in cumulative.coords
        assert cumulative.sum().value > 0


@pytest.fixture(scope='module')
def tbl() -> Instrument:
    get_config('tbl')
    instrument = instrument_registry['tbl']
    instrument.load_factories()
    return instrument


@pytest.fixture(scope='module')
def tbl_tables(tbl: Instrument) -> dict[str, sc.DataArray]:
    # Zero delay on both bandwidth choppers transmits, which the non-empty
    # results asserted below rely on.
    return _ingest(tbl, _run_lut_job(tbl, delays={}))


class TestTblWavelengthViews:
    """TBL's detectors take their distance along the beam from a readback, the
    rest of their geometry from the file; ``beam_monitor_1`` is a histogram-mode
    (da00) monitor."""

    @pytest.mark.parametrize(
        ('view', 'source_name'),
        [
            ('he3_detector_view', 'he3_bank_0'),
            ('he3_detector_view', 'he3_bank_1'),
            ('multiblade_detector_view', 'multiblade'),
            ('ngem_detector_view', 'ngem'),
        ],
    )
    # The sample position, the far end of the declared travel, and upstream.
    @pytest.mark.parametrize('z', [0.0, 5.0, -2.0])
    def test_detector_view_reduces_to_wavelength(
        self,
        tbl: Instrument,
        tbl_tables: dict[str, sc.DataArray],
        view: str,
        source_name: str,
        z: float,
    ) -> None:
        params_model = _params_model(tbl, view)
        job = _create_job(
            tbl,
            view,
            source_name,
            params_model(coordinate_mode=CoordinateModeSettings(mode='wavelength')),
        )
        position_stream = f'{source_name}/z_distance'
        assert {DETECTOR_STREAM, position_stream} <= job.gating_streams

        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={
                source_name: _detector_events(tbl.get_detector_number(source_name))
            },
            # The ROI request streams open on their defaults, as the
            # JobManager delivers them when nothing has been published.
            aux_data={
                **tbl.bound_context_defaults(_spec_id(tbl, view), source_name),
                DETECTOR_STREAM: tbl_tables[DETECTOR_STREAM],
                position_stream: _nxlog(z, 'm'),
            },
        )
        reply, result = job.process(data, finalize=True)

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        counts = result.data['counts_total_cumulative']
        assert counts.value > 0

    def test_monitor_reduces_to_wavelength(
        self, tbl: Instrument, tbl_tables: dict[str, sc.DataArray]
    ) -> None:
        params_model = _params_model(tbl, 'monitor_histogram')
        job = _create_job(
            tbl,
            'monitor_histogram',
            'beam_monitor_1',
            params_model(
                coordinate_mode=CoordinateModeSettings(mode='wavelength'),
                # With zero delay the bandwidth choppers pass ~10-15 Å at the
                # monitor, above the default edges.
                wavelength_edges=WavelengthEdges(start=1.0, stop=20.0, num_bins=100),
            ),
        )
        # The monitor rides the filter changer, so its position is streamed too.
        assert job.gating_streams == {MONITOR_STREAM, 'filter_changer_3'}

        frame_time = sc.linspace('frame_time', 0, 71_000_000, num=1001, unit='ns')
        histogram = sc.DataArray(
            sc.ones(sizes={'frame_time': 1000}, unit='counts'),
            coords={'frame_time': frame_time},
        )
        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={'beam_monitor_1': histogram},
            aux_data={
                MONITOR_STREAM: tbl_tables[MONITOR_STREAM],
                'filter_changer_3': _nxlog(0.0, 'mm'),
            },
        )
        reply, result = job.process(data, finalize=True)

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        cumulative = result.data['cumulative']
        assert 'wavelength' in cumulative.coords
        assert cumulative.sum().value > 0


@pytest.fixture(scope='module')
def bifrost() -> Instrument:
    get_config('bifrost')
    instrument = instrument_registry['bifrost']
    instrument.load_factories()
    return instrument


#: Chopper setpoints of the CODA run file ``coda_bifrost_999999_00030899``
#: (rotation-speed setpoints and median delay readbacks). Zero delay closes the
#: cascade, leaving a table under which every event is dropped.
_BIFROST_CODA_SPEEDS_HZ = {
    'pulse_shaping_chopper_1': -112.0,
    'pulse_shaping_chopper_2': -112.0,
    'frame_overlap_chopper_1': -14.0,
    'frame_overlap_chopper_2': -14.0,
    'bandwidth_chopper_1': -14.0,
    'bandwidth_chopper_2': 14.0,
}
_BIFROST_CODA_DELAYS_NS = {
    'pulse_shaping_chopper_1': 12_604_489.4,
    'pulse_shaping_chopper_2': 11_188_814.4,
    'frame_overlap_chopper_1': 68_746_230.0,
    'frame_overlap_chopper_2': 62_031_746.0,
    'bandwidth_chopper_1': 41_865_079.4,
    'bandwidth_chopper_2': 6_547_619.0,
}

_BIFROST_QMAP_MOTORS = (
    'detector_tank_angle',
    'goniometer_upper',
    'goniometer_lower',
    'sample_rotation',
)


@pytest.fixture(scope='module')
def bifrost_tables(bifrost: Instrument) -> dict[str, sc.DataArray]:
    return _ingest(
        bifrost,
        _run_lut_job(
            bifrost, delays=_BIFROST_CODA_DELAYS_NS, speeds=_BIFROST_CODA_SPEEDS_HZ
        ),
    )


class TestBifrostQMap:
    """The detector Q-maps look the detector table up at L1, the
    moderator-to-sample distance, and the elastic monitor Q-map at the monitor's
    own flight path. BIFROST's declared detector block spans both."""

    def test_publishes_detector_and_monitor_tables(
        self, bifrost_tables: dict[str, sc.DataArray]
    ) -> None:
        assert set(bifrost_tables) == {DETECTOR_STREAM, MONITOR_STREAM}

    @pytest.mark.parametrize('spec_name', ['qmap', 'elastic_qmap'])
    def test_qmap_reduces_from_the_streamed_table(
        self,
        bifrost: Instrument,
        bifrost_tables: dict[str, sc.DataArray],
        spec_name: str,
    ) -> None:
        job = _create_job(bifrost, spec_name, 'unified_detector')
        assert job.gating_streams == {DETECTOR_STREAM, *_BIFROST_QMAP_MOTORS}

        # essspectroscopy's wavelength conversion expects the pulse time, which
        # ToNXevent_data provides.
        events = _detector_events(
            bifrost.get_detector_number('unified_detector')
        ).assign_coords(
            event_time_zero=sc.datetimes(
                dims=['event_time_zero'], values=['2026-11-03T08:00:00'], unit='ns'
            )
        )
        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={'unified_detector': events},
            aux_data={
                DETECTOR_STREAM: bifrost_tables[DETECTOR_STREAM],
                **{motor: _nxlog(0.0, 'deg') for motor in _BIFROST_QMAP_MOTORS},
            },
        )
        reply, result = job.process(data, finalize=True)

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        cut = result.data['cut_data']
        assert sc.isfinite(cut.data).all()
        assert cut.sum().value > 0

    def test_elastic_monitor_qmap_reduces_from_the_streamed_table(
        self, bifrost: Instrument, bifrost_tables: dict[str, sc.DataArray]
    ) -> None:
        job = _create_job(bifrost, 'elastic_monitor_qmap', 'elastic_monitor')
        assert job.gating_streams == {DETECTOR_STREAM, *_BIFROST_QMAP_MOTORS}

        events = _events_across_one_frame().assign_coords(
            event_time_zero=sc.datetimes(
                dims=['event_time_zero'], values=['2026-11-03T08:00:00'], unit='ns'
            )
        )
        data = JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={'elastic_monitor': events},
            aux_data={
                DETECTOR_STREAM: bifrost_tables[DETECTOR_STREAM],
                **{motor: _nxlog(0.0, 'deg') for motor in _BIFROST_QMAP_MOTORS},
            },
        )
        reply, result = job.process(data, finalize=True)

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        q_map = result.data['q_map']
        assert sc.isfinite(q_map.data).all()
        assert q_map.sum().value > 0


_TICK_NS = 1e9 / 14
_ONE_HZ_TICKS_PER_PULSE = 14
_ONE_HZ_REFERENCE = '2026-11-30T08:00:00'


@pytest.fixture(scope='module')
def tbl_1hz() -> Instrument:
    """TBL deployed at a 1 Hz source whose ETZ marks every 14 Hz tick.

    The source pulse pattern is read from the environment when the instrument
    module is imported, so this imports a second copy of TBL's modules with the
    environment set. The registry and modules that other tests share are
    restored afterwards.
    """
    import ess.livedata.config.instruments as instruments_package

    package = f'{instruments_package.__name__}.tbl'
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(RATE_ENV_VAR, '1')
        mp.setenv(REFERENCE_ENV_VAR, _ONE_HZ_REFERENCE)
        mp.setattr(instrument_registry, 'data', {})
        mp.delattr(instruments_package, 'tbl', raising=False)
        for name in [m for m in sys.modules if m.startswith(package)]:
            mp.delitem(sys.modules, name)
        get_config('tbl')
        instrument = instrument_registry['tbl']
        instrument.load_factories()
    assert instrument.source_pulses.ticks_per_pulse == _ONE_HZ_TICKS_PER_PULSE
    return instrument


def _reference_ns() -> int:
    return int(sc.datetime(_ONE_HZ_REFERENCE, unit='ns').value.astype('int64'))


def _scenario_b_batch(
    instrument: Instrument,
    stream: StreamId,
    *,
    toa_ns: np.ndarray,
    pixel_id: np.ndarray | None = None,
) -> sc.DataArray:
    """Events arriving ``toa_ns`` after one beam pulse, through the preprocessor.

    Labelled as at a 1 Hz source whose ETZ marks every 14 Hz tick: one message
    per tick, carrying the events that arrive during it with event time offsets
    relative to the tick, as the EFU sends them. The preprocessor is the one the
    service builds.
    """
    factory = (
        DetectorPreprocessorFactory(instrument=instrument)
        if stream.kind == StreamKind.DETECTOR_EVENTS
        else ReductionPreprocessorFactory(instrument=instrument)
    )
    preprocessor = factory.make_preprocessor(stream)
    tick = (toa_ns // _TICK_NS).astype(int)
    for k in range(_ONE_HZ_TICKS_PER_PULSE):
        selected = tick == k
        offset = np.round(toa_ns[selected] - k * _TICK_NS).astype('int64')
        events = (
            MonitorEvents(time_of_arrival=offset, unit='ns')
            if pixel_id is None
            else DetectorEvents(
                pixel_id=pixel_id[selected], time_of_arrival=offset, unit='ns'
            )
        )
        preprocessor.add(
            Timestamp.from_ns(_reference_ns() + round(k * _TICK_NS)), events
        )
    return preprocessor.get()


def _assert_counts_after_first_tick(
    histogram: sc.DataArray, toa_ns: np.ndarray
) -> None:
    """The histogram spans the second after the pulse and has every event that
    arrived after the first tick, in the bins that start after it."""
    edges = histogram.coords['time_of_arrival'].to(unit='ns', dtype='float64')
    assert edges[-1].value >= 1e9
    first = int(np.argmax(edges.values >= _TICK_NS))
    late = histogram['time_of_arrival', first:].sum().value
    assert late > 0
    assert late == np.count_nonzero(toa_ns >= edges.values[first])


def _parked_tables(
    instrument: Instrument, max_wavelength: float | None = None
) -> dict[str, sc.DataArray]:
    parked = dict.fromkeys(instrument.choppers, 0.0)
    params = None
    if max_wavelength is not None:
        params = _params_model(instrument, 'wavelength_lut')(
            source_wavelength_range=SourceWavelengthRange(stop=max_wavelength)
        )
    return _ingest(
        instrument,
        _run_lut_job(instrument, delays={}, speeds=parked, params=params),
    )


@pytest.fixture(scope='module')
def tbl_1hz_tables(tbl_1hz: Instrument) -> dict[str, sc.DataArray]:
    return _parked_tables(tbl_1hz)


@pytest.fixture(scope='module')
def tbl_1hz_tables_40_angstrom(tbl_1hz: Instrument) -> dict[str, sc.DataArray]:
    return _parked_tables(tbl_1hz, max_wavelength=40.0)


#: Distance readback of every TBL detector, along the beam from the sample.
_Z_DISTANCE_M = 1.0
#: Flight path of every he3_bank_0 pixel at ``_Z_DISTANCE_M``, within 2 cm.
_HE3_LTOTAL_M = 16.007


def _arrival_ns(wavelengths: np.ndarray) -> np.ndarray:
    """Arrival time after the pulse at he3_bank_0, for emission at 2.5 ms."""
    return 2.5e6 + _HE3_LTOTAL_M * wavelengths / 3956.034 * 1e9


def _he3_wavelength_spectrum(
    instrument: Instrument,
    table: sc.DataArray,
    *,
    toa_ns: np.ndarray,
    edges: WavelengthEdges,
) -> tuple[int, sc.DataArray]:
    """Events of he3_bank_0 arriving at ``toa_ns`` that get a wavelength, and
    their wavelength spectrum."""
    view, source_name = 'he3_detector_view', 'he3_bank_0'
    detector_number = instrument.get_detector_number(source_name).values.ravel()
    events = _scenario_b_batch(
        instrument,
        StreamId(kind=StreamKind.DETECTOR_EVENTS, name=source_name),
        toa_ns=toa_ns,
        pixel_id=np.resize(detector_number, len(toa_ns)).astype('int32'),
    )
    params = _params_model(instrument, view)(
        coordinate_mode=CoordinateModeSettings(mode='wavelength'),
        wavelength_edges=edges,
    )
    job = _create_job(instrument, view, source_name, params)
    reply, result = job.process(
        JobData(
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1),
            primary_data={source_name: events},
            aux_data={
                **instrument.bound_context_defaults(
                    _spec_id(instrument, view), source_name
                ),
                DETECTOR_STREAM: table,
                f'{source_name}/z_distance': _nxlog(_Z_DISTANCE_M, 'm'),
            },
        ),
        finalize=True,
    )
    assert not reply.has_error, reply.error_message
    assert result.error_message is None, result.error_message
    spectrum = result.data['spectrum_view']
    return (
        result.data['counts_total_cumulative'].value,
        spectrum.sum([dim for dim in spectrum.dims if dim != 'wavelength']),
    )


class TestTblAtReducedSourceRate:
    """Choppers parked, source at 1 Hz, ETZ on every 14 Hz tick (#1352)."""

    #: Arrival times spread over the whole second after the pulse.
    TOA_NS = np.linspace(1e6, 999e6, 400)

    @pytest.mark.parametrize(
        ('view', 'source_name', 'spectra'),
        [
            (
                'he3_detector_view',
                'he3_bank_0',
                ['spectrum_view', 'roi_spectra_cumulative'],
            ),
            ('multiblade_detector_view', 'multiblade', ['spectrum_view']),
            ('ngem_detector_view', 'ngem', ['roi_spectra_cumulative']),
        ],
    )
    def test_toa_view_covers_the_full_source_period(
        self, tbl_1hz: Instrument, view: str, source_name: str, spectra: list[str]
    ) -> None:
        params = _params_model(tbl_1hz, view)()
        assert params.coordinate_mode.mode == 'toa'
        assert params.toa_edges.get_edges()[-1].value == 1000.0
        detector_number = tbl_1hz.get_detector_number(source_name).values.ravel()
        pixel_id = np.resize(detector_number, len(self.TOA_NS)).astype('int32')
        events = _scenario_b_batch(
            tbl_1hz,
            StreamId(kind=StreamKind.DETECTOR_EVENTS, name=source_name),
            toa_ns=self.TOA_NS,
            pixel_id=pixel_id,
        )

        job = _create_job(tbl_1hz, view, source_name, params)
        context = tbl_1hz.bound_context_defaults(_spec_id(tbl_1hz, view), source_name)
        context[f'{source_name}/z_distance'] = _nxlog(_Z_DISTANCE_M, 'm')
        # One rectangle around the whole image, for views that have ROIs.
        for stream in context:
            if stream.endswith('/roi_rectangle'):
                context[stream] = ROI.to_concatenated_data_array(
                    {
                        0: RectangleROI(
                            x=Interval(min=0, max=1e6, unit=None),
                            y=Interval(min=0, max=1e6, unit=None),
                        )
                    }
                )
        reply, result = job.process(
            JobData(
                start_time=Timestamp.from_ns(0),
                end_time=Timestamp.from_ns(1),
                primary_data={source_name: events},
                aux_data=context,
            ),
            finalize=True,
        )

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        # The NICOS total counts every event, not only those of the beam tick.
        assert result.data['counts_total_cumulative'].value == len(self.TOA_NS)
        for name in spectra:
            _assert_counts_after_first_tick(result.data[name], self.TOA_NS)

    def test_toa_monitor_covers_the_full_source_period(
        self, tbl_1hz: Instrument
    ) -> None:
        events = _scenario_b_batch(
            tbl_1hz,
            StreamId(kind=StreamKind.MONITOR_EVENTS, name='beam_monitor_1'),
            toa_ns=self.TOA_NS,
        )
        job = _create_job(tbl_1hz, 'monitor_histogram', 'beam_monitor_1')
        reply, result = job.process(
            JobData(
                start_time=Timestamp.from_ns(0),
                end_time=Timestamp.from_ns(1),
                primary_data={'beam_monitor_1': events},
                aux_data={},
            ),
            finalize=True,
        )

        assert not reply.has_error, reply.error_message
        assert result.error_message is None, result.error_message
        cumulative = result.data['cumulative']
        assert cumulative.sum().value == len(self.TOA_NS)
        _assert_counts_after_first_tick(cumulative, self.TOA_NS)

    def test_lookup_table_spans_one_source_period(
        self, tbl_1hz_tables: dict[str, sc.DataArray]
    ) -> None:
        for table in tbl_1hz_tables.values():
            period = table.coords['pulse_period'].to(unit='s')
            assert sc.allclose(period, sc.scalar(1.0, unit='s'))
            assert int(table.coords['pulse_stride'].value) == 1

    def test_wavelength_view_converts_events_after_the_beam_pulse(
        self, tbl_1hz: Instrument, tbl_1hz_tables: dict[str, sc.DataArray]
    ) -> None:
        """Neutrons of known wavelength convert to it. Neutrons arriving in the
        ticks after the beam tick have too long a flight time for any wavelength
        the source emits, so they are dropped. Read relative to their own tick,
        they would pass for fast neutrons."""
        wavelengths = np.repeat([2.5, 5.5, 9.5, 13.5], 10)
        late_ns = np.arange(1, _ONE_HZ_TICKS_PER_PULSE) * _TICK_NS + 20e6
        total, spectrum = _he3_wavelength_spectrum(
            tbl_1hz,
            tbl_1hz_tables[DETECTOR_STREAM],
            toa_ns=np.concatenate([_arrival_ns(wavelengths), late_ns]),
            edges=WavelengthEdges(start=1.0, stop=15.0, num_bins=14),
        )
        assert total == len(wavelengths)
        expected = np.histogram(wavelengths, bins=np.arange(1.0, 16.0))[0]
        np.testing.assert_array_equal(spectrum.values, expected)

    @pytest.mark.parametrize(
        ('tables', 'expected'),
        [
            ('tbl_1hz_tables', [0, 0, 0]),
            ('tbl_1hz_tables_40_angstrom', [10, 10, 10]),
        ],
    )
    def test_slow_neutrons_get_a_wavelength_only_below_the_maximum(
        self,
        tbl_1hz: Instrument,
        tables: str,
        expected: list[int],
        request: pytest.FixtureRequest,
    ) -> None:
        """Neutrons of 20-35 Å arrive in the tick after the beam tick. The
        default table ends at 15 Å, so they get no wavelength."""
        wavelengths = np.repeat([22.5, 27.5, 32.5], 10)
        total, spectrum = _he3_wavelength_spectrum(
            tbl_1hz,
            request.getfixturevalue(tables)[DETECTOR_STREAM],
            toa_ns=_arrival_ns(wavelengths),
            edges=WavelengthEdges(start=20.0, stop=35.0, num_bins=3),
        )
        assert total == sum(expected)
        np.testing.assert_array_equal(spectrum.values, expected)
