# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Instrument-level integration test for chopper wavelength-LUT workflows.

Exercises the full path the unit tests cannot, for every instrument that
declares ``choppers``: the spec-scope ``SpecHandle.add_context_binding``\\ s
(ADR 0003) auto-wired in ``Instrument.load_factories`` flow through
``JobFactory.create`` into the job's gating set and the workflow's
``set_context`` keys, against the real geometry artifact (which must carry the
``NXdisk_chopper`` groups with resolvable positions).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipp as sc

from ess.livedata.config.chopper import (
    delay_setpoint_stream,
    speed_setpoint_stream,
)
from ess.livedata.config.instrument import instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.workflows.wavelength_lut_workflow_specs import (
    CHOPPER_CASCADE_SOURCE,
    WAVELENGTH_BANDS_OUTPUT,
    CascadeBands,
    WavelengthLutParams,
)
from tests.helpers.lut_jobs import create_job, run_lut_job

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module', params=['loki', 'dream'])
def instrument(request):
    get_config(request.param)  # register instrument
    inst = instrument_registry[request.param]
    inst.load_factories()
    return inst


def _any_component_table(result) -> sc.DataArray:
    """Return one per-component lookup table from a job result.

    Which components have a table depends on what the instrument's geometry
    artifact can place, so the tests assert on the shape of a table rather than
    on a particular component having one.
    """
    tables = {
        name: value
        for name, value in result.data.items()
        if name != WAVELENGTH_BANDS_OUTPUT
    }
    assert tables, f'no per-component tables in result: {list(result.data)}'
    return next(iter(tables.values()))


def test_spec_scope_bindings_define_gating_set(instrument) -> None:
    job = create_job(instrument, 'wavelength_lut', CHOPPER_CASCADE_SOURCE)
    setpoints = {
        stream(chopper)
        for chopper in instrument.choppers
        for stream in (speed_setpoint_stream, delay_setpoint_stream)
    }
    timing = {instrument.source_pulse_stream}
    # Every binding gates (ADR 0002). The JobManager satisfies the timing stream
    # with its default, so only the chopper setpoints hold the job back.
    assert job.missing_context(set()) == setpoints | timing
    assert set(job.context_defaults) == timing


def test_chopper_lut_computes_from_context_and_trigger(instrument) -> None:
    params = WavelengthLutParams(cascade_bands=CascadeBands(distances='7.0, 12.0'))
    result = run_lut_job(instrument, delays={}, params=params)

    lut = _any_component_table(result)
    assert lut.dims == ('distance', 'event_time_offset')
    assert lut.unit == sc.units.angstrom
    # Not asserting finite wavelengths here: every chopper is fed the same
    # placeholder 14 Hz / zero delay, which blocks the beam a few metres past
    # the first chopper, so a table covering a real component's distance is
    # legitimately all-NaN. The cascade bands below carry the "wavelengths were
    # actually computed" assertion, evaluated at the chopper distances
    # themselves. Asserting finite values at detector distances would need a
    # physically meaningful chopper configuration.

    bands = result.data[WAVELENGTH_BANDS_OUTPUT]
    assert bands.dims == ('distance', 'event_time_offset')
    assert bands.unit == sc.units.angstrom
    assert np.isfinite(bands.values).any()
    distances = bands.coords['distance']
    # Source + one row per chopper + one row per configured cut distance.
    assert distances.sizes['distance'] == len(instrument.choppers) + 1 + 2
    # Rows are ordered by ascending distance.
    assert sc.allsorted(distances, 'distance')
