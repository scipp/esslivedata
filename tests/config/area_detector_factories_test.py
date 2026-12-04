# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for area detector (camera) view factories."""

from types import ModuleType

import pytest
import scipp as sc

from ess.livedata.config.instruments import odin, tbl
from ess.livedata.core.timestamp import Timestamp


@pytest.fixture(scope="module", params=[odin, tbl], ids=['odin', 'tbl'])
def instrument_package(request: pytest.FixtureRequest) -> ModuleType:
    package = request.param
    package.factories.setup_factories(package.specs.instrument)
    return package


def test_orca_view_processes_a_frame(instrument_package: ModuleType) -> None:
    """The ORCA view must survive a frame, not just construction.

    A transform that does not match the view's call convention raises inside
    ``Job.add``, which turns the traceback into a job error message rather than
    a crash, leaving the view dead while still paying the full ingestion cost.
    """
    specs = instrument_package.specs
    registration = specs.instrument.workflow_factory.registration(
        specs.orca_view_handle.workflow_id
    )
    workflow = registration.factory(source_name='orca')
    frame = sc.DataArray(sc.ones(dims=['dim_0', 'dim_1'], shape=[2048, 2048]))

    workflow.accumulate(
        {'orca': frame},
        start_time=Timestamp.from_ns(1000),
        end_time=Timestamp.from_ns(2000),
    )
    result = workflow.finalize()

    assert result['cumulative'].shape == (512, 512)
    assert result['current'].shape == (512, 512)
