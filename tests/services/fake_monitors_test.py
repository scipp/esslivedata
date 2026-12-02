# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from ess.livedata.services.fake_monitors import FakeMonitorSource


def test_publishes_one_source_per_declared_monitor_by_default() -> None:
    # BIFROST declares five monitors; the elastic monitor is the fifth.
    source = FakeMonitorSource(instrument='bifrost', interval_ns=1)
    names = {msg.stream.name for msg in source.get_messages()}
    assert names == {f'monitor{i}' for i in range(1, 6)}


def test_explicit_count_overrides_declared_monitors() -> None:
    source = FakeMonitorSource(instrument='bifrost', interval_ns=1, num_monitors=2)
    names = {msg.stream.name for msg in source.get_messages()}
    assert names == {'monitor1', 'monitor2'}
