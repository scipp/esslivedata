# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from structlog.testing import capture_logs

from ess.livedata.config.source_pulses import (
    EVIDENCE_SPACINGS,
    RATE_ENV_VAR,
    REFERENCE_ENV_VAR,
    TICK_NS,
    SourcePulses,
    SourcePulseTracker,
    resolve_toa_edges,
    stamped_source_pulses,
)

N = EVIDENCE_SPACINGS


def _one_hz(reference: sc.Variable) -> SourcePulses:
    return SourcePulses(rate=sc.scalar(1.0, unit='Hz'), reference=reference)


def test_unset_environment_is_no_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RATE_ENV_VAR, raising=False)
    monkeypatch.delenv(REFERENCE_ENV_VAR, raising=False)

    assert SourcePulses.from_env() is None


def test_reads_rate_and_reference_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RATE_ENV_VAR, '1')
    monkeypatch.setenv(REFERENCE_ENV_VAR, '2026-11-30T08:00:00.5')

    source_pulses = SourcePulses.from_env()

    assert source_pulses.ticks_per_pulse == 14
    assert sc.identical(
        source_pulses.reference, sc.datetime('2026-11-30T08:00:00.5', unit='ns')
    )
    assert sc.allclose(source_pulses.period, sc.scalar(1.0, unit='s'))


@pytest.mark.parametrize('rate_hz', [14 / 3, 2.0, 0.5, 28.0])
def test_rate_other_than_14_7_or_1_hz_is_rejected(rate_hz: float) -> None:
    with pytest.raises(ValueError, match='14 Hz, 7 Hz or 1 Hz'):
        SourcePulses(
            rate=sc.scalar(rate_hz, unit='Hz'),
            reference=sc.datetime('2026-11-30T08:00:00', unit='ns'),
        )


@pytest.mark.parametrize(
    ('rate', 'reference'),
    [
        ('1', ''),
        ('0', '2026-11-30T08:00:00'),
        ('5', '2026-11-30T08:00:00'),
        ('28', '2026-11-30T08:00:00'),
        ('fast', '2026-11-30T08:00:00'),
        ('1', 'yesterday'),
    ],
)
def test_malformed_environment_fails(
    monkeypatch: pytest.MonkeyPatch, rate: str, reference: str
) -> None:
    monkeypatch.setenv(RATE_ENV_VAR, rate)
    monkeypatch.setenv(REFERENCE_ENV_VAR, reference)

    with pytest.raises(ValueError, match=RATE_ENV_VAR):
        SourcePulses.from_env()


def test_reference_must_be_a_datetime() -> None:
    with pytest.raises(ValueError, match='datetime64'):
        _one_hz(sc.scalar(0, unit='ns'))


def test_pattern_matches_essreduce() -> None:
    source_pulses = SourcePulses(
        rate=sc.scalar(7.0, unit='Hz'),
        reference=sc.datetime('2026-11-30T08:00:00', unit='ns'),
    )

    pattern = source_pulses.to_pattern()

    assert pattern.ticks_per_pulse == source_pulses.ticks_per_pulse
    assert sc.identical(pattern.period, source_pulses.period)
    assert sc.identical(pattern.reference, source_pulses.reference)


T0 = 1_764_489_600_000_000_000  # 2025-11-30T08:00:00, a whole second


def _ticks(*spacings: int) -> list[int]:
    """Timestamps of updates ``spacings`` ticks apart, starting at a beam tick."""
    return [T0 + round(t * TICK_NS) + 11 for t in np.cumsum([0, *spacings])]


def _ticks_per_pulse(times: list[int]) -> list[int]:
    """Ticks per pulse of a tracker after each update, once it has N spacings."""
    tracker = SourcePulseTracker()
    result = []
    for n, t in enumerate(times):
        tracker.add_update(t)
        if n >= N:
            result.append(tracker.current.ticks_per_pulse)
    return result


def _events() -> sc.DataArray:
    """Event data of two pixels, without the coords of a pattern."""
    table = sc.DataArray(sc.ones(dims=['event'], shape=[4], unit='counts'))
    begin = sc.array(dims=['detector_number'], values=[0, 2], unit=None)
    return sc.DataArray(sc.bins(begin=begin, dim='event', data=table))


class TestResolveToaEdges:
    EDGES = sc.linspace('time_of_arrival', 0.0, 1.0, num=3)

    def test_source_periods_scale_with_the_period_of_the_events(self) -> None:
        pulses = _one_hz(sc.datetime('2026-01-01T00:00:00', unit='ns'))

        edges = resolve_toa_edges(self.EDGES, _events().assign_coords(pulses.coords))

        expected = sc.linspace('time_of_arrival', 0.0, 1000.0, num=3, unit='ms')
        assert sc.allclose(edges, expected)

    def test_events_without_period_raise(self) -> None:
        with pytest.raises(KeyError, match='source_period'):
            resolve_toa_edges(self.EDGES, _events())

    def test_histograms_get_one_tick(self) -> None:
        edges = resolve_toa_edges(self.EDGES, sc.DataArray(sc.scalar(1.0)))

        assert sc.allclose(edges[-1], sc.scalar(1000 / 14, unit='ms'))

    def test_edges_in_a_unit_of_time_are_kept(self) -> None:
        edges = sc.linspace('time_of_arrival', 0.0, 10.0, num=3, unit='us')
        data = _events().assign_coords(SourcePulses().coords)

        assert resolve_toa_edges(edges, data) is edges


class TestStampedSourcePulses:
    def test_period_and_reference_of_the_event_data(self) -> None:
        reference = sc.datetime('2026-01-01T00:00:00', unit='ns')
        events = _events().assign_coords(_one_hz(reference).coords)

        pulses = stamped_source_pulses({'log': sc.scalar(1.0), 'detector': events})

        assert pulses == (1.0, reference.value.astype('int64'))

    def test_differs_between_patterns_on_other_ticks(self) -> None:
        reference = sc.datetime('2026-01-01T00:00:00', unit='ns')
        shifted = reference + sc.scalar(round(TICK_NS), unit='ns')

        patterns = [SourcePulses(), _one_hz(reference), _one_hz(shifted)]
        stamped = {
            stamped_source_pulses({'detector': _events().assign_coords(p.coords)})
            for p in patterns
        }

        assert len(stamped) == 3

    def test_none_without_event_data(self) -> None:
        assert stamped_source_pulses({'log': sc.scalar(1.0), 'other': None}) is None


class TestSourcePulseTracker:
    def test_14_hz_before_any_update(self) -> None:
        assert SourcePulseTracker().current == SourcePulses()

    def test_14_hz_until_enough_spacings(self) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N)
        for t in times[:-1]:
            tracker.add_update(t)
        assert tracker.current.ticks_per_pulse == 1

        tracker.add_update(times[-1])
        assert tracker.current.ticks_per_pulse == 14

    def test_rate_change_takes_effect_once_all_spacings_agree(self) -> None:
        times = _ticks(*[1] * N, *[14] * N, 1, 1)

        assert _ticks_per_pulse(times) == [1] * N + [14, 1, 1]

    def test_change_to_a_multiple_of_the_ticks_per_pulse(self) -> None:
        # 7 Hz -> 1 Hz: spacings of 14 ticks are multiples of 2 ticks. Once half of
        # the spacings are 14, there is no majority for 2 and the tracker falls
        # back to 14 Hz until 1 Hz is established.
        times = _ticks(*[2] * N, *[14] * N)
        held = N - N // 2

        assert _ticks_per_pulse(times) == [2] * held + [1] * (N - held) + [14]

    def test_missed_pulses_keep_the_pattern(self) -> None:
        times = _ticks(*[14] * N, 28, 14, 42)

        assert _ticks_per_pulse(times) == [14] * 4

    def test_silence_holds_the_pattern(self) -> None:
        # Beam off for ten minutes, back on the same ticks.
        assert _ticks_per_pulse(_ticks(*[14] * N, 14 * 600)) == [14, 14]

    def test_follows_the_stream(self) -> None:
        tracker = SourcePulseTracker()

        with capture_logs() as logs:
            for t in _ticks(*[14] * N):
                tracker.add_update(t)

        assert tracker.current.ticks_per_pulse == 14
        changes = [e for e in logs if e['event'] == 'source_pulses_changed']
        assert [(e['rate_hz'], e['reason']) for e in changes] == [(1.0, 'consistent')]

    def test_keeps_its_reference_while_the_pulses_stay_on_the_same_ticks(
        self,
    ) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N, 28, 14)
        for t in times[: N + 1]:
            tracker.add_update(t)
        established = tracker.current

        for t in times[N + 1 :]:
            tracker.add_update(t)

        assert tracker.current is established

    def test_phase_change_replaces_the_pattern(self) -> None:
        tracker = SourcePulseTracker()
        for t in _ticks(*[14] * N, 17, *[14] * N):
            tracker.add_update(t)

        before = _one_hz(sc.datetime(_ticks(*[14] * N)[-1], unit='ns'))
        assert tracker.current.ticks_per_pulse == 14
        assert not tracker.current.equivalent(before)

    def test_ignores_repeated_and_out_of_order_updates(self) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N)
        for t in [times[0], times[1], times[1], times[0], *times[2:]]:
            tracker.add_update(t)

        assert tracker.current.ticks_per_pulse == 14

    def test_contradiction_falls_back_to_14_hz_with_a_warning(self) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N)
        for t in times:
            tracker.add_update(t)

        with capture_logs() as logs:
            tracker.add_update(times[-1] + round(TICK_NS / 3))

        assert tracker.current.ticks_per_pulse == 1
        assert [(e['event'], e['log_level']) for e in logs] == [
            ('source_pulses_unclear', 'warning'),
            ('source_pulses_changed', 'info'),
        ]
        assert logs[1]['reason'] == 'off_grid'

    def test_warns_once_about_silence_and_holds_the_pattern(self) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N)
        for t in times:
            tracker.add_update(t)

        with capture_logs() as logs:
            for seconds in (30, 61, 62, 120):
                tracker.observe_data_time(times[-1] + seconds * 1_000_000_000)

        assert [e['event'] for e in logs] == ['source_pulses_stream_silent']
        assert tracker.current.ticks_per_pulse == 14

    def test_silence_warning_is_rearmed_by_an_update(self) -> None:
        tracker = SourcePulseTracker()
        times = _ticks(*[14] * N, 14 * 100)
        for t in times[:-1]:
            tracker.add_update(t)
        tracker.observe_data_time(times[-2] + 61_000_000_000)

        tracker.add_update(times[-1])
        with capture_logs() as logs:
            tracker.observe_data_time(times[-1] + 61_000_000_000)

        assert [e['event'] for e in logs] == ['source_pulses_stream_silent']

    def test_no_silence_warning_if_the_stream_was_never_seen(self) -> None:
        tracker = SourcePulseTracker()

        with capture_logs() as logs:
            tracker.observe_data_time(T0)

        assert logs == []

    @pytest.mark.parametrize('ticks', [3, 28, 42])
    def test_regular_pulses_at_an_unsupported_rate_are_14_hz_with_a_warning(
        self, ticks: int
    ) -> None:
        tracker = SourcePulseTracker()

        with capture_logs() as logs:
            for t in _ticks(*[ticks] * (N + 3)):
                tracker.add_update(t)

        assert tracker.current.ticks_per_pulse == 1
        assert [e['event'] for e in logs] == ['source_pulses_unsupported_rate']
        assert logs[0]['rate_hz'] == pytest.approx(14 / ticks)

    def test_leaves_an_unsupported_rate_for_a_supported_one(self) -> None:
        tracker = SourcePulseTracker()

        for t in _ticks(*[3] * N, *[14] * N):
            tracker.add_update(t)

        assert tracker.current.ticks_per_pulse == 14

    def test_override_ignores_the_stream(self) -> None:
        override = SourcePulses(
            rate=sc.scalar(7.0, unit='Hz'), reference=sc.datetime(T0, unit='ns')
        )
        tracker = SourcePulseTracker(override)

        for t in _ticks(*[14] * N):
            tracker.add_update(t)

        assert tracker.current is override


def test_equivalent_patterns_put_pulses_on_the_same_ticks() -> None:
    reference = sc.datetime(T0, unit='ns')
    one_second = sc.scalar(1_000_000_000, unit='ns')
    a = _one_hz(reference)

    assert a.equivalent(_one_hz(reference + 3 * one_second))
    assert not a.equivalent(_one_hz(reference + sc.scalar(round(TICK_NS), unit='ns')))
    assert not a.equivalent(
        SourcePulses(rate=sc.scalar(7.0, unit='Hz'), reference=reference)
    )
    assert SourcePulses().equivalent(
        SourcePulses(rate=sc.scalar(14.0, unit='Hz'), reference=reference)
    )
