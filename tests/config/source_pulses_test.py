# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import pytest
import scipp as sc

from ess.livedata.config.source_pulses import (
    RATE_ENV_VAR,
    REFERENCE_ENV_VAR,
    SourcePulses,
)


def test_unset_environment_is_a_pulse_on_every_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RATE_ENV_VAR, raising=False)
    monkeypatch.delenv(REFERENCE_ENV_VAR, raising=False)

    source_pulses = SourcePulses.from_env()

    assert source_pulses.ticks_per_pulse == 1
    assert source_pulses.reference is None
    assert sc.allclose(source_pulses.period, sc.scalar(1 / 14, unit='s'))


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


def test_period_is_a_whole_number_of_ticks() -> None:
    source_pulses = SourcePulses(
        rate=sc.scalar(14 / 3, unit='Hz'),
        reference=sc.datetime('2026-11-30T08:00:00', unit='ns'),
    )

    assert source_pulses.ticks_per_pulse == 3
    assert sc.allclose(source_pulses.period, sc.scalar(3 / 14, unit='s'))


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
        SourcePulses(rate=sc.scalar(1.0, unit='Hz'), reference=sc.scalar(0, unit='ns'))


def test_pattern_matches_essreduce() -> None:
    source_pulses = SourcePulses(
        rate=sc.scalar(7.0, unit='Hz'),
        reference=sc.datetime('2026-11-30T08:00:00', unit='ns'),
    )

    pattern = source_pulses.to_pattern()

    assert pattern.ticks_per_pulse == source_pulses.ticks_per_pulse
    assert sc.identical(pattern.period, source_pulses.period)
    assert sc.identical(pattern.reference, source_pulses.reference)
