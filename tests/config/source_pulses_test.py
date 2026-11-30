# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import pytest
import scipp as sc

from ess.livedata.config.source_pulses import (
    REFERENCE_ENV_VAR,
    STRIDE_ENV_VAR,
    SourcePulses,
)


def test_unset_environment_is_a_pulse_on_every_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(STRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(REFERENCE_ENV_VAR, raising=False)

    source_pulses = SourcePulses.from_env()

    assert source_pulses.stride == 1
    assert source_pulses.reference is None
    assert sc.allclose(source_pulses.period, sc.scalar(1 / 14, unit='s'))


def test_reads_stride_and_reference_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(STRIDE_ENV_VAR, '14')
    monkeypatch.setenv(REFERENCE_ENV_VAR, '2026-11-30T08:00:00.5')

    source_pulses = SourcePulses.from_env()

    assert source_pulses.stride == 14
    assert sc.identical(
        source_pulses.reference, sc.datetime('2026-11-30T08:00:00.5', unit='ns')
    )
    assert sc.allclose(source_pulses.period, sc.scalar(1.0, unit='s'))


@pytest.mark.parametrize(
    ('stride', 'reference'),
    [
        ('14', ''),
        ('0', '2026-11-30T08:00:00'),
        ('1.5', '2026-11-30T08:00:00'),
        ('14', 'yesterday'),
    ],
)
def test_malformed_environment_fails(
    monkeypatch: pytest.MonkeyPatch, stride: str, reference: str
) -> None:
    monkeypatch.setenv(STRIDE_ENV_VAR, stride)
    monkeypatch.setenv(REFERENCE_ENV_VAR, reference)

    with pytest.raises(ValueError, match=STRIDE_ENV_VAR):
        SourcePulses.from_env()


def test_reference_must_be_a_datetime() -> None:
    with pytest.raises(ValueError, match='datetime64'):
        SourcePulses(stride=14, reference=sc.scalar(0, unit='ns'))
