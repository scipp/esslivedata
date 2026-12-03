# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Which ticks of the 14 Hz ESS timing system carry a source pulse.

At a reduced source rate (e.g. 1 Hz or 7 Hz during commissioning),
``event_time_zero`` (ETZ) may still mark every 14 Hz tick while only every
``14 Hz / rate``-th tick carries a beam pulse. Set per deployment, for every backend
service, fake producer and the dashboard alike, with two environment variables::

    LIVEDATA_SOURCE_RATE=1                                  # in Hz
    LIVEDATA_SOURCE_PULSE_REFERENCE=2026-11-30T08:00:00.0   # ETZ of one beam pulse, UTC

Leaving both unset is a 14 Hz source, which changes nothing.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import scipp as sc

if TYPE_CHECKING:
    from ess.reduce.nexus.types import SourcePulsePattern

RATE_ENV_VAR = 'LIVEDATA_SOURCE_RATE'
REFERENCE_ENV_VAR = 'LIVEDATA_SOURCE_PULSE_REFERENCE'

TICK_FREQUENCY = sc.scalar(14.0, unit='Hz')
"""Frequency of the timing-system ticks that ETZ marks."""


@dataclass(frozen=True, kw_only=True)
class SourcePulses:
    """Which 14 Hz ticks carry a source pulse, i.e., the source pulse pattern.

    The same fields and checks as :class:`ess.reduce.nexus.types.SourcePulsePattern`,
    which consumers build from these. Spec registration needs the period, and
    must not import ``ess.reduce``, which is too slow for that.

    Parameters
    ----------
    rate:
        Source pulse rate. Must be 14 Hz divided by a whole number.
    reference:
        ETZ of any one source pulse, as a datetime64 scalar. Required if the rate
        is below 14 Hz.
    """

    rate: sc.Variable = field(default_factory=TICK_FREQUENCY.copy)
    reference: sc.Variable | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rate, sc.Variable) or self.rate.ndim != 0:
            raise TypeError(f"rate must be a scalar variable, got {self.rate!r}.")
        ratio = (TICK_FREQUENCY / self.rate).to(unit='').value
        if not (
            math.isfinite(ratio)
            and ratio > 0.5
            and abs(ratio - round(ratio)) <= 1e-6 * ratio
        ):
            raise ValueError(
                "rate must be 14 Hz divided by a whole number, e.g., 7 Hz or 1 Hz, "
                f"got {self.rate.value} {self.rate.unit}."
            )
        if self.reference is None:
            if self.ticks_per_pulse > 1:
                raise ValueError("A reference is required if the rate is below 14 Hz.")
        elif self.reference.dtype != sc.DType.datetime64 or self.reference.ndim != 0:
            raise ValueError(
                f"reference must be a datetime64 scalar, got {self.reference!r}."
            )

    @property
    def ticks_per_pulse(self) -> int:
        """Number of 14 Hz ticks per source pulse, i.e., ``14 Hz / rate``."""
        return round((TICK_FREQUENCY / self.rate).to(unit='').value)

    @property
    def period(self) -> sc.Variable:
        """Time between consecutive source pulses."""
        return (self.ticks_per_pulse / TICK_FREQUENCY).to(unit='s')

    def to_pattern(self) -> SourcePulsePattern:
        """The same pattern as essreduce's :class:`SourcePulsePattern`."""
        from ess.reduce.nexus.types import SourcePulsePattern

        return SourcePulsePattern(rate=self.rate, reference=self.reference)

    @classmethod
    def from_env(cls) -> SourcePulses:
        """Read the pattern from the environment, see the module docstring.

        Raises if the variables are malformed or inconsistent, so that a
        misconfigured deployment fails at startup.
        """
        rate = os.environ.get(RATE_ENV_VAR, '').strip() or '14'
        reference = os.environ.get(REFERENCE_ENV_VAR, '').strip() or None
        try:
            return cls(
                rate=sc.scalar(float(rate), unit='Hz'),
                reference=None
                if reference is None
                else sc.datetime(reference, unit='ns'),
            )
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid source pulse pattern {RATE_ENV_VAR}={rate!r}, "
                f"{REFERENCE_ENV_VAR}={reference!r}: {e}"
            ) from e
