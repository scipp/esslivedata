# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Which ticks of the 14 Hz ESS timing system carry a source pulse.

At a reduced source rate (e.g. 1 Hz or 7 Hz during commissioning),
``event_time_zero`` (ETZ) may still mark every 14 Hz tick while only every
``stride``-th tick carries a beam pulse. Set per deployment, for every backend
service, fake producer and the dashboard alike, with two environment variables::

    LIVEDATA_SOURCE_PULSE_STRIDE=14                         # 1 Hz source
    LIVEDATA_SOURCE_PULSE_REFERENCE=2026-11-30T08:00:00.0   # ETZ of one beam pulse, UTC

Leaving both unset is a 14 Hz source, which changes nothing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import scipp as sc

if TYPE_CHECKING:
    from ess.reduce.nexus.types import SourcePulsePattern

STRIDE_ENV_VAR = 'LIVEDATA_SOURCE_PULSE_STRIDE'
REFERENCE_ENV_VAR = 'LIVEDATA_SOURCE_PULSE_REFERENCE'

TICK_FREQUENCY = sc.scalar(14.0, unit='Hz')
"""Frequency of the timing-system ticks that ETZ marks."""


@dataclass(frozen=True, kw_only=True)
class SourcePulses:
    """Which 14 Hz ticks carry a source pulse, i.e., the source pulse pattern.

    The same two numbers as :class:`ess.reduce.nexus.types.SourcePulsePattern`,
    which consumers build from these. Spec registration needs the period, and
    must not import ``ess.reduce``, which is too slow for that.

    Parameters
    ----------
    stride:
        Number of 14 Hz ticks per source pulse, i.e., ``14 Hz / source rate``.
    reference:
        ETZ of any one source pulse, as a datetime64 scalar. Required if
        ``stride > 1``.
    """

    stride: int = 1
    reference: sc.Variable | None = None

    def __post_init__(self) -> None:
        if isinstance(self.stride, bool) or not isinstance(self.stride, int):
            raise TypeError(f"stride must be an integer, got {self.stride!r}.")
        if self.stride < 1:
            raise ValueError(f"stride must be at least 1, got {self.stride}.")
        if self.stride > 1 and self.reference is None:
            raise ValueError("A reference is required if stride > 1.")
        if self.reference is not None and (
            self.reference.dtype != sc.DType.datetime64 or self.reference.ndim != 0
        ):
            raise ValueError(
                f"reference must be a datetime64 scalar, got {self.reference!r}."
            )

    @property
    def period(self) -> sc.Variable:
        """Time between consecutive source pulses."""
        return (self.stride / TICK_FREQUENCY).to(unit='s')

    def to_pattern(self) -> SourcePulsePattern:
        """The same pattern as essreduce's :class:`SourcePulsePattern`."""
        from ess.reduce.nexus.types import SourcePulsePattern

        return SourcePulsePattern(stride=self.stride, reference=self.reference)

    @classmethod
    def from_env(cls) -> SourcePulses:
        """Read the pattern from the environment, see the module docstring.

        Raises if the variables are malformed or inconsistent, so that a
        misconfigured deployment fails at startup.
        """
        stride = os.environ.get(STRIDE_ENV_VAR, '').strip() or '1'
        reference = os.environ.get(REFERENCE_ENV_VAR, '').strip() or None
        try:
            return cls(
                stride=int(stride),
                reference=None
                if reference is None
                else sc.datetime(reference, unit='ns'),
            )
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid source pulse pattern {STRIDE_ENV_VAR}={stride!r}, "
                f"{REFERENCE_ENV_VAR}={reference!r}: {e}"
            ) from e
