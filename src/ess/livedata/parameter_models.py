# SPDX-FileCopyrightText: 2025 Scipp contributors (https://github.com/scipp)
# SPDX-License-Identifier: BSD-3-Clause
"""
Models for data reduction workflow inputs.

These models are used to define inputs to Sciline workflows. The allow for auto-creating
user interfaces for configuring workflows as well as validation of the inputs on the
frontend.
"""

import json
import math
from abc import ABC
from enum import StrEnum
from pathlib import Path
from typing import Any

import scipp as sc
from pydantic import (
    BaseModel,
    Field,
    create_model,
    field_validator,
    model_validator,
)


def parse_number_list(value: str) -> list[float]:
    """Parse a comma-separated string of numbers into floats.

    A blank (or whitespace-only) string yields an empty list. Raises
    ``ValueError`` if any entry is not a number, so it can directly back a
    pydantic ``field_validator`` for free-text numeric-list inputs — the
    parameter widget has no native list input, so such lists are entered as
    text.

    Example: ``"6.2, 9.8, 13"`` -> ``[6.2, 9.8, 13.0]``.
    """
    value = value.strip()
    if not value:
        return []
    try:
        parsed = json.loads(f"[{value}]")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid number list: {e}") from e
    if any(isinstance(x, bool) or not isinstance(x, int | float) for x in parsed):
        raise ValueError("All entries must be numbers")
    return [float(x) for x in parsed]


class RangeModel(BaseModel, ABC):
    """Base model for range with common fields and validation."""

    start: float = Field(default=0.0, description="Start of the range.")
    stop: float = Field(default=10.0, description="Stop of the range.")

    @field_validator('stop')
    @classmethod
    def stop_must_be_greater_than_start(cls, v, info):
        start = info.data.get('start')
        if start is not None and v <= start:
            raise ValueError('stop must be greater than start')
        return v

    def get_start(self) -> sc.Variable:
        """Get the start of the range as a scipp variable."""
        return sc.scalar(self.start, unit=self.unit.value)

    def get_stop(self) -> sc.Variable:
        """Get the stop of the range as a scipp variable."""
        return sc.scalar(self.stop, unit=self.unit.value)


class Scale(StrEnum):
    """Allowed scales for data reduction."""

    LINEAR = 'linear'
    LOG = 'log'


class EdgesModel(BaseModel, ABC):
    """Base model for edges with common fields and validation."""

    start: float = Field(default=1.0, description="Start of the edges.")
    stop: float = Field(default=10.0, description="Stop of the edges.")
    num_bins: int = Field(default=100, ge=1, le=10000, description="Number of bins.")
    scale: Scale = Field(
        default=Scale.LINEAR,
        description="Scale of the edges, either 'linear' or 'log'.",
    )

    @field_validator('stop')
    @classmethod
    def stop_must_be_greater_than_start(cls, v, info):
        start = info.data.get('start')
        if start is not None and v <= start:
            raise ValueError('stop must be greater than start')
        return v

    @model_validator(mode='after')
    def start_must_be_positive_if_log(self):
        if self.scale == Scale.LOG and self.start <= 0:
            raise ValueError("start must be positive when scale is 'log'")
        return self


class TimeUnit(StrEnum):
    """Allowed units for time."""

    NS = 'ns'
    US = 'us'
    MICROSECOND = 'μs'
    MS = 'ms'
    S = 's'


class WavelengthUnit(StrEnum):
    """Allowed units for wavelength."""

    ANGSTROM = 'Å'
    NANOMETER = 'nm'


class DspacingUnit(StrEnum):
    """Allowed units for d-spacing."""

    ANGSTROM = 'Å'
    NANOMETER = 'nm'


class LengthUnit(StrEnum):
    """Allowed units for length."""

    METER = 'm'
    CENTIMETER = 'cm'
    MILLIMETER = 'mm'


class AngleUnit(StrEnum):
    """Allowed units for angles."""

    DEGREE = 'deg'
    RADIAN = 'rad'


class QUnit(StrEnum):
    """Allowed units for Q."""

    INVERSE_ANGSTROM = '1/Å'
    INVERSE_NANOMETER = '1/nm'


class Angle(BaseModel):
    """Model for an angle value."""

    value: float = Field(default=0.0, description="Angle value.")
    unit: AngleUnit = Field(default=AngleUnit.DEGREE, description="Unit of the angle.")

    def get_value(self) -> sc.Variable:
        """Get the angle as a scipp scalar."""
        return sc.scalar(self.value, unit=self.unit.value)


class Filename(BaseModel):
    value: Path = Field(..., description="Path to the file.")


class WavelengthRange(RangeModel):
    """Model for wavelength range."""

    unit: WavelengthUnit = Field(
        default=WavelengthUnit.ANGSTROM, description="Unit of the wavelength range."
    )


class TOARange(RangeModel):
    """Time of arrival range filter settings."""

    enabled: bool = Field(default=False, description="Enable the range filter.")
    unit: TimeUnit = Field(
        default=TimeUnit.MICROSECOND, description="Unit of the interval bounds."
    )

    @property
    def range(self) -> tuple[sc.Variable, sc.Variable]:
        """Time of arrival range as a tuple of scipp scalars."""
        return (self.get_start(), self.get_stop())


class TOAEdges(EdgesModel):
    """Model for time of arrival edges."""

    unit: TimeUnit = Field(default=TimeUnit.MS, description="Unit of the edges.")

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='time_of_arrival', unit=self.unit.value)


def toa_edges_field(period: sc.Variable) -> Any:
    """Field of time-of-arrival histogram edges spanning one source pulse period.

    A single pulse period is the natural span for events measured relative to
    the source pulse. The upper edge is rounded *up* to 2 decimals in ms for a
    clean default: it must not fall below the true period, or events in the
    final sliver would be silently dropped.

    Parameters
    ----------
    period:
        Time between consecutive source pulses.
    """
    stop = math.ceil(period.to(unit='ms').value * 100) / 100
    rate = (1 / period).to(unit='Hz').value
    return Field(
        title="Time of Arrival Edges",
        description=(
            "Time of arrival (TOA) is the time elapsed since the most recent "
            "source pulse. These edges define the histogram bins in TOA mode. "
            f"The default range spans one pulse period of the source at {rate:.3g} "
            f"Hz (0 to {stop:g} ms); events outside the range are excluded from "
            "the histogram."
        ),
        default=TOAEdges(start=0.0, stop=stop, num_bins=100, unit=TimeUnit.MS),
    )


def with_toa_edges_period[M: BaseModel](
    params: type[M], period: sc.Variable
) -> type[M]:
    """Subclass of ``params`` whose ``toa_edges`` span one source pulse period.

    Parameters
    ----------
    params:
        Params model with a ``toa_edges`` field.
    period:
        Time between consecutive source pulses.
    """
    if 'toa_edges' not in params.model_fields:
        raise TypeError(f"{params.__name__} has no 'toa_edges' field.")
    return create_model(
        params.__name__,
        __base__=params,
        __module__=params.__module__,
        toa_edges=(TOAEdges, toa_edges_field(period)),
    )


class WavelengthEdges(EdgesModel):
    """Model for wavelength edges."""

    unit: WavelengthUnit = Field(
        default=WavelengthUnit.ANGSTROM, description="Unit of the edges."
    )

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='wavelength', unit=self.unit.value)


class WavelengthRangeFilter(RangeModel):
    """Wavelength range filter settings for detector view."""

    enabled: bool = Field(default=False, description="Enable the range filter.")
    unit: WavelengthUnit = Field(
        default=WavelengthUnit.ANGSTROM, description="Unit of the range bounds."
    )

    @property
    def range(self) -> tuple[sc.Variable, sc.Variable]:
        """Wavelength range as a tuple of scipp scalars."""
        return (self.get_start(), self.get_stop())


class DspacingEdges(EdgesModel):
    """Model for d-spacing edges."""

    unit: DspacingUnit = Field(
        default=DspacingUnit.ANGSTROM, description="Unit of the edges."
    )

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='dspacing', unit=self.unit.value)


class TwoTheta(EdgesModel):
    """Model for two-theta edges."""

    unit: AngleUnit = Field(default=AngleUnit.DEGREE, description="Unit of the edges.")

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='two_theta', unit=self.unit.value)


class ThetaEdges(EdgesModel):
    """Model for theta bin edges."""

    unit: AngleUnit = Field(
        default=AngleUnit.DEGREE, description="Unit of the theta bin edges."
    )

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='theta', unit=self.unit.value)


class QEdges(EdgesModel):
    """Model for Q edges."""

    unit: QUnit = Field(
        default=QUnit.INVERSE_ANGSTROM, description="Unit of the Q edges."
    )

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='Q', unit=self.unit.value)


class EnergyUnit(StrEnum):
    MILLI_EV = 'meV'
    MICRO_EV = 'μeV'


class EnergyEdges(EdgesModel):
    """Model for energy transfer edges."""

    unit: EnergyUnit = Field(
        default=EnergyUnit.MILLI_EV, description="Unit of the energy transfer edges."
    )

    def get_edges(self) -> sc.Variable:
        """Get the edges as a scipp variable."""
        return make_edges(model=self, dim='ΔE', unit=self.unit.value)


def make_edges(*, model: EdgesModel, dim: str, unit: str) -> sc.Variable:
    """Convert the edges to a scipp variable."""
    op = {Scale.LINEAR: sc.linspace, Scale.LOG: sc.geomspace}[model.scale]
    return op(
        dim=dim, start=model.start, stop=model.stop, num=model.num_bins + 1, unit=unit
    )
