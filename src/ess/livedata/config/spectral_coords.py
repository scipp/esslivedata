# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Names of the spectral axes, of the outputs along them, and of range coords.

Monitor and detector-view workflows histogram events along a spectral axis, time
of arrival or wavelength. Each output that depends on the axis exists once per
axis, named by :func:`spectral_field_name`. Outputs that sum over that axis carry
the summed interval as two scalar coords, so the dashboard can divide by its
width and show counts per unit of the axis, e.g. counts/µs or counts/Å.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

import pydantic
import scipp as sc

if TYPE_CHECKING:
    from .workflow_spec import WorkflowOutputsBase


class SpectralAxis(enum.StrEnum):
    """The spectral axis an output field is histogrammed along or summed over.

    Declared per output field via ``Annotated`` metadata, alongside its
    :class:`~ess.livedata.config.workflow_spec.Temporality`::

        cumulative: Annotated[sc.DataArray, Temporality.cumulative, SpectralAxis.toa]

    Fields without it do not depend on a spectral axis. Read back with
    :meth:`~ess.livedata.config.workflow_spec.WorkflowOutputsBase.spectral_axis`.
    """

    toa = 'toa'
    wavelength = 'wavelength'


SPECTRAL_DIM: dict[SpectralAxis, str] = {
    SpectralAxis.toa: 'time_of_arrival',
    SpectralAxis.wavelength: 'wavelength',
}
"""Dim of each spectral axis in monitor and detector-view histograms."""

SPECTRAL_DIMS = tuple(SPECTRAL_DIM.values())
"""Dims of the spectral axis of monitor and detector-view histograms."""

_TEMPLATE_UNIT: dict[SpectralAxis, str] = {
    SpectralAxis.toa: 'ms',
    SpectralAxis.wavelength: 'angstrom',
}

SPECTRAL_RANGE_LOW_COORD = 'spectral_range_low'
"""Scalar coord: lower edge of the spectral interval an output was summed over.

The interval spans whole histogram bins: the bins that overlap the range filter,
or all bins without a filter. It is therefore wider than the range filter
unless the filter bounds fall on bin edges.
"""

SPECTRAL_RANGE_HIGH_COORD = 'spectral_range_high'
"""Scalar coord: upper edge of the spectral interval an output was summed over.

See :data:`SPECTRAL_RANGE_LOW_COORD`.
"""


def spectral_field_name(toa_name: str, axis: SpectralAxis) -> str:
    """Name of the output field carrying the quantity of ``toa_name`` along ``axis``.

    Time-of-arrival fields keep the names that NICOS devices and saved plots refer
    to. A wavelength field replaces ``toa`` in the name by ``wavelength``, or else
    appends ``_wavelength``::

        spectral_field_name('cumulative', SpectralAxis.wavelength)
        # 'cumulative_wavelength'
        spectral_field_name('counts_in_toa_range', SpectralAxis.wavelength)
        # 'counts_in_wavelength_range'

    Parameters
    ----------
    toa_name:
        Name of the time-of-arrival field.
    axis:
        Spectral axis of the field to name.
    """
    if axis == SpectralAxis.toa:
        return toa_name
    if 'toa' in toa_name.split('_'):
        return '_'.join(axis if part == 'toa' else part for part in toa_name.split('_'))
    return f'{toa_name}_{axis}'


def spectral_output_name(
    outputs: type[WorkflowOutputsBase], name: str, axis: SpectralAxis
) -> str:
    """Name under which a workflow histogramming along ``axis`` publishes ``name``.

    A field of ``outputs`` annotated :attr:`SpectralAxis.toa` is published under
    its :func:`spectral_field_name` along ``axis``. Any other field keeps its name.

    Parameters
    ----------
    outputs:
        Outputs model whose spectral fields are along time of arrival.
    name:
        Name of a field of ``outputs``.
    axis:
        Spectral axis the workflow histograms along.
    """
    if outputs.spectral_axis(name) == SpectralAxis.toa:
        return spectral_field_name(name, axis)
    return name


def spectral_edge_dim(da: sc.DataArray) -> str | None:
    """Spectral dim along which ``da`` has bin edges, None if there is none."""
    return next(
        (
            dim
            for dim in da.dims
            if dim in SPECTRAL_DIMS and dim in da.coords and da.coords.is_edges(dim)
        ),
        None,
    )


def spectral_range_template_coords(axis: SpectralAxis) -> dict[str, sc.Variable]:
    """Spectral-range coords for the empty template of an output.

    A template declaring these coords tells the dashboard that the output carries
    them, so it offers to normalize by the width of the interval. The values are
    placeholders, and so is the time-of-arrival unit: at runtime it follows the
    histogram edges.

    Parameters
    ----------
    axis:
        Spectral axis the output was summed over.
    """
    unit = _TEMPLATE_UNIT[axis]
    return {
        SPECTRAL_RANGE_LOW_COORD: sc.scalar(0.0, unit=unit),
        SPECTRAL_RANGE_HIGH_COORD: sc.scalar(0.0, unit=unit),
    }


def spectral_edges_template_coords(axis: SpectralAxis) -> dict[str, sc.Variable]:
    """Bin-edge coord along the spectral axis for the empty template of a spectrum.

    A template declaring it tells the dashboard that the output is histogrammed
    along the spectral axis, so it offers to normalize by the bin widths.

    Parameters
    ----------
    axis:
        Spectral axis the output is histogrammed along. It sets the dim and the
        unit of the edges.
    """
    dim = SPECTRAL_DIM[axis]
    return {dim: sc.zeros(dims=[dim], shape=[1], unit=_TEMPLATE_UNIT[axis])}


def wavelength_template(toa_template: sc.DataArray) -> sc.DataArray:
    """Template of a wavelength output, from that of its time-of-arrival twin.

    Moves the spectral dim, the spectral bin edges and the spectral-range coords
    of the template to the wavelength axis. Dims and coords that do not depend on
    the spectral axis are kept.
    """
    toa_dim = SPECTRAL_DIM[SpectralAxis.toa]
    template = toa_template.copy()
    if toa_dim in template.coords:
        del template.coords[toa_dim]
        template = template.rename_dims(
            {toa_dim: SPECTRAL_DIM[SpectralAxis.wavelength]}
        )
        template.coords.update(spectral_edges_template_coords(SpectralAxis.wavelength))
    if SPECTRAL_RANGE_LOW_COORD in template.coords:
        template.coords.update(spectral_range_template_coords(SpectralAxis.wavelength))
    return template


def with_wavelength_twins[T: WorkflowOutputsBase](outputs: type[T]) -> type[T]:
    """Return a subclass of ``outputs`` with a wavelength twin of each TOA field.

    The twin of a field annotated :attr:`SpectralAxis.toa` is named by
    :func:`spectral_field_name`. It has the field's temporality, title and
    description, and the field's template moved to the wavelength axis (see
    :func:`wavelength_template`). Each view lists the twins of its fields after
    them, so a plot can switch between the axes.

    Parameters
    ----------
    outputs:
        Outputs model whose spectral fields are along time of arrival. It must
        declare ``output_views``: without them each field would be a view of its
        own, and no view would hold a field together with its twin.
    """
    if not outputs.output_views:
        raise ValueError(
            f"{outputs.__name__} declares no output_views, so no view could offer "
            "a field together with its wavelength twin."
        )
    twins = {
        name: spectral_field_name(name, SpectralAxis.wavelength)
        for name in outputs.model_fields
        if outputs.spectral_axis(name) == SpectralAxis.toa
    }
    fields = {}
    for name, twin in twins.items():
        info = outputs.model_fields[name]
        fields[twin] = (
            Annotated[sc.DataArray, outputs.temporality(name), SpectralAxis.wavelength],
            pydantic.Field(
                title=f'{info.title} (wavelength)',
                description=info.description,
                default_factory=functools.partial(_twin_template, info.default_factory),
            ),
        )
    model = pydantic.create_model(
        f'{outputs.__name__}WithWavelength', __base__=outputs, **fields
    )
    model.output_views = tuple(
        dataclasses.replace(
            view,
            fields=(*view.fields, *(twins[f] for f in view.fields if f in twins)),
        )
        for view in outputs.output_views
    )
    return model


def _twin_template(toa_factory: Callable[[], sc.DataArray]) -> sc.DataArray:
    return wavelength_template(toa_factory())
