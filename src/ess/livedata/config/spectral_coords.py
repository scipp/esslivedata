# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Names of the spectral axes and of the coords describing a spectral range.

Monitor and detector-view workflows histogram events along a spectral axis, time
of arrival or wavelength. Outputs that sum over that axis carry the summed
interval as two scalar coords, so the dashboard can divide by its width and show
counts per unit of the axis, e.g. counts/µs or counts/Å.
"""

import enum

import scipp as sc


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
