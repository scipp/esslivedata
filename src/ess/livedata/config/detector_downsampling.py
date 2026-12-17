# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Reduced-resolution detector ingest settings.

Holds the value object the preprocessor layer consumes and the rules that
resolve it against the declared grid. ``Instrument`` keeps only the opt-in
(``configure_detector_downsampling``) and the cached lookup
(``get_downsampling``).

There are two modes, selected by the type of the configured ``resolution``:

- ``int``: an *inferred* square readout. The streamed resolution changes during
  operation and is inferred from the event ids at runtime, bounded by the
  configured ``max_source_resolution``. Used for Timepix3 panels (TBL, ODIN).
- ``Mapping[str, int]``: a *fixed* readout, whose layout is the declared
  ``detector_number``. The mapping gives the target size per named dim; dims
  it omits keep their full size. Used where the grid is known (NMX, BEER).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipp as sc
import structlog

logger = structlog.get_logger(__name__)


def _is_power_of_two(value: int) -> bool:
    """Returns whether ``value`` is a positive power of two."""
    return value > 0 and not value & (value - 1)


def is_reachable_resolution(side: int, resolution: int) -> bool:
    """Returns whether ``side`` is ``resolution`` times a power of two.

    Applies to the inferred mode only. The remap needs the target resolution to
    tile the source exactly, which on its own would allow any integer ratio. The
    power-of-two restriction comes from the inference instead: the preprocessor
    picks the source resolution from the candidates it can reach by repeatedly
    doubling the target, so a source that is not one of them could never be
    inferred, however cleanly it tiles. Neither side has to be a power of two
    itself -- a 1000x1000 panel ingested at 250x250 is fine.
    """
    return (
        resolution > 0
        and side % resolution == 0
        and _is_power_of_two(side // resolution)
    )


@dataclass(frozen=True)
class DetectorDownsampling:
    """Resolved reduced-resolution ingest settings for one detector.

    The preprocessor reads an event id, relative to :attr:`first_id`, as a
    row-major index into the grid the detector streams: :attr:`max_source_shape`
    where the readout is fixed, otherwise the inferred square bounded by it. It
    divides each axis index by that axis's block factor ``source // target`` and
    recomposes the result as a row-major index into :attr:`grid`.
    """

    #: The target grid, as a 0-based row-major ``detector_number`` with the slow
    #: axis first. Keeps the declared grid's dimension names, since it is the
    #: same detector at a coarser resolution; instruments that name their axes
    #: therefore need no rename downstream.
    grid: sc.Variable
    #: Largest grid the detector can stream, slow axis first: the declared grid
    #: where the readout is fixed, and the largest square the hardware can read
    #: out where :attr:`inferred`. Ids beyond it are corruption in either mode.
    max_source_shape: tuple[int, ...]
    #: Whether the streamed resolution is inferred at runtime. Only square
    #: grids are inferred, with a square target.
    inferred: bool
    #: Lowest event id the detector emits, taken from the declared grid.
    #: Detectors differ: TBL's Timepix3 counts from 0, its He3 banks from 1.
    first_id: int


def resolve_downsampling(
    name: str,
    resolution: int | Mapping[str, int],
    max_source_resolution: int | None,
    declared: sc.Variable | None,
) -> DetectorDownsampling:
    """Resolve ingest settings for one detector against its declared grid.

    For a fixed readout (``resolution`` a mapping) the declared grid *is* the
    source layout. Nothing corrects a wrong stride at runtime, so ``declared``
    is required, must enumerate its grid contiguously, and must tile exactly
    into the target: each listed size has to divide the declared one. Any
    integer ratio works, since there is nothing to infer.

    For an inferred readout (``resolution`` an int) the *streamed* resolution
    is deliberately not taken from ``declared``: it changes during a run, so
    the geometry file records one past configuration rather than the current
    one. The preprocessor infers it from the observed event ids instead (see
    :class:`~ess.livedata.preprocessors.downsample_pixel_ids.DownsamplePixelIds`),
    bounded by ``max_source_resolution``. ``declared`` is consulted only for what a
    reconfiguration cannot change:

    - that the ids are a contiguous enumeration of a square grid, which is the
      layout the remap assumes and the one property whose failure would
      scramble the image rather than announce itself. The check can only be
      made at the resolution the file happens to record, but a readout that
      enumerates this way at one resolution does so at all of them;
    - which id the detector counts from, since detectors disagree and a wrong
      base does not merely shift the image by a pixel, it makes the inferred
      source resolution wrong;
    - what the two axes are called, which the target grid inherits so that an
      instrument naming its axes does not have to rename them again downstream.

    In both modes, which axis is slow is read from ``declared`` (see
    ``_as_row_major``), and the target grid lists its axes slow first.

    Parameters
    ----------
    name:
        Detector name, for diagnostics.
    resolution:
        Side length of the square target grid, for an inferred readout, or the
        target size per named dim of ``declared``, for a fixed one.
    max_source_resolution:
        For an inferred readout, the largest side length the hardware can read
        out. None for a fixed readout. ``Instrument.configure_detector_downsampling``
        has validated the combination.
    declared:
        The detector's ``detector_number``, from the geometry file or computed
        by the instrument's ``setup_factories``, or None where neither applies.

    Returns
    -------
    :
        The resolved settings.
    """
    if isinstance(resolution, Mapping):
        return _resolve_fixed(name, resolution, declared)
    return _resolve_inferred(name, resolution, max_source_resolution, declared)


def _resolve_fixed(
    name: str, sizes: Mapping[str, int], declared: sc.Variable | None
) -> DetectorDownsampling:
    """Fixed readout: the declared grid is the source layout."""
    if declared is None:
        raise ValueError(
            f"Detector {name} is configured for downsampling to {dict(sizes)}, "
            "which takes the source layout from its detector_number, but none "
            "is declared."
        )
    row_major = _as_row_major(name, declared)
    if unknown := set(sizes) - set(row_major.dims):
        raise ValueError(
            f"Detector {name} is configured for downsampling along {sorted(unknown)}, "
            f"but its detector_number has dims {row_major.sizes}."
        )
    target = {dim: sizes.get(dim, size) for dim, size in row_major.sizes.items()}
    if untiled := {
        dim: (row_major.sizes[dim], size)
        for dim, size in target.items()
        if row_major.sizes[dim] % size
    }:
        raise ValueError(
            f"Detector {name}: target sizes must divide the declared sizes, "
            f"but (declared, target) is {untiled}."
        )
    return DetectorDownsampling(
        grid=_target_grid(target),
        max_source_shape=row_major.shape,
        inferred=False,
        first_id=int(row_major.values.reshape(-1)[0]),
    )


def _resolve_inferred(
    name: str,
    resolution: int,
    max_source_resolution: int,
    declared: sc.Variable | None,
) -> DetectorDownsampling:
    """Inferred square readout, bounded by ``max_source_resolution``."""
    max_source_shape = (max_source_resolution, max_source_resolution)
    if declared is None:
        # Dev configurations and instruments without a geometry file. The id
        # base cannot be checked, so the common convention is assumed; a
        # detector counting from 1 will show up as dropped ids.
        logger.warning(
            'downsampling_without_geometry',
            detector=name,
            resolution=resolution,
            assumed_first_id=0,
        )
        return DetectorDownsampling(
            grid=_target_grid(dict.fromkeys(('dim_0', 'dim_1'), resolution)),
            max_source_shape=max_source_shape,
            inferred=True,
            first_id=0,
        )
    if declared.ndim != 2 or declared.shape[0] != declared.shape[1]:
        raise ValueError(
            f"Detector {name} is configured for an inferred readout, which "
            f"assumes a square grid, but its detector_number is {declared.sizes}."
        )
    side = declared.shape[0]
    if not is_reachable_resolution(side, resolution):
        raise ValueError(
            f"Detector {name} has side {side}, which must be the downsampling "
            f"resolution {resolution} times a power of two. The target grid has "
            "to tile the source, and the source has to be one of the resolutions "
            "the preprocessor can infer."
        )
    if side > max_source_resolution:
        raise ValueError(
            f"Detector {name} is declared with side {side} in the geometry file "
            f"but configured to read out at most {max_source_resolution}. The "
            "configured maximum is meant to be what the hardware can read out, "
            "so one of the two is wrong."
        )
    row_major = _as_row_major(name, declared)
    return DetectorDownsampling(
        grid=_target_grid(dict.fromkeys(row_major.dims, resolution)),
        max_source_shape=max_source_shape,
        inferred=True,
        first_id=int(row_major.values.reshape(-1)[0]),
    )


def _target_grid(sizes: dict[str, int]) -> sc.Variable:
    """A 0-based row-major ``detector_number`` of the given sizes."""
    return sc.arange('detector_number', math.prod(sizes.values()), unit=None).fold(
        dim='detector_number', sizes=sizes
    )


def _as_row_major(name: str, declared: sc.Variable) -> sc.Variable:
    """Return ``declared`` with its slow axis first, having checked its layout.

    The remap reads an id as a row-major index into the grid. That is only the
    inverse of the file's own enumeration if ``detector_number`` counts up
    contiguously in row-major order, and a file that enumerated per readout
    chip instead -- plausible for a multi-chip panel -- would produce a
    scrambled image with nothing to notice it by. The grid is already in
    memory, so check it.

    Files differ in which axis is slow. Where the first dimension is the
    fastest, the grid with its dims reversed is the row-major one, so the axes
    are reordered and keep their names.
    """
    flat = declared.values.reshape(-1)
    expected = np.arange(flat[0], flat[0] + flat.size, dtype=flat.dtype)
    for candidate in (declared, declared.transpose()):
        if np.array_equal(candidate.values.reshape(-1), expected):
            return candidate
    raise ValueError(
        f"Detector {name} is configured for downsampling, which reads event ids "
        f"as row-major indices into its grid {declared.sizes}. That requires "
        "detector_number to enumerate the grid contiguously, with either its "
        "last or its first dim fastest, which this one does not."
    )
