# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Type definitions for detector view workflow.

This module defines all types used in the detector view workflow, including
configuration types, intermediate types, output types, and ROI types.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NewType

import sciline
import scipp as sc

from ...preprocessors.accumulation_mode import AccumulationMode, Cumulative, Current

if TYPE_CHECKING:
    from ..detector_view_specs import SpectrumViewSpec

__all__ = ['AccumulationMode', 'Cumulative', 'Current']

# Coordinate mode for detector view workflow
CoordinateMode = Literal['toa', 'tof', 'wavelength']
"""Coordinate mode for detector view workflow.

- 'toa': Time-of-arrival (uses GenericNeXusWorkflow, RawDetector)
- 'tof': Time-of-flight (uses GenericTofWorkflow, TofDetector)
- 'wavelength': Wavelength (uses GenericTofWorkflow, WavelengthDetector) - future
"""


@dataclass(frozen=True, slots=True)
class ScreenMetadata:
    """
    Screen coordinate metadata for ROI computation.

    This holds the output dimension information needed by ROI providers to
    precompute bounds and masks. It is separate from the Projector to make
    dependencies explicit in the Sciline DAG.

    Parameters
    ----------
    coords:
        Dimension name to bin centers mapping. Values are None for logical
        dimensions without physical coordinates. Coordinates are always
        bin centers, never edges - conversion happens at construction time.
    sizes:
        Dimension name to number of bins mapping.
    """

    coords: dict[str, sc.Variable | None]
    sizes: dict[str, int]


@dataclass(frozen=True, slots=True)
class GeometricViewConfig:
    """
    Configuration for geometric projection views.

    Geometric projections map detector pixel positions to screen coordinates
    using calibrated 3D positions.

    Parameters
    ----------
    projection_type:
        Type of geometric projection.
    resolution:
        Number of bins for each screen dimension (e.g., {'x': 200, 'y': 200}).
    pixel_noise:
        Noise to add to pixel positions. 'cylindrical' uses detector geometry,
        a scalar Variable applies Gaussian noise, None disables noise.
    flip_x:
        Negate x-coordinates before binning. ESS NeXus geometry files use
        instrument coordinates (Z along beam, Y up) where X points LEFT
        when viewed from the sample position. For detectors downstream of
        the sample (facing back toward the sample), set to True so the
        dashboard shows a conventional plot with X going right. Upstream
        detectors face the same direction as the observer and typically
        do not need flipping. The preferred orientation may also depend on
        instrument scientist conventions.
    spectrum_view:
        Optional ``SpectrumViewSpec`` enabling a ``spectrum_view`` output
        derived from the cumulative accumulated histogram. Geometric
        projections do not preserve detector-pixel identity, so the spectrum
        is per-screen-pixel; document this caveat at registration.
    """

    projection_type: Literal['xy_plane', 'cylinder_mantle_y', 'cylinder_mantle_z']
    resolution: dict[str, int]
    pixel_noise: Literal['cylindrical'] | sc.Variable | None = None
    flip_x: bool = False
    spectrum_view: SpectrumViewSpec | None = None


@dataclass(frozen=True, slots=True)
class LogicalViewConfig:
    """
    Configuration for logical projection views.

    Logical projections reshape detector data using fold/slice transforms
    without requiring calibrated positions.

    Parameters
    ----------
    transform:
        Callable that reshapes detector data. Signature: (da, source_name) -> da.
        If None, uses identity transform.
    reduction_dim:
        Dimension(s) to merge events over after transform. None means no reduction.
    roi_support:
        Whether ROI selection is supported. If False, ROI-related outputs are
        excluded from the workflow. Typically False for 1D views.
    spectrum_view:
        Optional ``SpectrumViewSpec`` enabling a ``spectrum_view`` output
        derived from the cumulative accumulated histogram via a
        per-instrument transform.
    reverse:
        Output dimensions whose order is reversed after the reduction, for all
        sources, or per source name (sources not listed are not reversed).
    depth_dims:
        Reduction dims along which detector pixels lie one behind the other, see
        :data:`DepthDims`.
    pixel_area:
        Returns the area of one pixel of a source's ``detector_number`` grid, for
        views that weight image pixels by detector area (see :data:`PixelArea`).
        None for views that count detector pixels instead. Called when the
        workflow is created, so that the grid can be resolved after the
        instrument has loaded its geometry.
    """

    transform: Callable[[sc.DataArray, str], sc.DataArray] | None = None
    reduction_dim: str | list[str] | None = None
    roi_support: bool = True
    spectrum_view: SpectrumViewSpec | None = None
    reverse: Sequence[str] | Mapping[str, Sequence[str]] = ()
    depth_dims: tuple[str, ...] = ()
    pixel_area: Callable[[str], sc.Variable | None] | None = None

    def reverse_dims(self, source_name: str) -> tuple[str, ...]:
        """Return the output dimensions reversed for ``source_name``."""
        if isinstance(self.reverse, Mapping):
            return tuple(self.reverse.get(source_name, ()))
        return tuple(self.reverse)


ViewConfig = GeometricViewConfig | LogicalViewConfig
"""Union type for view configuration."""

# Configuration types (set once at workflow creation)
EventCoordName = NewType('EventCoordName', str)
"""Name of the event coordinate to histogram (e.g., 'event_time_offset',
'wavelength')."""

HistogramBins = NewType('HistogramBins', sc.Variable)
"""Bin edges for histogramming the event coordinate."""

HistogramSlice = NewType('HistogramSlice', tuple[sc.Variable, sc.Variable] | None)
"""Optional (low, high) range for slicing output images. None means full range."""

# Logical transform configuration
LogicalTransform = NewType(
    'LogicalTransform',
    type(None) | type(lambda da: da),  # Callable[[sc.DataArray], sc.DataArray] | None
)
"""Callable that transforms detector data to logical coordinates, or None."""

# Reduction dimension for logical views
ReductionDim = NewType('ReductionDim', str | list[str] | None)
"""Dimension(s) to sum over after applying logical transform."""

ReverseDims = NewType('ReverseDims', tuple[str, ...])
"""Output dimensions of a logical view whose order is reversed after reduction."""

DepthDims = NewType('DepthDims', tuple[str, ...])
"""Reduction dims of a logical view along which detector pixels lie one behind the
other, as seen from the sample. Their pixels share one front face, so pixel
weights are averaged along them instead of summed."""

# Projection type for geometric views
ProjectionType = NewType(
    'ProjectionType',
    str | None,  # GeometricViewConfig.projection_type, or None
)
"""Type of geometric projection to use, or None for logical view."""

FlipX = NewType('FlipX', bool)
"""Whether to negate x-coordinates for 'view from sample' orientation.

ESS NeXus files use instrument coordinates where, for detectors downstream
of the sample, X points LEFT when viewed from the sample position. Set to
True for such detectors so the dashboard X axis goes right, matching
standard 2D plot conventions. Detectors upstream of the sample face the
same direction as the observer and typically do not need flipping.

Note that the preferred orientation may also depend on instrument scientist
conventions for a particular instrument.
"""

# Intermediate types for event projection
ScreenBinnedEvents = NewType('ScreenBinnedEvents', sc.DataArray)
"""Events binned by screen coordinates (screen_y, screen_x) with event
coordinate preserved."""

# Shared intermediate - computed once, then split for accumulation
DetectorHistogram = NewType('DetectorHistogram', sc.DataArray)
"""Histogram with screen dims + event coordinate - computed once, shared by
accumulators."""

DetectorGeometry = NewType('DetectorGeometry', sc.Variable | None)
"""Scalar geometry signal stamped onto the histogram as the ``DETECTOR_TRANSFORM``
coord, used by the cumulative accumulator to reset on a detector move.

Holds the detector's resolved ``NeXusTransformation`` (the live, carriage-driven
placement). A rigid move changes it; the coord is projection- and mode-independent,
so it works identically for geometric and logical views and for TOA and wavelength
modes. Wavelength views also depend on the sample position, see
:data:`SampleGeometry`. ``None`` for file-less sources (no geometry, e.g. logical
TOA views built from a bare ``detector_number``): no coord is stamped and the reset
is a no-op.

Why the transformation and not ``position``? The accumulator compares a single
coord via ``sc.identical``, so the signal must be a 0-dim (scalar) coord that
survives ``hist``/``sum``/slicing. Pixel ``position`` is a per-pixel array, not a
scalar, and the accumulator runs on *projected* histograms where the per-pixel
geometry is gone — reducing it to a projection-specific scalar would need bespoke
per-projection code and could miss moves (e.g. in-plane translation or rotation
that leaves a plane distance unchanged). A single origin point is scalar but
rotation-blind. The ``NeXusTransformation`` is itself a 0-dim Variable encoding
the full rigid placement (rotation + translation), so it is the only signal that
is both a propagating scalar and sensitive to every rigid move."""

DETECTOR_TRANSFORM = 'detector_transform'
"""Coord name carrying :data:`DetectorGeometry` on the accumulated histogram."""

SampleGeometry = NewType('SampleGeometry', sc.Variable | None)
"""Sample position stamped onto the histogram as the ``SAMPLE_POSITION`` coord, used
by the cumulative accumulator to reset on a sample move.

Only wavelength views depend on it: ``Ltotal`` runs source -> sample -> pixel, so a
sample move shifts the wavelength of every pixel by ``lambda * dLtotal / Ltotal``.
At large scattering angles this is not negligible: moving the LOKI sample 20 cm
along the beam shifts the front banks by up to 0.3 %, a third of a default
wavelength bin at 13 angstrom. The position is a 0-dim vector, so unlike the
detector it needs no reduction to a transform; a sample rotation does not change
``Ltotal``.

``None`` in TOA mode: those views never read the sample position, so they must
neither wait for the sample motors nor reset when they move."""

SAMPLE_POSITION = 'sample_position'
"""Coord name carrying :data:`SampleGeometry` on the accumulated histogram."""


# Spectrum view types: derived from AccumulatedHistogram[Cumulative] via a
# per-instrument transform. The transform reshapes or partially sums the
# accumulated histogram into a spectrum (spatial dims + event coordinate).
SpectrumView = NewType('SpectrumView', sc.DataArray)
"""Spectrum view derived from AccumulatedHistogram[Cumulative]."""

SpectrumViewTransform = NewType(
    'SpectrumViewTransform',
    Callable[[sc.DataArray], sc.DataArray],
)
"""Callable applied to AccumulatedHistogram[Cumulative] to produce SpectrumView.

Signature: ``(histogram,) -> spectrum``. Runtime parameters declared via
``SpectrumViewSpec.params_model`` are bound into this callable by the
detector-view factory before insertion into the workflow.
"""


# Generic accumulated data types - parametrized by accumulation mode
class AccumulatedHistogram(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """Histogram parametrized by accumulation mode.

    - AccumulatedHistogram[Cumulative]: Accumulated forever (EternalAccumulator)
    - AccumulatedHistogram[Current]: Current window only (clears after finalize)
    """


# Generic output types - parametrized by accumulation mode
class DetectorImage(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """2D detector image parametrized by accumulation mode.

    - DetectorImage[Cumulative]: Summed over all accumulated data
    - DetectorImage[Current]: Current window only (since last finalize)
    """


class CountsTotal(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """Total event counts as 0D scalar, parametrized by accumulation mode."""


class CountsInRange(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """Event counts within configured range as 0D scalar.

    Parametrized by accumulation mode.
    """


# Pixel weighting types
PixelArea = NewType('PixelArea', sc.Variable | None)
"""Area of one detector pixel, or None.

Set for logical views of detectors with a known pixel size: their
:data:`PixelWeights` are then detector areas and their ROI outputs carry the
``detector_area`` coord. None for all other views, whose weights count detector
pixels. Geometric projections always count pixels, since their weights correct
the uneven number of detector pixels per image pixel that the projection
produces.
"""

PixelWeights = NewType('PixelWeights', sc.DataArray)
"""Weight of each image pixel, used as divisor when pixel weighting is enabled.

Array with the dims of the image. For geometric projections, the number of
detector pixels per image pixel, averaged over the position-noise replicas, so
the weighted image is the mean over the detector pixels behind each image pixel.
For logical views with a :data:`PixelArea`, the total area in mm² of the
detector pixels behind each image pixel, so the weighted image is in counts/mm².
For other logical views, the number of detector pixels per image pixel, used
only for the ROI outputs: their images are never weighted.
"""

UsePixelWeighting = NewType('UsePixelWeighting', bool)
"""Whether to divide output images by :data:`PixelWeights`."""

# ROI configuration types (context keys - updated less frequently than events)
ROIRectangleRequest = NewType('ROIRectangleRequest', sc.DataArray)
"""ROI rectangle configuration as concatenated DataArray (empty if no ROIs)."""

ROIPolygonRequest = NewType('ROIPolygonRequest', sc.DataArray)
"""ROI polygon configuration as concatenated DataArray (empty if no ROIs)."""

# ROI readback types (outputs - echo request with correct units for frontend)
ROIRectangleReadback = NewType('ROIRectangleReadback', sc.DataArray)
"""ROI rectangle readback with coordinate units from histogram."""

ROIPolygonReadback = NewType('ROIPolygonReadback', sc.DataArray)
"""ROI polygon readback with coordinate units from histogram."""


# ROI output types
class ROISpectra(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """ROI spectra parametrized by accumulation mode.

    Spectra for ROIs with dims (roi, spectral_dim), with the size of each ROI as
    a coord, see :data:`ROIDetectorSize`.

    - ROISpectra[Cumulative]: Extracted from cumulative histogram
    - ROISpectra[Current]: Extracted from current window histogram
    """


class ROICountsInRange(
    sciline.Scope[AccumulationMode, sc.DataArray],
    sc.DataArray,  # type: ignore[misc]
):
    """Counts summed over each ROI and over the active range filter.

    Parametrized by accumulation mode. Dims (roi,), with the ROI size coord of
    the ROI spectra.
    """


ROIDetectorSize = NewType('ROIDetectorSize', sc.DataArray)
"""Size of each ROI, with dims (roi,), named after the coord it becomes.

The total area of the detector pixels inside each ROI, named ``detector_area``,
for views with a :data:`PixelArea`. Otherwise the number of detector pixels
inside each ROI, named ``detector_pixels``.
"""


ROIRectangleBounds = NewType('ROIRectangleBounds', dict)
"""Precomputed bounds for rectangle ROIs.

Dict mapping ROI index to bounds dict: {idx: {y_dim: (low, high), x_dim: (low, high)}}.
Empty dict if no rectangles configured.
"""


ROIPolygonMasks = NewType('ROIPolygonMasks', dict)
"""Precomputed boolean masks for polygon ROIs.

Dict mapping ROI index to 2D mask Variable with dims (y_dim, x_dim).
Mask is True OUTSIDE the polygon (values to exclude in sum).
Empty dict if no polygons configured.
"""
