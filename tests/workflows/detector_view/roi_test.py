# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for ROI (Region of Interest) extraction in detector view workflow.

These tests verify the end-to-end behavior of ROI extraction:
given screen metadata, histogram, and ROI configuration, the correct
spectra are extracted. Tests are decoupled from internal provider
structure to allow implementation flexibility.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipp as sc

from ess.livedata.config.models import Interval, PolygonROI, RectangleROI
from ess.livedata.workflows.detector_view.projectors import GeometricProjector
from ess.livedata.workflows.detector_view.roi import (
    precompute_roi_polygon_masks,
    precompute_roi_rectangle_bounds,
    roi_counts_in_range,
    roi_detector_size,
    roi_spectra,
)
from ess.livedata.workflows.detector_view.types import (
    PixelWeights,
    ROIDetectorSize,
    ROIPolygonMasks,
    ROIPolygonRequest,
    ROIRectangleBounds,
    ROIRectangleRequest,
    ScreenMetadata,
)


def extract_roi_spectra(
    screen_metadata: ScreenMetadata,
    histogram: sc.DataArray,
    rectangle_request: sc.DataArray | None = None,
    polygon_request: sc.DataArray | None = None,
) -> sc.DataArray:
    """
    Test helper: full ROI extraction pipeline.

    This wraps the internal ROI providers to test end-to-end behavior
    without coupling tests to the specific provider structure.

    Parameters
    ----------
    screen_metadata:
        Screen metadata with coordinates and sizes.
    histogram:
        3D histogram (y, x, spectral).
    rectangle_request:
        Rectangle ROI request as concatenated DataArray. Defaults to the empty
        request, the "no ROI selected" value a job starts with.
    polygon_request:
        Polygon ROI request as concatenated DataArray. Defaults to the empty
        request, the "no ROI selected" value a job starts with.

    Returns
    -------
    :
        ROI spectra with dims (roi, spectral).
    """
    rect_req = ROIRectangleRequest(
        RectangleROI.to_concatenated_data_array({})
        if rectangle_request is None
        else rectangle_request
    )
    poly_req = ROIPolygonRequest(
        PolygonROI.to_concatenated_data_array({})
        if polygon_request is None
        else polygon_request
    )

    bounds = precompute_roi_rectangle_bounds(screen_metadata, rect_req)
    masks = precompute_roi_polygon_masks(screen_metadata, poly_req)
    pixels = roi_detector_size(make_weights(histogram), bounds, masks)
    return roi_spectra(histogram, pixels, bounds, masks)


def make_weights(histogram: sc.DataArray, value: float = 1.0) -> PixelWeights:
    """Create pixel weights with the same number of detector pixels everywhere.

    The weights cover the image of ``histogram`` and carry its image coords, as
    the weights of a geometric projection carry the histogram's bin edges.
    """
    image_dims = histogram.dims[:2]
    return PixelWeights(
        sc.DataArray(
            sc.full(
                sizes={dim: histogram.sizes[dim] for dim in image_dims},
                value=value,
                unit='dimensionless',
                dtype='float32',
            ),
            coords={
                dim: coord
                for dim, coord in histogram.coords.items()
                if dim in image_dims
            },
        )
    )


def make_screen_metadata_from_edges(
    y_range: tuple[float, float] = (0.0, 10.0),
    x_range: tuple[float, float] = (0.0, 10.0),
    n_bins: int = 10,
    unit: str = 'm',
) -> ScreenMetadata:
    """Create screen metadata from bin edges, storing centers as projectors do."""
    y_edges = sc.linspace('y', y_range[0], y_range[1], n_bins + 1, unit=unit)
    x_edges = sc.linspace('x', x_range[0], x_range[1], n_bins + 1, unit=unit)
    return ScreenMetadata(
        coords={'y': sc.midpoints(y_edges), 'x': sc.midpoints(x_edges)},
        sizes={'y': n_bins, 'x': n_bins},
    )


def make_screen_metadata_with_centers(
    y_range: tuple[float, float] = (0.5, 9.5),
    x_range: tuple[float, float] = (0.5, 9.5),
    n_bins: int = 10,
    unit: str = 'm',
) -> ScreenMetadata:
    """Create screen metadata with bin center coordinates."""
    y_centers = sc.linspace('y', y_range[0], y_range[1], n_bins, unit=unit)
    x_centers = sc.linspace('x', x_range[0], x_range[1], n_bins, unit=unit)
    return ScreenMetadata(
        coords={'y': y_centers, 'x': x_centers},
        sizes={'y': n_bins, 'x': n_bins},
    )


def make_screen_metadata_with_none_coords(sizes: dict[str, int]) -> ScreenMetadata:
    """Create screen metadata with None coordinates (logical view)."""
    return ScreenMetadata(coords=dict.fromkeys(sizes, None), sizes=sizes)


def make_uniform_histogram(
    shape: tuple[int, int, int] = (10, 10, 3),
    value: int = 1,
    with_coords: bool = True,
) -> sc.DataArray:
    """Create a uniform histogram for testing."""
    y_size, x_size, tof_size = shape
    data = np.full(shape, value, dtype=np.int32)
    coords = {'tof': sc.linspace('tof', 0, 30000, tof_size + 1, unit='ns')}
    if with_coords:
        coords['y'] = sc.linspace('y', 0.0, 10.0, y_size + 1, unit='m')
        coords['x'] = sc.linspace('x', 0.0, 10.0, x_size + 1, unit='m')
    return sc.DataArray(
        data=sc.array(dims=['y', 'x', 'tof'], values=data, unit='counts'),
        coords=coords,
    )


class TestRectangleROIExtraction:
    """Tests for rectangle ROI spectra extraction."""

    def test_rectangle_with_physical_coords(self):
        """Rectangle ROI with physical coordinates extracts correct counts."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        # Rectangle covering indices 2-4 in both dims (3x3 = 9 pixels)
        # With edges 0-10 over 10 bins, each bin is 1m wide
        # Bins 2,3,4 have centers at 2.5, 3.5, 4.5
        roi = RectangleROI(
            x=Interval(min=2.0, max=5.0, unit='m'),
            y=Interval(min=2.0, max=5.0, unit='m'),
        )
        request = RectangleROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, rectangle_request=request)

        assert result.dims == ('roi', 'tof')
        assert result.sizes['roi'] == 1
        # 3x3 = 9 pixels, each with 1 count per TOF bin
        np.testing.assert_array_almost_equal(result.values[0], [9, 9, 9])

    def test_rectangle_with_index_bounds(self):
        """Rectangle ROI with index bounds (no units) works."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        # Index-based rectangle: indices 0-4 in both dims (5x5 = 25 pixels)
        roi = RectangleROI(
            x=Interval(min=0, max=5, unit=None),
            y=Interval(min=0, max=5, unit=None),
        )
        request = RectangleROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, rectangle_request=request)

        assert result.sizes['roi'] == 1
        # 5x5 = 25 pixels
        np.testing.assert_array_almost_equal(result.values[0], [25, 25, 25])

    def test_rectangle_with_none_coords_projector(self):
        """Rectangle ROI works with projector that has None coordinates."""
        metadata = make_screen_metadata_with_none_coords({'y': 10, 'x': 10})
        histogram = make_uniform_histogram(with_coords=False)

        # Index-based rectangle
        roi = RectangleROI(
            x=Interval(min=2, max=5, unit=None),
            y=Interval(min=2, max=5, unit=None),
        )
        request = RectangleROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, rectangle_request=request)

        assert result.sizes['roi'] == 1
        # 3x3 = 9 pixels
        np.testing.assert_array_almost_equal(result.values[0], [9, 9, 9])

    def test_multiple_rectangles(self):
        """Multiple rectangle ROIs are extracted correctly."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        roi0 = RectangleROI(
            x=Interval(min=0, max=2, unit='m'),
            y=Interval(min=0, max=2, unit='m'),
        )
        roi1 = RectangleROI(
            x=Interval(min=5, max=10, unit='m'),
            y=Interval(min=5, max=10, unit='m'),
        )
        request = RectangleROI.to_concatenated_data_array({0: roi0, 1: roi1})

        result = extract_roi_spectra(metadata, histogram, rectangle_request=request)

        assert result.sizes['roi'] == 2
        assert list(result.coords['roi'].values) == [0, 1]
        # ROI 0: 2x2 = 4 pixels, ROI 1: 5x5 = 25 pixels
        np.testing.assert_array_almost_equal(result.values[0], [4, 4, 4])
        np.testing.assert_array_almost_equal(result.values[1], [25, 25, 25])


class TestPolygonROIExtraction:
    """Tests for polygon ROI spectra extraction."""

    def test_polygon_with_bin_edges(self):
        """Polygon ROI with bin edge coordinates extracts correct counts."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        # Square polygon covering bins 2-4 in both dims (3x3 = 9 pixels)
        # Polygon vertices at (2,2), (5,2), (5,5), (2,5)
        # Bin centers at 2.5, 3.5, 4.5 are inside
        roi = PolygonROI(
            x=[2.0, 5.0, 5.0, 2.0],
            y=[2.0, 2.0, 5.0, 5.0],
            x_unit='m',
            y_unit='m',
        )
        request = PolygonROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, polygon_request=request)

        assert result.dims == ('roi', 'tof')
        assert result.sizes['roi'] == 1
        # 3x3 = 9 pixels inside the square
        np.testing.assert_array_almost_equal(result.values[0], [9, 9, 9])

    def test_polygon_with_bin_centers(self):
        """Polygon ROI works when projector provides bin centers (not edges).

        This tests that the code correctly handles coordinates that are
        already bin centers, without incorrectly calling sc.midpoints().
        """
        metadata = make_screen_metadata_with_centers()
        histogram = make_uniform_histogram()

        # Square polygon: same logic as bin_edges test
        roi = PolygonROI(
            x=[2.0, 5.0, 5.0, 2.0],
            y=[2.0, 2.0, 5.0, 5.0],
            x_unit='m',
            y_unit='m',
        )
        request = PolygonROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, polygon_request=request)

        assert result.sizes['roi'] == 1
        # With centers at 0.5, 1.5, ..., 9.5, bins with centers 2.5, 3.5, 4.5
        # are inside the polygon (indices 2, 3, 4) -> 3x3 = 9 pixels
        np.testing.assert_array_almost_equal(result.values[0], [9, 9, 9])

    def test_polygon_with_none_coords(self):
        """Polygon ROI works with None coordinates (logical view).

        When projector returns None for coordinates, index-based polygon
        ROIs should work by synthesizing integer indices.
        """
        metadata = make_screen_metadata_with_none_coords({'y': 10, 'x': 10})
        histogram = make_uniform_histogram(with_coords=False)

        # Index-based square polygon covering indices 2-4
        # Use boundaries at 1.5 and 4.5 to clearly include only indices 2, 3, 4
        # (avoiding ambiguity about points exactly on polygon edges)
        roi = PolygonROI(
            x=[1.5, 4.5, 4.5, 1.5],
            y=[1.5, 1.5, 4.5, 4.5],
            x_unit=None,
            y_unit=None,
        )
        request = PolygonROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, polygon_request=request)

        assert result.sizes['roi'] == 1
        # 3x3 = 9 pixels (indices 2, 3, 4 in both dimensions)
        np.testing.assert_array_almost_equal(result.values[0], [9, 9, 9])

    def test_triangle_polygon_extracts_correct_region(self):
        """Triangle polygon extracts only the correct pixels."""
        metadata = make_screen_metadata_from_edges()

        # Histogram where each pixel has value = y_index
        data = np.zeros((10, 10, 3))
        for y in range(10):
            data[y, :, :] = y
        histogram = sc.DataArray(
            data=sc.array(dims=['y', 'x', 'tof'], values=data, unit='counts'),
            coords={
                'tof': sc.linspace('tof', 0, 30000, 4, unit='ns'),
                'y': sc.linspace('y', 0.0, 10.0, 11, unit='m'),
                'x': sc.linspace('x', 0.0, 10.0, 11, unit='m'),
            },
        )

        # Triangle with vertices at (0,0), (10,0), (0,10)
        # This covers the lower-left triangle of the grid
        roi = PolygonROI(
            x=[0.0, 10.0, 0.0],
            y=[0.0, 0.0, 10.0],
            x_unit='m',
            y_unit='m',
        )
        request = PolygonROI.to_concatenated_data_array({0: roi})

        result = extract_roi_spectra(metadata, histogram, polygon_request=request)

        # The triangle covers approximately half the pixels
        # Exact count depends on point-in-polygon for centers on the diagonal
        assert result.sum().value > 0
        # Full grid sum = (0+1+...+9)*10*3 = 45*10*3 = 1350
        # Triangle should cover roughly half, so less than 75% of total
        assert result.sum().value < 1350 * 0.75


class TestLargeCounts:
    def test_spectrum_exceeding_int32_is_exact(self):
        """Only individual bins are bounded by int32, not a sum over pixels."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram(value=2**31 - 1)
        full_detector = RectangleROI(
            x=Interval(min=0.0, max=10.0, unit='m'),
            y=Interval(min=0.0, max=10.0, unit='m'),
        )
        rect_request = RectangleROI.to_concatenated_data_array({0: full_detector})
        poly_request = PolygonROI.to_concatenated_data_array(
            {
                1: PolygonROI(
                    x=[0.0, 10.0, 10.0, 0.0],
                    y=[0.0, 0.0, 10.0, 10.0],
                    x_unit='m',
                    y_unit='m',
                )
            }
        )

        result = extract_roi_spectra(
            metadata,
            histogram,
            rectangle_request=rect_request,
            polygon_request=poly_request,
        )

        assert result.dtype == 'int64'
        np.testing.assert_array_equal(result.values, 100 * (2**31 - 1))


class TestMixedROIExtraction:
    """Tests for mixed rectangle and polygon ROI extraction."""

    def test_rectangles_and_polygons_together(self):
        """Both rectangle and polygon ROIs can be extracted together."""
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        rect_roi = RectangleROI(
            x=Interval(min=0, max=2, unit='m'),
            y=Interval(min=0, max=2, unit='m'),
        )
        rect_request = RectangleROI.to_concatenated_data_array({0: rect_roi})

        poly_roi = PolygonROI(
            x=[5.0, 10.0, 10.0, 5.0],
            y=[5.0, 5.0, 10.0, 10.0],
            x_unit='m',
            y_unit='m',
        )
        poly_request = PolygonROI.to_concatenated_data_array({100: poly_roi})

        result = extract_roi_spectra(
            metadata,
            histogram,
            rectangle_request=rect_request,
            polygon_request=poly_request,
        )

        assert result.sizes['roi'] == 2
        # Rectangle: 2x2 = 4 pixels, Polygon: 5x5 = 25 pixels
        roi_indices = list(result.coords['roi'].values)
        assert 0 in roi_indices
        assert 100 in roi_indices


class TestEmptyROIRequests:
    """Tests for empty or None ROI requests."""

    def test_empty_roi_requests_return_empty_spectra(self):
        """Empty ROI requests return empty spectra.

        Covers None, empty rectangle, and empty polygon requests.
        """
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()

        # No ROI requests at all
        result_none = extract_roi_spectra(metadata, histogram)
        assert result_none.dims == ('roi', 'tof')
        assert result_none.sizes['roi'] == 0
        # Same dtype as a non-empty result, so consumers see a stable dtype.
        assert result_none.dtype == 'int64'
        assert result_none.sizes['tof'] == 3

        # Empty rectangle request
        empty_rect = RectangleROI.to_concatenated_data_array({})
        result_rect = extract_roi_spectra(
            metadata, histogram, rectangle_request=empty_rect
        )
        assert result_rect.sizes['roi'] == 0

        # Empty polygon request
        empty_poly = PolygonROI.to_concatenated_data_array({})
        result_poly = extract_roi_spectra(
            metadata, histogram, polygon_request=empty_poly
        )
        assert result_poly.sizes['roi'] == 0


class TestROICounts:
    """Tests for the detector pixel count and the per-ROI totals."""

    @staticmethod
    def make_bounds_and_masks(metadata: ScreenMetadata):
        rectangle = RectangleROI(
            x=Interval(min=2.0, max=5.0, unit='m'),
            y=Interval(min=2.0, max=4.0, unit='m'),
        )
        polygon = PolygonROI(
            x=[0.0, 4.0, 4.0, 0.0], y=[0.0, 0.0, 4.0, 4.0], x_unit='m', y_unit='m'
        )
        bounds = precompute_roi_rectangle_bounds(
            metadata,
            ROIRectangleRequest(
                RectangleROI.to_concatenated_data_array({0: rectangle})
            ),
        )
        masks = precompute_roi_polygon_masks(
            metadata,
            ROIPolygonRequest(PolygonROI.to_concatenated_data_array({1: polygon})),
        )
        return bounds, masks

    def test_spectra_and_totals_carry_detector_pixels_in_roi(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram(value=2)
        bounds, masks = self.make_bounds_and_masks(metadata)
        weights = make_weights(histogram, value=2.0)  # two per image pixel

        pixels = roi_detector_size(weights, bounds, masks)
        spectra = roi_spectra(histogram, pixels, bounds, masks)
        counts = roi_counts_in_range(spectra, None)

        assert pixels.dims == ('roi',)
        # 3x2 rectangle and 4x4 polygon, two detector pixels each
        assert pixels.values.tolist() == [12, 32]
        assert sc.identical(spectra.coords['detector_pixels'], pixels.data)
        assert sc.identical(counts.coords['detector_pixels'], pixels.data)
        assert counts.values.tolist() == [6 * 2 * 3, 16 * 2 * 3]
        assert counts.coords['roi'].values.tolist() == [0, 1]

    def test_spectra_and_totals_carry_detector_area_with_pixel_area(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram(value=2)
        bounds, masks = self.make_bounds_and_masks(metadata)
        weights = make_weights(histogram, value=4.0)
        weights.unit = 'mm**2'

        area = roi_detector_size(weights, bounds, masks)
        spectra = roi_spectra(histogram, area, bounds, masks)
        counts = roi_counts_in_range(spectra, None)

        # 3x2 rectangle and 4x4 polygon, 4 mm² each
        assert sc.identical(
            area.data, sc.array(dims=['roi'], values=[24.0, 64.0], unit='mm**2')
        )
        assert sc.identical(spectra.coords['detector_area'], area.data)
        assert sc.identical(counts.coords['detector_area'], area.data)
        assert 'detector_pixels' not in counts.coords

    def test_detector_size_rejects_weights_neither_counts_nor_area(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram(value=2)
        bounds, masks = self.make_bounds_and_masks(metadata)
        weights = make_weights(histogram)
        weights.unit = 'm'

        with pytest.raises(ValueError, match='got unit m'):
            roi_detector_size(weights, bounds, masks)

    def test_counts_per_detector_pixel_match_pixel_weighted_image_across_gaps(self):
        metadata = make_screen_metadata_from_edges()
        bounds, masks = self.make_bounds_and_masks(metadata)
        # Column x=3 has no detector pixels, column x=4 has two. Both ROIs cover
        # column 3; the rectangle also covers column 4.
        # Uniform rate of 5 counts per detector pixel and tof bin
        histogram = make_uniform_histogram(value=5)
        weights = make_weights(histogram)
        weights.values[:, 3] = 0.0
        weights.values[:, 4] = 2.0
        histogram.values *= weights.values.astype(int)[:, :, np.newaxis]
        weighted_image = histogram.sum('tof') / weights

        pixels = roi_detector_size(weights, bounds, masks)
        counts = roi_counts_in_range(
            roi_spectra(histogram, pixels, bounds, masks), None
        )
        per_pixel = counts / counts.coords['detector_pixels']

        assert pixels.values.tolist() == [2 * (1 + 0 + 2), 4 * (3 + 0)]
        assert per_pixel.values.tolist() == [15.0, 15.0]
        assert weighted_image['y', 2]['x', 2].value == 15.0
        assert weighted_image['y', 2]['x', 4].value == 15.0

    def test_integrated_counts_cover_only_the_range_filter(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()
        bounds, masks = self.make_bounds_and_masks(metadata)
        pixels = roi_detector_size(make_weights(histogram), bounds, masks)
        spectra = roi_spectra(histogram, pixels, bounds, masks)

        # tof bins are 10000 ns wide; keep the first two
        low = sc.scalar(0, unit='ns')
        high = sc.scalar(20000, unit='ns')
        counts = roi_counts_in_range(spectra, (low, high))

        assert counts.values.tolist() == [6 * 2, 16 * 2]
        assert sc.identical(
            counts.coords['spectral_range_low'], sc.scalar(0.0, unit='ns')
        )
        assert sc.identical(
            counts.coords['spectral_range_high'], sc.scalar(20000.0, unit='ns')
        )

    def test_no_rois_give_empty_outputs(self):
        histogram = make_uniform_histogram()
        bounds, masks = ROIRectangleBounds({}), ROIPolygonMasks({})

        pixels = roi_detector_size(make_weights(histogram), bounds, masks)
        counts = roi_counts_in_range(
            roi_spectra(histogram, pixels, bounds, masks), None
        )

        assert pixels.sizes == {'roi': 0}
        assert pixels.dtype == 'float64'
        assert counts.sizes == {'roi': 0}
        assert counts.coords['detector_pixels'].sizes == {'roi': 0}
        assert counts.coords['detector_pixels'].unit == 'dimensionless'

    def test_roi_outside_the_image_has_no_detector_pixels(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()
        outside = RectangleROI(
            x=Interval(min=20.0, max=30.0, unit='m'),
            y=Interval(min=20.0, max=30.0, unit='m'),
        )
        bounds = precompute_roi_rectangle_bounds(
            metadata,
            ROIRectangleRequest(RectangleROI.to_concatenated_data_array({0: outside})),
        )
        masks = ROIPolygonMasks({})

        pixels = roi_detector_size(make_weights(histogram), bounds, masks)

        assert pixels.values.tolist() == [0]

    def test_spectra_reject_detector_pixels_for_other_rois(self):
        metadata = make_screen_metadata_from_edges()
        histogram = make_uniform_histogram()
        bounds, masks = self.make_bounds_and_masks(metadata)
        pixels = roi_detector_size(make_weights(histogram), bounds, masks)
        other_rois = ROIDetectorSize(pixels.assign_coords(roi=pixels.coords['roi'] + 1))

        with pytest.raises(ValueError, match='disagree on the ROIs'):
            roi_spectra(histogram, other_rois, bounds, masks)


class TestDetectorPixelsOnGeometricProjection:
    """Detector pixel count per ROI from the weights of a geometric projector.

    The image is one row of six 1 m wide image pixels. Two position-noise
    replicas place the detector pixels as follows (x in m, y = 0.5 m):

    ============  =========  =========  ===============================
    pixel         replica 0  replica 1  image pixel (replica 0, 1)
    ============  =========  =========  ===============================
    0             0.5        0.5        0, 0
    1             1.5        1.5        1, 1
    2             0.9        1.1        0, 1
    3             4.5        4.5        4, 4
    4             5.5        5.5        5, 5
    5             10.0       10.0       off the image
    6             5.9        6.1        5, off the image
    ============  =========  =========  ===============================

    Image pixels 2 and 3 form a gap without detector pixels.
    """

    @pytest.fixture
    def projector(self) -> GeometricProjector:
        x = sc.array(
            dims=['replica', 'detector_number'],
            values=[
                [0.5, 1.5, 0.9, 4.5, 5.5, 10.0, 5.9],
                [0.5, 1.5, 1.1, 4.5, 5.5, 10.0, 6.1],
            ],
            unit='m',
        )
        coords = sc.DataGroup(y=sc.full_like(x, 0.5), x=x)
        edges = sc.DataGroup(
            y=sc.linspace('y', 0.0, 1.0, 2, unit='m'),
            x=sc.linspace('x', 0.0, 6.0, 7, unit='m'),
        )
        return GeometricProjector(coords, edges)

    @staticmethod
    def count(projector: GeometricProjector, *x_ranges: tuple[float, float]):
        rectangles = {
            idx: RectangleROI(
                x=Interval(min=low, max=high, unit='m'),
                y=Interval(min=0.0, max=1.0, unit='m'),
            )
            for idx, (low, high) in enumerate(x_ranges)
        }
        bounds = precompute_roi_rectangle_bounds(
            projector.screen_metadata,
            ROIRectangleRequest(RectangleROI.to_concatenated_data_array(rectangles)),
        )
        weights = PixelWeights(projector.compute_weights())
        return roi_detector_size(weights, bounds, ROIPolygonMasks({}))

    def test_full_image_counts_detector_pixels_on_the_image(self, projector):
        pixels = self.count(projector, (0.0, 6.0))

        # 6 pixels of replica 0 and 5 of replica 1 land on the image
        assert pixels.values.tolist() == [5.5]
        assert pixels.dtype == 'float64'
        assert pixels.unit == 'dimensionless'

    def test_small_roi_can_count_a_fraction_of_a_detector_pixel(self, projector):
        pixels = self.count(projector, (0.0, 1.0), (5.0, 6.0))

        # Pixel 2 is in image pixel 0 in one replica, pixel 6 in image pixel 5
        assert pixels.values.tolist() == [1.5, 1.5]

    def test_image_pixels_in_a_gap_count_nothing(self, projector):
        pixels = self.count(projector, (2.0, 4.0), (1.0, 5.0), (1.0, 2.0), (4.0, 5.0))

        gap, across_gap, left_of_gap, right_of_gap = pixels.values.tolist()
        assert gap == 0.0
        assert across_gap == left_of_gap + right_of_gap == 2.5
