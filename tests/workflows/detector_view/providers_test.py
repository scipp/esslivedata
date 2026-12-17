# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for Sciline provider functions."""

import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import NeXusTransformation, SampleRun
from scippnexus import NXdetector

from ess.livedata.config.spectral_coords import (
    SPECTRAL_RANGE_HIGH_COORD,
    SPECTRAL_RANGE_LOW_COORD,
)
from ess.livedata.workflows.detector_view.projectors import LogicalProjector
from ess.livedata.workflows.detector_view.providers import (
    accumulated_histogram,
    compute_detector_histogram,
    counts_in_range,
    counts_total,
    detector_geometry,
    detector_image,
)
from ess.livedata.workflows.detector_view.types import (
    DETECTOR_TRANSFORM,
    SAMPLE_POSITION,
    AccumulatedHistogram,
    Cumulative,
    Current,
    DetectorHistogram,
    PixelWeights,
    UsePixelWeighting,
)
from ess.livedata.workflows.detector_view.workflow import (
    add_logical_projection,
    create_base_workflow,
)

from .utils import (
    make_fake_empty_detector,
    make_fake_nexus_detector_data,
    make_logical_transform,
)


class TestCreateBaseWorkflow:
    """Tests for create_base_workflow function."""

    def test_creates_workflow_with_various_configurations(self):
        """Test workflow creation with different parameter combinations."""
        bins = sc.linspace('event_time_offset', 0, 100000, 11, unit='ns')

        # With required params only
        wf1 = create_base_workflow(bins=bins)
        assert wf1 is not None

        # With histogram slice
        histogram_slice = (sc.scalar(10000, unit='ns'), sc.scalar(50000, unit='ns'))
        wf2 = create_base_workflow(bins=bins, histogram_slice=histogram_slice)
        assert wf2 is not None

        # With logical projection added
        def identity(da: sc.DataArray) -> sc.DataArray:
            return da

        wf3 = create_base_workflow(bins=bins)
        add_logical_projection(wf3, transform=identity)
        assert wf3 is not None


class TestComputeDetectorHistogram:
    """Tests for compute_detector_histogram function."""

    def test_histogram_from_screen_binned_events(self):
        """Test histogramming screen-binned events."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')

        # Use LogicalProjector with a fold transform
        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=None,
        )

        assert 'event_time_offset' in result.dims
        assert result.sizes['event_time_offset'] == 10
        assert result.sizes['y'] == 4
        assert result.sizes['x'] == 4

    def test_histogram_with_reduction_dim(self):
        """Test histogramming with reduction dimension."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4, n_events_per_pixel=10)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')
        transform = make_logical_transform(4, 4)

        projector = LogicalProjector(transform=transform, reduction_dim='y')
        screen_binned = projector.project_events(sc.values(data))

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=None,
        )

        # Should have x and event_time_offset dims, y was reduced
        assert 'event_time_offset' in result.dims
        assert 'x' in result.dims
        assert 'y' not in result.dims

    def test_histogram_preserves_user_dim_and_unit(self):
        """Test that output has user's dimension name and unit."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        # Bins with user's dimension name (time_of_arrival) and unit (ms)
        bins = sc.linspace('time_of_arrival', 0, 71, 11, unit='ms')

        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=None,
        )

        # Output should have user's dimension name and unit
        assert 'time_of_arrival' in result.dims
        assert 'event_time_offset' not in result.dims
        assert result.coords['time_of_arrival'].unit == 'ms'
        assert sc.allclose(result.coords['time_of_arrival'], bins)

    def test_geometry_stamped_as_reset_coord_when_provided(self):
        """A non-None geometry is stamped so the accumulator can reset on a move."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')
        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))
        geometry = sc.spatial.translation(value=[0.0, 0.0, 5.0], unit='m')

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=geometry,
            sample=None,
        )

        assert DETECTOR_TRANSFORM in result.coords
        assert sc.identical(result.coords[DETECTOR_TRANSFORM], geometry)

    def test_geometry_none_stamps_no_coord(self):
        """File-less TOA sources leave no reset coord on the output."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')
        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=None,
        )

        assert DETECTOR_TRANSFORM not in result.coords
        assert SAMPLE_POSITION not in result.coords

    def test_sample_position_stamped_as_reset_coord_when_provided(self):
        """Wavelength views reset on a sample move, since it shifts Ltotal."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')
        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))
        sample = sc.vector([0.0, 0.0, 0.2], unit='m')

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=sample,
        )

        assert sc.identical(result.coords[SAMPLE_POSITION], sample)

    def test_histogram_is_int32(self):
        """The accumulated histogram is the dominant memory cost, so it is int32."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        bins = sc.linspace('event_time_offset', 0, 71_000_000, 11, unit='ns')
        transform = make_logical_transform(4, 4)
        projector = LogicalProjector(transform=transform, reduction_dim=None)
        screen_binned = projector.project_events(sc.values(data))

        result = compute_detector_histogram(
            screen_binned_events=screen_binned,
            bins=bins,
            event_coord='event_time_offset',
            geometry=None,
            sample=None,
        )

        assert result.dtype == 'int32'
        assert result.sum().value == screen_binned.bins.size().sum().value


class TestDetectorGeometry:
    """Tests for the detector_geometry provider."""

    def test_spatial_transform_is_exposed_as_reset_signal(self):
        """A real placement transform becomes the geometry signal."""
        transform = sc.spatial.translation(value=[0.0, 0.0, 5.0], unit='m')
        result = detector_geometry(
            NeXusTransformation[NXdetector, SampleRun](value=transform)
        )
        assert sc.identical(result, transform)

    def test_identity_sentinel_yields_none(self):
        """A detector with no depends_on chain (scalar sentinel) has no signal."""
        sentinel = sc.scalar(1)  # essreduce identity placeholder
        result = detector_geometry(
            NeXusTransformation[NXdetector, SampleRun](value=sentinel)
        )
        assert result is None


class TestAccumulatedHistogramProvider:
    """Tests for the accumulated_histogram generic provider."""

    def test_accumulated_histogram_identity(self):
        """Test that accumulated_histogram returns input unchanged."""
        data = sc.DataArray(
            sc.ones(dims=['y', 'x', 'tof'], shape=[4, 4, 10], unit='counts')
        )

        result = accumulated_histogram(DetectorHistogram(data))

        assert sc.identical(result, data)


class TestLogicalProjector:
    """Tests for LogicalProjector.project_events() and get_screen_metadata()."""

    @pytest.mark.parametrize(
        ('reduction_dim', 'expected_coords', 'expected_sizes'),
        [
            (None, ['y', 'x'], {'y': 4, 'x': 4}),
            ('y', ['x'], {'x': 4}),
            (['y', 'x'], [], {}),
        ],
        ids=['no_reduction', 'single_reduction', 'multiple_reduction'],
    )
    def test_get_screen_metadata_excludes_reduced_dims(
        self, reduction_dim, expected_coords, expected_sizes
    ):
        """Test that get_screen_metadata excludes reduced dimensions."""
        empty_detector = make_fake_empty_detector(y_size=4, x_size=4)
        transform = make_logical_transform(4, 4)

        projector = LogicalProjector(transform=transform, reduction_dim=reduction_dim)

        metadata = projector.get_screen_metadata(empty_detector)
        assert list(metadata.coords.keys()) == expected_coords
        assert metadata.sizes == expected_sizes
        # Logical projections typically don't have edges
        for coord in expected_coords:
            assert metadata.coords[coord] is None

    def test_fold_transform(self):
        """Test that fold transform reshapes detector data."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4)
        transform = make_logical_transform(4, 4)

        projector = LogicalProjector(transform=transform, reduction_dim=None)
        result = projector.project_events(sc.values(data))

        assert 'y' in result.dims
        assert 'x' in result.dims
        assert 'detector_number' not in result.dims
        assert result.sizes['y'] == 4
        assert result.sizes['x'] == 4

    def test_reduction_dim_concatenates_events(self):
        """Test that reduction_dim concatenates events along specified dim."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4, n_events_per_pixel=10)
        transform = make_logical_transform(4, 4)

        projector = LogicalProjector(transform=transform, reduction_dim='y')
        result = projector.project_events(sc.values(data))

        # y dimension should be reduced
        assert 'y' not in result.dims
        assert 'x' in result.dims
        assert result.sizes['x'] == 4
        # Each x bin should have all events from that column
        assert result.bins.size().sum().value == 4 * 4 * 10

    def test_multiple_reduction_dims(self):
        """Test reduction over multiple dimensions."""
        data = make_fake_nexus_detector_data(y_size=4, x_size=4, n_events_per_pixel=10)
        transform = make_logical_transform(4, 4)

        projector = LogicalProjector(transform=transform, reduction_dim=['y', 'x'])
        result = projector.project_events(sc.values(data))

        # Both dimensions should be reduced - result is scalar with all events
        assert 'y' not in result.dims
        assert 'x' not in result.dims
        assert result.dims == ()
        assert result.bins.size().sum().value == 4 * 4 * 10

    @pytest.mark.parametrize(
        ('reduction_dim', 'reverse_dims'),
        [(None, ('y',)), (None, ('y', 'x')), ('y', ('x',))],
    )
    def test_reverse_dims_reverses_output_order(self, reduction_dim, reverse_dims):
        data = sc.values(make_fake_nexus_detector_data(y_size=3, x_size=4))
        transform = make_logical_transform(3, 4)
        plain = LogicalProjector(
            transform=transform, reduction_dim=reduction_dim
        ).project_events(data)

        result = LogicalProjector(
            transform=transform,
            reduction_dim=reduction_dim,
            reverse_dims=reverse_dims,
        ).project_events(data)

        assert result.sizes == plain.sizes
        for index in np.ndindex(*plain.shape):
            mirrored = tuple(
                n - 1 - i if dim in reverse_dims else i
                for dim, n, i in zip(plain.dims, plain.shape, index, strict=True)
            )
            at = dict(zip(plain.dims, index, strict=True))
            assert sc.identical(
                result[at], plain[dict(zip(plain.dims, mirrored, strict=True))]
            )

    def test_reverse_dims_reverses_dense_data(self):
        # Dense data takes the path used for the pixel weights.
        pixels = sc.DataArray(
            sc.arange('detector_number', 12.0, unit='counts'),
            coords={'detector_number': sc.arange('detector_number', 12, unit=None)},
        )
        projector = LogicalProjector(
            transform=make_logical_transform(3, 4),
            reduction_dim=None,
            reverse_dims=('y',),
        )
        result = projector.project_events(pixels)
        expected = np.arange(12.0).reshape(3, 4)[::-1]
        np.testing.assert_array_equal(result.values, expected)
        np.testing.assert_array_equal(
            result.coords['detector_number'].values, expected.astype(int)
        )

    @pytest.mark.parametrize('reverse_dims', [('z',), ('y',)])
    def test_reverse_dims_must_be_output_dims(self, reverse_dims):
        empty_detector = make_fake_empty_detector(y_size=4, x_size=4)
        data = sc.values(make_fake_nexus_detector_data(y_size=4, x_size=4))
        projector = LogicalProjector(
            transform=make_logical_transform(4, 4),
            reduction_dim='y',
            reverse_dims=reverse_dims,
        )
        with pytest.raises(ValueError, match='not an output dim'):
            projector.project_events(data)
        with pytest.raises(ValueError, match='not an output dim'):
            projector.compute_weights(empty_detector)

    @pytest.mark.parametrize(
        ('reduction_dim', 'pixels_per_image_pixel'), [(None, 1), ('y', 4)]
    )
    def test_weights_count_detector_pixels_without_pixel_area(
        self, reduction_dim, pixels_per_image_pixel
    ):
        empty_detector = make_fake_empty_detector(y_size=4, x_size=4)
        projector = LogicalProjector(
            transform=make_logical_transform(4, 4), reduction_dim=reduction_dim
        )

        weights = projector.compute_weights(empty_detector)

        assert weights.unit == 'dimensionless'
        np.testing.assert_array_equal(weights.values, pixels_per_image_pixel)

    @pytest.mark.parametrize(
        ('reduction_dim', 'pixels_per_image_pixel'), [(None, 1), ('y', 4)]
    )
    def test_weights_sum_detector_area_with_pixel_area(
        self, reduction_dim, pixels_per_image_pixel
    ):
        empty_detector = make_fake_empty_detector(y_size=4, x_size=4)
        projector = LogicalProjector(
            transform=make_logical_transform(4, 4), reduction_dim=reduction_dim
        )

        weights = projector.compute_weights(
            empty_detector, sc.scalar(250.0, unit='um**2')
        )

        assert weights.unit == 'mm**2'
        np.testing.assert_allclose(
            weights.values, pixels_per_image_pixel * 250e-6, rtol=1e-6
        )

    def test_weights_average_over_depth_dims(self):
        # 3D detector: x (4) by y (4) pixels in 2 planes one behind the other.
        empty_detector = make_fake_empty_detector(y_size=8, x_size=4)

        def transform(da: sc.DataArray) -> sc.DataArray:
            return da.fold(dim='detector_number', sizes={'plane': 2, 'y': 4, 'x': 4})

        projector = LogicalProjector(
            transform=transform, reduction_dim=['plane', 'y'], depth_dims=('plane',)
        )

        weights = projector.compute_weights(
            empty_detector, sc.scalar(2.0, unit='mm**2')
        )

        # The 4 pixels along y count, the 2 planes behind them share one face.
        assert weights.sizes == {'x': 4}
        np.testing.assert_allclose(weights.values, 4 * 2.0)

    def test_depth_dims_must_be_reduction_dims(self):
        with pytest.raises(ValueError, match='not reduction dims'):
            LogicalProjector(transform=None, reduction_dim='y', depth_dims=('x',))

    def test_reverse_dims_rejects_dim_with_coord(self):
        empty_detector = make_fake_empty_detector(y_size=4, x_size=4)

        def transform(da: sc.DataArray) -> sc.DataArray:
            folded = make_logical_transform(4, 4)(da)
            return folded.assign_coords(y=sc.arange('y', 4.0, unit='m'))

        projector = LogicalProjector(
            transform=transform, reduction_dim=None, reverse_dims=('y',)
        )
        with pytest.raises(ValueError, match='dimension coord'):
            projector.get_screen_metadata(empty_detector)


class TestDetectorImageProviders:
    """Tests for detector_image generic provider function."""

    def test_detector_image_sums_over_spectral_dim(self):
        """Test that detector_image produces 2D output."""
        # Create histogram - spectral dim is last
        data = sc.DataArray(
            sc.ones(
                dims=['y', 'x', 'event_time_offset'], shape=[4, 4, 10], unit='counts'
            ),
            coords={
                'event_time_offset': sc.linspace(
                    'event_time_offset', 0, 10, 11, unit='ms'
                )
            },
        )
        weights = PixelWeights(sc.ones(dims=['y', 'x'], shape=[4, 4], dtype='float32'))

        result = detector_image(
            histogram=AccumulatedHistogram[Cumulative](data),
            histogram_slice=None,
            weights=weights,
            use_weighting=UsePixelWeighting(False),
        )

        assert result.dims == ('y', 'x')
        assert result.sizes == {'y': 4, 'x': 4}
        # Each pixel should have sum of 10 spectral bins
        expected = sc.full(
            dims=['y', 'x'], shape=[4, 4], value=10.0, unit='counts', dtype='float32'
        )
        assert sc.allclose(result.data, expected)

    def test_detector_image_with_histogram_slice(self):
        """Test that histogram slicing is applied correctly."""
        # Create histogram with coordinate
        coord = sc.linspace('event_time_offset', 0, 100000, 11, unit='ns')
        data = sc.DataArray(
            sc.ones(
                dims=['y', 'x', 'event_time_offset'], shape=[4, 4, 10], unit='counts'
            ),
            coords={'event_time_offset': coord},
        )
        weights = PixelWeights(sc.ones(dims=['y', 'x'], shape=[4, 4], dtype='float32'))

        # Slice to first half
        histogram_slice = (sc.scalar(0, unit='ns'), sc.scalar(50000, unit='ns'))

        result = detector_image(
            histogram=AccumulatedHistogram[Current](data),
            histogram_slice=histogram_slice,
            weights=weights,
            use_weighting=UsePixelWeighting(False),
        )

        # Should only sum ~5 bins (0-50000 ns from 0-100000 ns range)
        assert result.dims == ('y', 'x')

    @pytest.mark.parametrize("use_weighting", [False, True])
    def test_detector_image_is_published_as_float32(self, use_weighting):
        """The image is cast on the way out to halve the da00 payload."""
        data = _int32_histogram(1, [4, 4, 10])
        weights = PixelWeights(sc.full(dims=['y', 'x'], shape=[4, 4], value=2.0))

        result = detector_image(
            histogram=AccumulatedHistogram[Cumulative](data),
            histogram_slice=None,
            weights=weights,
            use_weighting=UsePixelWeighting(use_weighting),
        )

        assert result.dtype == 'float32'
        expected = 5.0 if use_weighting else 10.0
        assert sc.allclose(
            result.data,
            sc.full(dims=['y', 'x'], shape=[4, 4], value=expected, unit='counts').to(
                dtype='float32'
            ),
        )


def _int32_histogram(value: int, shape: list[int]) -> sc.DataArray:
    return sc.DataArray(
        sc.full(
            dims=['y', 'x', 'event_time_offset'],
            shape=shape,
            value=value,
            unit='counts',
            dtype='int32',
        ),
        coords={
            'event_time_offset': sc.linspace(
                'event_time_offset', 0, 100000, shape[-1] + 1, unit='ns'
            )
        },
    )


class TestCountProviders:
    """Tests for count provider functions."""

    @pytest.mark.parametrize("mode", [Current, Cumulative])
    def test_counts_total(self, mode):
        """Test that counts_total sums all counts for both modes."""
        data = _int32_histogram(1, [4, 4, 10])

        result = counts_total(histogram=AccumulatedHistogram[mode](data))

        expected = sc.scalar(4 * 4 * 10, unit='counts', dtype='int64')
        assert sc.identical(result.data, expected)

    def test_counts_total_exceeding_int32_is_exact(self):
        """Only individual bins are bounded by int32, not their sum."""
        data = _int32_histogram(2**31 - 1, [2, 2, 2])

        result = counts_total(histogram=AccumulatedHistogram[Cumulative](data))

        assert result.value == 8 * (2**31 - 1)

    @pytest.mark.parametrize("mode", [Current, Cumulative])
    def test_counts_in_range_with_and_without_slice(self, mode):
        """Test counts_in_range with and without histogram slice for both modes."""
        data = _int32_histogram(1, [4, 4, 10])

        # Without slice - should count all bins
        result_no_slice = counts_in_range(
            histogram=AccumulatedHistogram[mode](data), histogram_slice=None
        )
        expected_all = sc.scalar(4 * 4 * 10, unit='counts', dtype='int64')
        assert sc.identical(result_no_slice.data, expected_all)

        # With slice to first half - should count approximately half
        histogram_slice = (sc.scalar(0, unit='ns'), sc.scalar(50000, unit='ns'))
        result_sliced = counts_in_range(
            histogram=AccumulatedHistogram[mode](data),
            histogram_slice=histogram_slice,
        )
        assert result_sliced.dims == ()
        assert result_sliced.data < expected_all

    @pytest.mark.parametrize(
        ("histogram_slice", "interval"),
        [
            (None, (0.0, 100000.0)),
            ((sc.scalar(15000, unit='ns'), sc.scalar(35000, unit='ns')), (1e4, 4e4)),
        ],
    )
    def test_outputs_summed_over_spectral_dim_carry_summed_interval(
        self, histogram_slice, interval
    ):
        data = _int32_histogram(1, [4, 4, 10])
        histogram = AccumulatedHistogram[Cumulative](data)
        weights = PixelWeights(sc.ones(dims=['y', 'x'], shape=[4, 4]))

        image = detector_image(
            histogram=histogram,
            histogram_slice=histogram_slice,
            weights=weights,
            use_weighting=UsePixelWeighting(True),
        )
        in_range = counts_in_range(histogram=histogram, histogram_slice=histogram_slice)
        total = counts_total(histogram=histogram)

        low, high = (sc.scalar(v, unit='ns') for v in interval)
        for result in (image, in_range):
            assert sc.identical(result.coords[SPECTRAL_RANGE_LOW_COORD], low)
            assert sc.identical(result.coords[SPECTRAL_RANGE_HIGH_COORD], high)
        assert sc.identical(
            total.coords[SPECTRAL_RANGE_LOW_COORD], sc.scalar(0.0, unit='ns')
        )
        assert sc.identical(
            total.coords[SPECTRAL_RANGE_HIGH_COORD], sc.scalar(100000.0, unit='ns')
        )
