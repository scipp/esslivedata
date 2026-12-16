# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import pytest
import scipp as sc
from ess.reduce.live import raw

from ess.livedata.core.timestamp import Timestamp
from ess.livedata.workflows.area_detector_view import AreaDetectorView


class TestAreaDetectorViewFactory:
    def test_view_factory_returns_callable(self):
        factory = AreaDetectorView.view_factory()
        workflow = factory('detector')
        assert isinstance(workflow, AreaDetectorView)

    def test_view_factory_with_transform(self):
        def downsample(da: sc.DataArray, source_name: str) -> sc.DataArray:
            assert source_name == 'detector'
            da = da.fold(dim='dim_0', sizes={'dim_0': 4, 'y_bin': 2})
            da = da.fold(dim='dim_1', sizes={'dim_1': 4, 'x_bin': 2})
            return da

        factory = AreaDetectorView.view_factory(
            transform=downsample,
            reduction_dim=['y_bin', 'x_bin'],
        )
        workflow = factory('detector')

        frame = sc.DataArray(sc.ones(dims=['dim_0', 'dim_1'], shape=[8, 8]))
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        assert result['cumulative'].shape == (4, 4)
        assert result['current'].shape == (4, 4)


class TestAreaDetectorView:
    def test_accumulate_and_finalize(self):
        logical_view = raw.LogicalView(
            transform=lambda da: da,
            input_sizes={'y': 4, 'x': 4},
        )
        workflow = AreaDetectorView(logical_view)

        frame = sc.DataArray(sc.ones(dims=['y', 'x'], shape=[4, 4]))
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )

        result = workflow.finalize()

        assert 'cumulative' in result
        assert 'current' in result
        assert result['cumulative'].shape == (4, 4)
        assert 'time' in result['current'].coords

    def test_current_is_delta(self):
        logical_view = raw.LogicalView(
            transform=lambda da: da,
            input_sizes={'y': 4, 'x': 4},
        )
        workflow = AreaDetectorView(logical_view)

        frame1 = sc.DataArray(sc.ones(dims=['y', 'x'], shape=[4, 4]))
        frame2 = sc.DataArray(sc.ones(dims=['y', 'x'], shape=[4, 4]) * 2)

        workflow.accumulate(
            {'detector': frame1},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.finalize()

        workflow.accumulate(
            {'detector': frame2},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result2 = workflow.finalize()

        assert sc.identical(result2['current'].data, frame2.data.astype('float32'))
        expected_cumulative = frame1.data + frame2.data
        assert sc.identical(
            result2['cumulative'].data, expected_cumulative.astype('float32')
        )

    @pytest.mark.parametrize('dtype', ['int32', 'int64', 'float32'])
    def test_publishes_single_precision_images(self, dtype: str):
        workflow = AreaDetectorView.view_factory()('detector')
        frame = sc.DataArray(
            sc.ones(dims=['y', 'x'], shape=[4, 4], unit='counts', dtype=dtype)
        )
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )

        result = workflow.finalize()

        assert result['cumulative'].dtype == 'float32'
        assert result['current'].dtype == 'float32'

    def test_current_is_exact_when_cumulative_exceeds_single_precision(self):
        workflow = AreaDetectorView.view_factory()('detector')

        def frame(value: int) -> sc.DataArray:
            return sc.DataArray(
                sc.full(dims=['y', 'x'], shape=[1, 1], value=value, dtype='int64')
            )

        # 2**24 is the last point up to which float32 holds every integer.
        for value in (2**24, 1):
            workflow.accumulate(
                {'detector': frame(value)},
                start_time=Timestamp.from_ns(1000),
                end_time=Timestamp.from_ns(2000),
            )
            result = workflow.finalize()

        assert result['current'].values.item() == 1

    def test_restarts_on_incompatible_image_structure(self):
        """An upstream reconfiguration (changed coords) restarts accumulation."""
        logical_view = raw.LogicalView(
            transform=lambda da: da,
            input_sizes={'y': 4, 'x': 4},
        )
        workflow = AreaDetectorView(logical_view)

        def frame(x_offset: float) -> sc.DataArray:
            return sc.DataArray(
                sc.ones(dims=['y', 'x'], shape=[4, 4]),
                coords={
                    'x': sc.arange('x', 4, dtype='float64') + x_offset,
                    'y': sc.arange('y', 4, dtype='float64'),
                },
            )

        workflow.accumulate(
            {'detector': frame(0.0)},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.finalize()

        # Same shape, shifted coordinate -> += would raise; must restart instead.
        workflow.accumulate(
            {'detector': frame(9.0)},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result = workflow.finalize()

        # Cumulative reflects only the new accumulation, on the new coords.
        assert sc.identical(result['cumulative'].coords['x'], frame(9.0).coords['x'])
        expected = frame(9.0).data.astype('float32')
        assert sc.identical(result['cumulative'].data, expected)
        # Delta baseline was reset, so current is the full new cumulative.
        assert sc.identical(result['current'].data, expected)

        # Subsequent matching frames accumulate normally (not stuck).
        workflow.accumulate(
            {'detector': frame(9.0)},
            start_time=Timestamp.from_ns(3000),
            end_time=Timestamp.from_ns(4000),
        )
        result = workflow.finalize()
        assert sc.identical(result['cumulative'].data, expected + expected)

    def test_clear_resets_state(self):
        logical_view = raw.LogicalView(
            transform=lambda da: da,
            input_sizes={'y': 4, 'x': 4},
        )
        workflow = AreaDetectorView(logical_view)

        frame = sc.DataArray(sc.ones(dims=['y', 'x'], shape=[4, 4]))
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.finalize()

        workflow.clear()

        with pytest.raises(RuntimeError, match="finalize called without"):
            workflow.finalize()

    def test_finalize_without_accumulate_raises(self):
        logical_view = raw.LogicalView(
            transform=lambda da: da,
            input_sizes={'y': 4, 'x': 4},
        )
        workflow = AreaDetectorView(logical_view)

        with pytest.raises(RuntimeError, match="finalize called without"):
            workflow.finalize()


def _bounds(da: sc.DataArray) -> tuple[int, int]:
    return da.coords['start_time'].value, da.coords['time'].value


class TestAreaDetectorViewWindowBounds:
    """The 'current' output must carry the bounds of the window it covers.

    The dashboard derives freshness/lag and counts-per-second normalization from
    start_time/time, and Job._add_time_coords deliberately leaves outputs that
    set their own time coords alone.
    """

    @pytest.fixture
    def workflow(self) -> AreaDetectorView:
        return AreaDetectorView(
            raw.LogicalView(transform=lambda da: da, input_sizes={'y': 4, 'x': 4})
        )

    @pytest.fixture
    def frame(self) -> sc.DataArray:
        return sc.DataArray(sc.ones(dims=['y', 'x'], shape=[4, 4]))

    def test_current_carries_bounds_of_accumulated_window(self, workflow, frame):
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )

        current = workflow.finalize()['current']

        assert _bounds(current) == (1000, 2000)

    def test_bounds_span_all_accumulates_of_the_window(self, workflow, frame):
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(3000),
            end_time=Timestamp.from_ns(4000),
        )

        assert _bounds(workflow.finalize()['current']) == (1000, 4000)

    def test_bounds_reset_between_finalize_cycles(self, workflow, frame):
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.finalize()

        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(5000),
            end_time=Timestamp.from_ns(6000),
        )

        assert _bounds(workflow.finalize()['current']) == (5000, 6000)

    def test_bounds_reset_after_clear(self, workflow, frame):
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.clear()

        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(7000),
            end_time=Timestamp.from_ns(8000),
        )

        assert _bounds(workflow.finalize()['current']) == (7000, 8000)

    def test_bounds_restart_with_incompatible_image_structure(self, workflow):
        def frame(x_offset: float) -> sc.DataArray:
            return sc.DataArray(
                sc.ones(dims=['y', 'x'], shape=[4, 4]),
                coords={
                    'x': sc.arange('x', 4, dtype='float64') + x_offset,
                    'y': sc.arange('y', 4, dtype='float64'),
                },
            )

        workflow.accumulate(
            {'detector': frame(0.0)},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        # Shifted coordinate -> accumulation restarts, and so does the window.
        workflow.accumulate(
            {'detector': frame(9.0)},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )

        assert _bounds(workflow.finalize()['current']) == (2000, 3000)

    def test_cumulative_has_no_time_coords(self, workflow, frame):
        """Job._add_time_coords stamps the job-level range on 'cumulative'."""
        workflow.accumulate(
            {'detector': frame},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )

        cumulative = workflow.finalize()['cumulative']

        assert 'start_time' not in cumulative.coords
        assert 'time' not in cumulative.coords
