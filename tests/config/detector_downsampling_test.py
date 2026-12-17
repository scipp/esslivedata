# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from structlog.testing import capture_logs

from ess.livedata.config.detector_downsampling import (
    DetectorDownsampling,
    resolve_downsampling,
)


def square_grid(side: int, first_id: int = 0) -> sc.Variable:
    return sc.arange(
        'detector_number', first_id, first_id + side * side, unit=None
    ).fold(dim='detector_number', sizes={'dim_0': side, 'dim_1': side})


def resolve(
    declared: sc.Variable | None,
    *,
    resolution: int = 512,
    max_source_resolution: int = 4096,
) -> DetectorDownsampling:
    return resolve_downsampling('det', resolution, max_source_resolution, declared)


def resolve_fixed(
    declared: sc.Variable | None, resolution: dict[str, int]
) -> DetectorDownsampling:
    return resolve_downsampling('det', resolution, None, declared)


def grid(sizes: dict[str, int], first_id: int = 0) -> sc.Variable:
    """A row-major enumeration of a grid of the given sizes."""
    n = int(np.prod(list(sizes.values())))
    return sc.arange('detector_number', first_id, first_id + n, unit=None).fold(
        dim='detector_number', sizes=sizes
    )


class TestTargetGrid:
    def test_is_a_square_zero_based_enumeration_of_the_target_resolution(self) -> None:
        # Ids the preprocessor produces are 0-based indices into this grid.
        grid = resolve(square_grid(4096)).grid
        assert grid.sizes == {'dim_0': 512, 'dim_1': 512}
        assert grid.min().value == 0
        assert grid.max().value == 512 * 512 - 1

    def test_does_not_depend_on_the_declared_grid(self) -> None:
        assert sc.identical(resolve(square_grid(4096)).grid, resolve(None).grid)

    def test_keeps_the_declared_dimension_names(self) -> None:
        # The coarse grid is the same detector, so an instrument that names its
        # axes gets them back and needs no rename in its view transform.
        declared = sc.arange('detector_number', 1024 * 1024, unit=None).fold(
            dim='detector_number', sizes={'x': 1024, 'y': 1024}
        )
        assert resolve(declared).grid.sizes == {'x': 512, 'y': 512}


def fast_first_grid(side: int, first_id: int = 0) -> sc.Variable:
    """A grid enumerated as ``first_id + dim_0 + side * dim_1``."""
    ids = np.arange(first_id, first_id + side * side).reshape(side, side).T
    return sc.array(dims=['dim_0', 'dim_1'], values=np.ascontiguousarray(ids))


class TestSlowAxis:
    def test_target_grid_lists_the_slow_axis_first(self) -> None:
        # The remap takes 'id // side' as the slow index, so the target grid
        # has to name that axis first. ODIN's Timepix3 makes dim_1 the slow one.
        downsampling = resolve(fast_first_grid(4096, first_id=1))

        assert downsampling.first_id == 1
        assert downsampling.grid.dims == ('dim_1', 'dim_0')

    def test_target_grid_keeps_the_declared_order_when_the_first_axis_is_slow(
        self,
    ) -> None:
        assert resolve(square_grid(4096)).grid.dims == ('dim_0', 'dim_1')


class TestIdBase:
    def test_is_taken_from_the_declared_grid(self) -> None:
        # Detectors disagree on where they start counting, and assuming wrong
        # corrupts the inferred source resolution rather than merely shifting
        # the image, so the base is read rather than assumed.
        assert resolve(square_grid(4096, first_id=1)).first_id == 1

    def test_is_assumed_zero_with_a_warning_when_no_file_was_read(self) -> None:
        with capture_logs() as logs:
            downsampling = resolve(None)

        assert downsampling.first_id == 0
        assert any(e['event'] == 'downsampling_without_geometry' for e in logs)


class TestNonPowerOfTwoResolutions:
    """Only the ratio has to be a power of two, not the resolutions."""

    def test_accepts_a_panel_and_target_that_are_not_powers_of_two(self) -> None:
        downsampling = resolve(
            square_grid(1000), resolution=250, max_source_resolution=4000
        )
        assert downsampling.grid.sizes == {'dim_0': 250, 'dim_1': 250}


class TestInferredReadout:
    def test_is_inferred_up_to_the_configured_maximum(self) -> None:
        downsampling = resolve(square_grid(1024))
        assert downsampling.inferred
        assert downsampling.max_source_shape == (4096, 4096)


class TestFixedReadout:
    """A mapping of target sizes: the declared grid is the source layout."""

    def test_max_source_shape_is_the_declared_grid(self) -> None:
        declared = grid({'panel': 3, 'y': 8, 'x': 6}, first_id=1)
        downsampling = resolve_fixed(declared, {'y': 4, 'x': 2})
        assert not downsampling.inferred
        assert downsampling.max_source_shape == (3, 8, 6)
        assert downsampling.first_id == 1

    def test_dims_not_listed_keep_their_full_size(self) -> None:
        declared = grid({'panel': 3, 'y': 8, 'x': 6})
        downsampling = resolve_fixed(declared, {'y': 4, 'x': 2})
        assert downsampling.grid.sizes == {'panel': 3, 'y': 4, 'x': 2}
        assert downsampling.grid.dims == ('panel', 'y', 'x')
        assert downsampling.grid.min().value == 0
        assert downsampling.grid.max().value == 3 * 4 * 2 - 1

    def test_accepts_any_integer_ratio(self) -> None:
        # Nothing is inferred, so the power-of-two rule does not apply.
        downsampling = resolve_fixed(grid({'y': 1000, 'x': 1000}), {'y': 200})
        assert downsampling.grid.sizes == {'y': 200, 'x': 1000}

    def test_target_grid_lists_the_slow_axis_first(self) -> None:
        downsampling = resolve_fixed(fast_first_grid(8, first_id=1), {'dim_0': 4})
        assert downsampling.grid.dims == ('dim_1', 'dim_0')
        assert downsampling.max_source_shape == (8, 8)

    def test_requires_a_declared_grid(self) -> None:
        # There is nothing to infer from, and assuming a layout would scramble
        # the image with nothing to notice it by.
        with pytest.raises(ValueError, match='none is declared'):
            resolve_fixed(None, {'y': 4})

    def test_rejects_a_size_that_does_not_divide_the_declared_one(self) -> None:
        with pytest.raises(ValueError, match='divide'):
            resolve_fixed(grid({'y': 1000, 'x': 1000}), {'y': 300})

    def test_rejects_unknown_dims(self) -> None:
        with pytest.raises(ValueError, match='along'):
            resolve_fixed(grid({'y': 8, 'x': 8}), {'z': 4})

    def test_rejects_a_non_contiguous_grid(self) -> None:
        declared = grid({'panel': 2, 'y': 4, 'x': 4}).copy()
        declared.values[1, 2, 3] += 1000
        with pytest.raises(ValueError, match='contiguously'):
            resolve_fixed(declared, {'y': 2})

    def test_rejects_a_grid_enumerated_in_neither_dim_order(self) -> None:
        # (panel, y, x) enumerated with y fastest: neither the declared order
        # nor its reverse, so reading ids as row-major indices would scramble.
        ids = np.arange(2 * 4 * 6).reshape(2, 6, 4).transpose(0, 2, 1)
        declared = sc.array(dims=['panel', 'y', 'x'], values=ids.copy())
        with pytest.raises(ValueError, match='contiguously'):
            resolve_fixed(declared, {'y': 2})


class TestDeclaredGridRejections:
    """The layout the remap assumes, checked while the file is in memory."""

    def test_rejects_a_non_square_grid(self) -> None:
        declared = sc.arange('detector_number', 4096 * 2048, unit=None).fold(
            dim='detector_number', sizes={'dim_0': 4096, 'dim_1': 2048}
        )
        with pytest.raises(ValueError, match='square'):
            resolve(declared)

    def test_rejects_a_side_the_target_does_not_tile(self) -> None:
        with pytest.raises(ValueError, match='power of two'):
            resolve(square_grid(1000))

    def test_rejects_a_side_tiled_by_a_ratio_that_is_not_a_power_of_two(self) -> None:
        # 1000 = 200 * 5 tiles cleanly, but 200 doubled never reaches 1000, so
        # the preprocessor could not infer this source however well it tiles.
        with pytest.raises(ValueError, match='power of two'):
            resolve(square_grid(1000), resolution=200, max_source_resolution=1600)

    def test_rejects_a_side_above_the_configured_maximum(self) -> None:
        # max_source_resolution is meant to be what the hardware can read out, so a
        # file declaring more than that means one of the two is wrong.
        with pytest.raises(ValueError, match='at most'):
            resolve(square_grid(4096), max_source_resolution=2048)

    def test_rejects_ids_that_enumerate_by_tile(self) -> None:
        # The remap inverts 'id = slow * side + fast'. A file enumerating the
        # grid in 512x512 tiles would scramble the image with nothing to notice
        # it by.
        side, tile = 1024, 512
        ids = np.arange(side * side, dtype='int64').reshape(
            side // tile, side // tile, tile, tile
        )
        declared = sc.array(
            dims=['dim_0', 'dim_1'],
            values=ids.transpose(0, 2, 1, 3).reshape(side, side),
        )
        with pytest.raises(ValueError, match='contiguously'):
            resolve(declared)

    def test_rejects_ids_with_gaps(self) -> None:
        declared = square_grid(1024).copy()
        declared.values[3, 7] += 1_000_000
        with pytest.raises(ValueError, match='contiguously'):
            resolve(declared)
