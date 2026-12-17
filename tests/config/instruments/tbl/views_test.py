# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Tests for TBL logical detector views."""

import warnings

import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from ess.reduce.nexus.types import (
    EmptyDetector,
    Filename,
    NeXusName,
    SampleRun,
    TransformationOverrides,
)
from ess.reduce.nexus.workflow import GenericNeXusWorkflow
from scipp.testing import assert_identical

from ess.livedata.config.instruments.tbl.views import name_image_dims
from ess.livedata.preprocessors.detector_data import get_nexus_geometry_filename
from tests.helpers.logical_view import project_pixels

# The views show each detector as seen from the sample, looking downstream along
# the beam (+z). NeXus y points up and x points left, so screen-right is -x.


# The geometry file carries no data, so scippnexus falls back to loading each
# component as a plain DataGroup, with pixel offsets on an unnamed dim.
@pytest.fixture(scope='module')
def multiblade() -> sc.DataArray:
    """Multiblade pixel offsets from the geometry file, through the view."""
    with (
        warnings.catch_warnings(),
        snx.File(get_nexus_geometry_filename('tbl')) as f,
    ):
        warnings.filterwarnings('ignore', 'Failed to load', UserWarning)
        dg = f['entry/instrument/multiblade'][()]
    pixels = sc.DataArray(
        sc.ones(sizes={'detector_number': dg['detector_number'].size}),
        coords={
            'detector_number': dg['detector_number'],
            **{
                axis: dg[f'{axis}_pixel_offset'].rename_dims(dim_0='detector_number')
                for axis in 'xyz'
            },
        },
    )
    return project_pixels('tbl', 'multiblade_detector_view', 'multiblade', pixels)


def _along(coord: sc.Variable, dim: str) -> np.ndarray:
    """Values of ``coord`` along ``dim``, which must be its only varying axis."""
    profile = coord[{d: 0 for d in coord.dims if d != dim}]
    assert_identical(coord, sc.broadcast(profile, sizes=coord.sizes))
    return profile.values


def test_multiblade_view_has_blade_wire_strip_dims(multiblade) -> None:
    assert multiblade.sizes == {'blade': 14, 'wire': 32, 'strip': 64}


def test_multiblade_blades_count_up_from_the_bottom(multiblade) -> None:
    # The blades are inclined, so y also varies along wire within each blade.
    y = multiblade.coords['y'].mean(['wire', 'strip'])
    assert np.all(np.diff(y.values) > 0)


def test_multiblade_wires_run_downstream_along_the_beam(multiblade) -> None:
    assert np.all(np.diff(_along(multiblade.coords['z'], 'wire')) > 0)


def test_multiblade_strips_run_left_to_right_looking_downstream(multiblade) -> None:
    # NeXus x points left when looking downstream, so x decreases left to right.
    assert np.all(np.diff(_along(multiblade.coords['x'], 'strip')) < 0)


def test_multiblade_detector_number_matches_documented_formula(multiblade) -> None:
    blade, wire, strip = np.indices((14, 32, 64))
    expected = 1 + 2048 * (13 - blade) + 64 * (31 - wire) + strip
    np.testing.assert_array_equal(multiblade.coords['detector_number'].values, expected)


def _lab_positions(source_name: str) -> sc.DataArray:
    """Lab-frame pixel positions of a detector bank, in the geometry file's shape.

    The distance along the beam is streamed and does not affect the orientation.
    """
    workflow = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    workflow[Filename[SampleRun]] = get_nexus_geometry_filename('tbl')
    workflow[NeXusName[snx.NXdetector]] = source_name
    workflow[TransformationOverrides[snx.NXdetector, SampleRun]] = {
        f'/entry/instrument/{source_name}/z_distance': sc.DataArray(
            sc.array(dims=['time'], values=[1.0], unit='m'),
            coords={'time': sc.datetimes(dims=['time'], values=[0], unit='ns')},
        )
    }
    detector = workflow.compute(EmptyDetector[SampleRun])
    position = detector.coords['position']
    return sc.DataArray(
        sc.ones(sizes=detector.sizes),
        coords={
            'detector_number': detector.coords['detector_number'],
            'x': position.fields.x,
            'y': position.fields.y,
        },
    )


def _assert_image_upright_as_seen_from_sample(image: sc.DataArray) -> None:
    vertical, horizontal = image.dims
    assert np.all(np.diff(image.coords['y'].mean(horizontal).values) > 0)
    assert np.all(np.diff(image.coords['x'].mean(vertical).values) < 0)


@pytest.mark.parametrize('source_name', ['he3_bank_0', 'he3_bank_1'])
def test_he3_geometry_file_still_draws_tubes_vertical(source_name: str) -> None:
    # Pins the known error that get_he3_detector_view corrects for. If this fails,
    # the geometry file was fixed: drop the rotation here and fix the view.
    pixels = _lab_positions(source_name).rename_dims(dim_0='tube', dim_1='pixel')
    assert np.all(np.diff(_along(pixels.coords['y'], 'pixel')) > 0)
    assert np.all(np.diff(_along(pixels.coords['x'], 'tube')) > 0)


@pytest.mark.parametrize('source_name', ['he3_bank_0', 'he3_bank_1'])
def test_he3_image_is_upright_as_seen_from_sample(source_name: str) -> None:
    # The geometry file misses a -90 degree rotation about the beam, see
    # get_he3_detector_view.
    pixels = _lab_positions(source_name)
    x, y = pixels.coords['x'], pixels.coords['y']
    pixels.coords['x'], pixels.coords['y'] = y, -x
    image = project_pixels('tbl', 'he3_detector_view', source_name, pixels)
    assert image.dims == ('tube', 'pixel')
    _assert_image_upright_as_seen_from_sample(image)
    # The first detector number is at the top right as seen from the sample, the
    # top left as seen from behind the detector.
    first = image.coords['detector_number'].min()
    assert_identical(image.coords['detector_number']['tube', -1]['pixel', -1], first)


def test_ngem_image_is_upright_as_seen_from_sample() -> None:
    image = project_pixels('tbl', 'ngem_detector_view', 'ngem', _lab_positions('ngem'))
    assert image.dims == ('y', 'x')
    _assert_image_upright_as_seen_from_sample(image)


@pytest.mark.parametrize(
    'grid_dims',
    [('y_pixel_offset', 'x_pixel_offset'), ('dim_1', 'dim_0')],
    ids=['nxdetector-artifact', 'positional'],
)
def test_timepix3_image_dims_are_y_x(grid_dims: tuple[str, str]) -> None:
    grid = sc.DataArray(sc.zeros(dims=grid_dims, shape=[2, 3]))
    assert name_image_dims(grid, 'timepix3').sizes == {'y': 2, 'x': 3}
