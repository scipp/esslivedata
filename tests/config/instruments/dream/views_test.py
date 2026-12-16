# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for DREAM logical detector view transforms."""

import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import (
    EmptyDetector,
    Filename,
    NeXusDetectorName,
    SampleRun,
)
from ess.reduce.nexus.workflow import GenericNeXusWorkflow

from ess.livedata.config.instruments.dream.views import (
    get_mantle_front_layer,
    get_strip_view,
    get_wire_view,
    logical_detector_number,
)
from ess.livedata.preprocessors.detector_data import get_nexus_geometry_filename
from tests.helpers.logical_view import project_pixels

BANKS = [
    'mantle_detector',
    'endcap_backward_detector',
    'endcap_forward_detector',
    'high_resolution_detector',
    'sans_detector',
]
ENDCAPS = ['endcap_backward_detector', 'endcap_forward_detector']
CUBOID_BANKS = ['high_resolution_detector', 'sans_detector']


@pytest.fixture(scope='module')
def geometry() -> dict[str, sc.DataArray]:
    """Lab-frame pixel positions per bank in mm, sorted by ``detector_number``.

    The beam is along +z and the sample at the origin.
    """
    workflow = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    workflow[Filename[SampleRun]] = get_nexus_geometry_filename('dream')
    banks = {}
    for bank in BANKS:
        workflow[NeXusDetectorName] = bank
        detector = workflow.compute(EmptyDetector[SampleRun])
        banks[bank] = sc.DataArray(
            detector.coords['position']
            .to(unit='mm')
            .rename_dims(detector_number='pixel'),
            coords={
                'detector_number': detector.coords['detector_number'].rename_dims(
                    detector_number='pixel'
                )
            },
        )
    return banks


def _logical_positions(geometry: dict[str, sc.DataArray], bank: str) -> sc.Variable:
    number = logical_detector_number(bank)
    bank_geometry = geometry[bank]
    index = np.searchsorted(
        bank_geometry.coords['detector_number'].values, number.values
    )
    return sc.vectors(
        dims=number.dims, values=bank_geometry.data.values[index], unit='mm'
    )


def _steps(position: sc.Variable, dim: str) -> sc.Variable:
    return position[dim, 1:] - position[dim, :-1]


def _raw(bank: str) -> sc.DataArray:
    """Pixels sorted by ``detector_number``, with the id as the data value."""
    number = np.sort(logical_detector_number(bank).values.ravel())
    return sc.DataArray(sc.array(dims=['detector_number'], values=number))


@pytest.mark.parametrize('bank', BANKS)
def test_logical_ids_are_the_pixels_of_the_geometry(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    logical = np.sort(logical_detector_number(bank).values.ravel())
    np.testing.assert_array_equal(
        logical, geometry[bank].coords['detector_number'].values
    )


def test_mantle_strips_run_along_the_beam(
    geometry: dict[str, sc.DataArray],
) -> None:
    position = _logical_positions(geometry, 'mantle_detector')
    strip_step = _steps(position, 'strip')
    assert sc.all(strip_step.fields.z > sc.scalar(5.0, unit='mm')).value
    for dim in ('counter', 'cassette', 'module'):
        z_step = _steps(position, dim).fields.z
        assert sc.all(abs(z_step) < sc.scalar(1e-3, unit='mm')).value


def test_mantle_wires_run_into_the_depth(geometry: dict[str, sc.DataArray]) -> None:
    position = _logical_positions(geometry, 'mantle_detector')
    radius = sc.sqrt(position.fields.x**2 + position.fields.y**2)
    assert sc.all(_steps(radius, 'wire') > sc.scalar(10.0, unit='mm')).value


@pytest.mark.parametrize('bank', ENDCAPS)
def test_endcap_strips_run_away_from_the_sample(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    position = _logical_positions(geometry, bank)
    assert sc.all(_steps(sc.norm(position), 'strip') > sc.scalar(0.0, unit='mm')).value


@pytest.mark.parametrize('bank', ENDCAPS)
def test_endcap_wires_run_away_from_the_beam_axis(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    position = _logical_positions(geometry, bank)
    radius = sc.sqrt(position.fields.x**2 + position.fields.y**2)
    assert sc.all(_steps(radius, 'wire') > sc.scalar(0.0, unit='mm')).value


@pytest.mark.parametrize('bank', CUBOID_BANKS)
def test_cuboid_strips_run_away_from_the_sample(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    position = _logical_positions(geometry, bank)
    assert sc.all(_steps(sc.norm(position), 'strip') > sc.scalar(9.0, unit='mm')).value


@pytest.mark.parametrize('bank', CUBOID_BANKS)
def test_cuboid_wires_and_counters_are_perpendicular_in_every_cuboid(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    # Wires have a uniform pitch of 10.62 mm, while the pitch across cassettes and
    # counters alternates between 10.1 and 10.3 mm. A wrong cuboid rotation mixes
    # the two, so each step would be along the wrong axis.
    position = _logical_positions(geometry, bank)
    wire_step = _steps(position, 'wire')
    counter_step = _steps(position, 'counter')
    assert sc.allclose(
        sc.norm(wire_step),
        sc.full_like(sc.norm(wire_step), 10.62),
        atol=sc.scalar(0.05, unit='mm'),
    )
    assert sc.all(sc.norm(counter_step) < sc.scalar(10.5, unit='mm')).value
    wire_step = wire_step['counter', 0]['wire', 0]
    counter_step = counter_step['wire', 0]
    cosine = sc.dot(wire_step, counter_step) / (
        sc.norm(wire_step) * sc.norm(counter_step)
    )
    assert sc.all(abs(cosine) < sc.scalar(0.01)).value


@pytest.mark.parametrize('bank', CUBOID_BANKS)
def test_cuboid_rotations_form_a_pinwheel(
    geometry: dict[str, sc.DataArray], bank: str
) -> None:
    # The cuboids of the four quadrants are rotated by 0, 90, 180 and 270 degrees,
    # so the wires of every cuboid circulate the same way around the beam axis. A
    # rotation must not mirror a cuboid, so the (wire, cassette) axes have the same
    # handedness in every cuboid.
    position = _logical_positions(geometry, bank)
    centre = position.mean(['cassette', 'counter', 'wire', 'strip'])
    wire = _steps(position, 'wire').mean(['cassette', 'counter', 'wire', 'strip'])
    cassette = _steps(position, 'cassette').mean(
        ['cassette', 'counter', 'wire', 'strip']
    )
    z = sc.vector([0.0, 0.0, 1.0])
    circulation = np.sign(sc.dot(sc.cross(centre, wire), z).values)
    handedness = np.sign(sc.dot(sc.cross(wire, cassette), z).values)
    assert len(set(circulation)) == 1
    assert len(set(handedness)) == 1


@pytest.mark.parametrize('bank', BANKS)
def test_transforms_gather_pixels_into_logical_order(bank: str) -> None:
    # With the detector number as data, the transform output must reproduce the
    # ICD layout.
    number = logical_detector_number(bank)
    groups = [d for d in number.dims if d not in ('counter', 'wire', 'strip')]
    wire_group = '/'.join([*groups, 'counter'])
    strip_group = '/'.join(groups)
    wire_view = get_wire_view(_raw(bank), bank).transpose(('strip', 'wire', wire_group))
    strip_view = get_strip_view(_raw(bank), bank).transpose(
        ('counter', 'wire', 'strip', strip_group)
    )
    expected_wire = number.transpose(
        ['strip', 'wire', *groups, 'counter']
    ).values.reshape(wire_view.shape)
    np.testing.assert_array_equal(wire_view.values, expected_wire)
    expected_strip = number.transpose(
        ['counter', 'wire', 'strip', *groups]
    ).values.reshape(strip_view.shape)
    np.testing.assert_array_equal(strip_view.values, expected_strip)


@pytest.fixture(scope='module')
def mantle_pixels(geometry: dict[str, sc.DataArray]) -> sc.DataArray:
    """Mantle pixels with lab-frame ``x``, ``y``, ``z`` and cylinder radius ``r``."""
    bank = geometry['mantle_detector'].rename_dims(pixel='detector_number')
    position = bank.data
    coords = {'x': position.fields.x, 'y': position.fields.y, 'z': position.fields.z}
    coords['r'] = sc.sqrt(coords['x'] ** 2 + coords['y'] ** 2)
    return sc.DataArray(
        sc.ones(sizes=bank.sizes),
        coords={'detector_number': bank.coords['detector_number'], **coords},
    )


def _increases_along(coord: sc.Variable, dim: str) -> bool:
    """Whether ``coord`` increases along ``dim`` at every position of the other dims."""
    return bool(np.all(np.diff(coord.values, axis=coord.dims.index(dim)) > 0))


# Screen convention: dims[0] is vertical with index 0 at the bottom, dims[-1]
# horizontal with index 0 at the left. Viewed from the sample, the mantle is a
# cylinder wall around the beam: up is lab +y, and the strips run along the beam,
# downstream (+z) to the right. In the wire view, wires run into the depth of the
# detector, away from the beam axis, to the right.
@pytest.mark.parametrize(
    ('view', 'dims', 'right'),
    [
        ('mantle_front_layer', ('module/cassette/counter', 'strip'), 'z'),
        ('wire_view', ('module/cassette/counter', 'wire'), 'r'),
        ('strip_view', ('module/cassette', 'strip'), 'z'),
    ],
)
def test_mantle_views_have_lab_up_on_top_and_downstream_or_depth_to_the_right(
    mantle_pixels: sc.DataArray, view: str, dims: tuple[str, str], right: str
) -> None:
    projected = project_pixels('dream', view, 'mantle_detector', mantle_pixels)
    assert projected.dims == dims
    assert _increases_along(projected.coords['y'], dims[0])
    assert _increases_along(projected.coords[right], dims[1])


@pytest.mark.parametrize(
    ('bank', 'n_wire', 'n_strip'),
    [
        ('mantle_detector', 1920, 7680),
        ('endcap_backward_detector', 9856, 4928),
        ('endcap_forward_detector', 4480, 2240),
        ('high_resolution_detector', 8448, 8448),
        ('sans_detector', 9216, 9216),
    ],
)
def test_views_have_one_pixel_per_wire_and_per_strip(
    bank: str, n_wire: int, n_strip: int
) -> None:
    wire_view = get_wire_view(_raw(bank), bank).sum('strip')
    strip_view = get_strip_view(_raw(bank), bank).sum(['counter', 'wire'])
    assert wire_view.ndim == 2
    assert wire_view.data.size == n_wire
    assert strip_view.ndim == 2
    assert strip_view.data.size == n_strip


def test_endcap_wire_view_uses_icd_wire_numbering() -> None:
    bank = 'endcap_backward_detector'
    view = get_wire_view(_raw(bank), bank)
    # ICD: y = 16 strip + 15 - wire, so wire 0 of strip 0 is in pixel row y = 15.
    first = view['strip', 0]['wire', 0]['sector/cassette/counter', 0]
    assert first.value == 616 * 15 + 1 + 71680


def test_mantle_front_layer_has_one_pixel_per_front_voxel() -> None:
    bank = 'mantle_detector'
    view = get_mantle_front_layer(_raw(bank), bank)
    assert view.sizes == {'module/cassette/counter': 60, 'strip': 256}


def test_transform_rejects_pixel_count_mismatch() -> None:
    da = _raw('sans_detector')['detector_number', :-1]
    with pytest.raises(ValueError, match='voxels'):
        get_wire_view(da, 'sans_detector')


@pytest.mark.parametrize('bank', BANKS)
def test_transforms_gather_binned_events_into_logical_order(bank: str) -> None:
    # Events carry their pixel's detector number as the value, and pixels hold
    # a varying number of events, so a wrong bin mapping changes the per-pixel
    # sums.
    raw = _raw(bank)
    number = raw.data
    counts = sc.array(dims=number.dims, values=number.values % 3, unit=None)
    events = sc.DataArray(
        sc.array(dims=['event'], values=np.repeat(number.values, counts.values))
    )
    end = sc.cumsum(counts)
    binned = sc.DataArray(
        sc.bins(begin=end - counts, end=end, dim='event', data=events),
        coords={'detector_number': number},
    )
    result = get_strip_view(binned, bank)
    total = sc.array(dims=number.dims, values=number.values * counts.values)
    expected = get_strip_view(sc.DataArray(total), bank)
    np.testing.assert_array_equal(result.bins.sum().values, expected.values)
    np.testing.assert_array_equal(
        result.coords['detector_number'].transpose(result.dims).values,
        get_strip_view(raw, bank).values,
    )
