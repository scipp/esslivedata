# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import warnings

import h5py
import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from ess.bifrost.io.nexus import load_bifrost_analyzer_for_detector
from ess.reduce.nexus.types import NeXusComponentLocationSpec, SampleRun
from scipp.testing import assert_identical
from scippnexus import NXdetector

from ess.livedata.scripts.make_geometry_nexus import write_minimal_geometry


@pytest.fixture
def basic_nexus_file(tmp_path):
    """NeXus file with a detector whose depends_on chain is self-contained."""
    path = tmp_path / 'input.nxs'
    with h5py.File(path, 'w') as f:
        f.attrs['default'] = 'entry'
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset(
            'depends_on',
            data='/entry/instrument/detector_0/transformations/offset',
        )
        det.create_dataset('detector_number', data=np.arange(10))
        det.create_dataset('x_pixel_offset', data=np.zeros(10))
        det.create_dataset('y_pixel_offset', data=np.zeros(10))
        tr = det.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        ds = tr.create_dataset('offset', data=1.5)
        ds.attrs['transformation_type'] = 'translation'
        ds.attrs['vector'] = [0.0, 0.0, 1.0]
        ds.attrs['units'] = 'm'
        ds.attrs['depends_on'] = '.'

    return path


def test_copies_detector_with_local_transformations(basic_nexus_file, tmp_path):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(basic_nexus_file, output)

    with h5py.File(output, 'r') as f:
        assert 'entry/instrument/detector_0' in f
        assert 'entry/instrument/detector_0/detector_number' in f
        assert 'entry/instrument/detector_0/transformations/offset' in f
        ds = f['entry/instrument/detector_0/transformations/offset']
        assert ds[()] == pytest.approx(1.5)
        assert ds.attrs['depends_on'] == '.'


def test_copies_event_only_monitor_without_depends_on(tmp_path):
    """A backup monitor carrying only event data has no ``depends_on``; the
    geometry artifact must copy it without crashing on the missing chain."""
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'
        mon = inst.create_group('backup_monitor')
        mon.attrs['NX_class'] = 'NXmonitor'
        mon.create_group('events')

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        mon = f['entry/instrument/backup_monitor']
        assert mon.attrs['NX_class'] == 'NXmonitor'
        assert 'depends_on' not in mon


def test_copies_moderator_depends_on(tmp_path):
    """The neutron source may be modelled as ``NXmoderator`` (BIFROST's
    convention) rather than ``NXsource``. Its ``depends_on`` chain must be
    copied so the source position resolves in the artifact; dropping it leaves
    the moderator at the origin and the chopper cascade measures flight
    distances from the wrong point.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'
        mod = inst.create_group('source')
        mod.attrs['NX_class'] = 'NXmoderator'
        mod.create_dataset(
            'depends_on',
            data='/entry/instrument/source/transformations/distance',
        )
        tr = mod.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        ds = tr.create_dataset('distance', data=-160.0)
        ds.attrs['transformation_type'] = 'translation'
        ds.attrs['vector'] = [0.0, 0.0, 1.0]
        ds.attrs['units'] = 'm'
        ds.attrs['depends_on'] = '.'

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        mod = f['entry/instrument/source']
        assert mod.attrs['NX_class'] == 'NXmoderator'
        assert mod['depends_on'][()].decode() == (
            '/entry/instrument/source/transformations/distance'
        )
        ds = f['entry/instrument/source/transformations/distance']
        assert ds[()] == pytest.approx(-160.0)
        assert ds.attrs['depends_on'] == '.'


@pytest.fixture
def nexus_with_off_geometry(tmp_path):
    """Detector with a per-voxel NXoff_geometry pixel_shape."""
    path = tmp_path / 'input.nxs'
    with h5py.File(path, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'
        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset('depends_on', data='.')
        det.create_dataset('detector_number', data=np.array([1, 2], dtype='int32'))
        shape = det.create_group('pixel_shape')
        shape.attrs['NX_class'] = 'NXoff_geometry'
        shape.create_dataset('vertices', data=np.zeros((16, 3))).attrs['units'] = 'm'
    return path


@pytest.mark.parametrize('use_pixel_shape', [True, False])
def test_pixel_shape_is_kept_only_if_requested(
    nexus_with_off_geometry, tmp_path, use_pixel_shape
):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(
        nexus_with_off_geometry, output, use_pixel_shape=use_pixel_shape
    )

    with h5py.File(output, 'r') as f:
        det = f['entry/instrument/detector_0']
        assert ('pixel_shape' in det) is use_pixel_shape
        assert 'detector_number' in det


@pytest.fixture
def nexus_with_event_detector(tmp_path):
    """A 3x2 pixel panel with events and ``axis`` attrs on its pixel offsets."""
    path = tmp_path / 'input.nxs'
    with h5py.File(path, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'
        det = inst.create_group('panel')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset('depends_on', data='.')
        det.create_dataset(
            'detector_number', data=np.arange(1, 7, dtype='int32').reshape(3, 2)
        )
        # As in ESS image detectors: 1-D offsets, ``axis`` naming the
        # 1-based dimension of ``detector_number`` they run along.
        for axis, (name, offset) in enumerate(
            (('x_pixel_offset', [-0.1, 0.0, 0.1]), ('y_pixel_offset', [-0.1, 0.1])),
            start=1,
        ):
            ds = det.create_dataset(name, data=offset)
            ds.attrs['units'] = 'm'
            ds.attrs['axis'] = np.int32(axis)
        events = det.create_group('data')
        events.attrs['NX_class'] = 'NXevent_data'
        events.create_dataset('event_id', data=np.array([1, 4, 6], dtype='int32'))
        events.create_dataset(
            'event_time_offset', data=np.array([10, 20, 30], dtype='int32')
        ).attrs['units'] = 'ns'
        events.create_dataset(
            'event_time_zero', data=np.array([100, 200], dtype='int64')
        ).attrs['units'] = 'ns'
        events.create_dataset('event_index', data=np.array([0, 2], dtype='int64'))
    return path


def test_event_detector_loads_as_nxdetector_with_named_dims(
    nexus_with_event_detector, tmp_path
):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_event_detector, output)

    with warnings.catch_warnings():
        # Fail on scippnexus's "Failed to load ... as NXdetector" fallback.
        warnings.simplefilter('error')
        events = snx.load(output, root='entry/instrument/panel')['data']

    assert events.sizes == {'x_pixel_offset': 3, 'y_pixel_offset': 2}
    assert events.bins.size().sum().value == 0
    assert_identical(
        events.coords['detector_number'],
        sc.array(
            dims=['x_pixel_offset', 'y_pixel_offset'],
            values=np.arange(1, 7, dtype='int32').reshape(3, 2),
            unit=None,
        ),
    )


def test_event_data_is_trimmed_to_empty_placeholder(
    nexus_with_event_detector, tmp_path
):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_event_detector, output)

    with h5py.File(output, 'r') as f:
        events = f['entry/instrument/panel/data']
        assert events.attrs['NX_class'] == 'NXevent_data'
        assert {name: ds.shape for name, ds in events.items()} == dict.fromkeys(
            ('event_id', 'event_time_offset', 'event_time_zero', 'event_index'),
            (0,),
        )
        assert events['event_time_offset'].dtype == np.int32
        assert events['event_time_zero'].attrs['units'] == 'ns'


@pytest.fixture
def nexus_with_nxlog_chain(tmp_path):
    """NeXus file where a detector's depends_on chain passes through an NXlog
    inside an NXpositioner (streaming motor position as transformation node)."""
    path = tmp_path / 'input.nxs'
    with h5py.File(path, 'w') as f:
        f.attrs['default'] = 'entry'
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        # NXpositioner with an NXlog value acting as a transformation
        carriage = inst.create_group('carriage')
        carriage.attrs['NX_class'] = 'NXpositioner'
        value_log = carriage.create_group('value')
        value_log.attrs['NX_class'] = 'NXlog'
        value_log.attrs['transformation_type'] = 'translation'
        value_log.attrs['vector'] = np.array([0.0, 0.0, 1.0])
        value_log.attrs['depends_on'] = (
            '/entry/instrument/carriage/transformations/zero_offset'
        )
        value_log.create_dataset('time', data=np.array([], dtype='uint64'))
        value_log.create_dataset('value', data=np.array([], dtype='float64'))
        avg = value_log.create_dataset('average_value', data=3.5)
        avg.attrs['units'] = 'mm'

        tr = carriage.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        ds = tr.create_dataset('zero_offset', data=5.0)
        ds.attrs['transformation_type'] = 'translation'
        ds.attrs['vector'] = [0.0, 0.0, 1.0]
        ds.attrs['units'] = 'm'
        ds.attrs['depends_on'] = '.'

        # Detector whose depends_on references the NXlog
        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset('depends_on', data='/entry/instrument/carriage/value')
        det.create_dataset('detector_number', data=np.arange(5))
        det.create_dataset('x_pixel_offset', data=np.zeros(5))
        det.create_dataset('y_pixel_offset', data=np.zeros(5))

    return path


def test_copies_nxlog_group_as_is_for_depends_on_chain(
    nexus_with_nxlog_chain, tmp_path
):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_nxlog_chain, output)

    with h5py.File(output, 'r') as f:
        # NXlog group should be copied as a group, not converted to a dataset
        value = f['entry/instrument/carriage/value']
        assert isinstance(value, h5py.Group)
        assert value.attrs['NX_class'] == 'NXlog'
        assert value.attrs['transformation_type'] == 'translation'
        np.testing.assert_array_equal(value.attrs['vector'], [0.0, 0.0, 1.0])

        # Chain continues to the static transformation
        dep = value.attrs['depends_on']
        if isinstance(dep, bytes):
            dep = dep.decode()
        assert 'zero_offset' in dep
        zero = f[dep]
        assert zero[()] == pytest.approx(5.0)


def test_copies_nxlog_children(nexus_with_nxlog_chain, tmp_path):
    """NXlog children (time, value, average_value) are preserved."""
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_nxlog_chain, output)

    with h5py.File(output, 'r') as f:
        value_log = f['entry/instrument/carriage/value']
        assert 'time' in value_log
        assert 'value' in value_log
        assert 'average_value' in value_log


@pytest.fixture
def nexus_with_disk_chopper(tmp_path):
    """NeXus file with an NXdisk_chopper carrying static geometry fields,
    length-0 NXlog placeholders for streamed values, and a transformations
    group reached via depends_on."""
    path = tmp_path / 'input.nxs'
    with h5py.File(path, 'w') as f:
        f.attrs['default'] = 'entry'
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        chop = inst.create_group('chopper1')
        chop.attrs['NX_class'] = 'NXdisk_chopper'
        chop.create_dataset(
            'depends_on',
            data='/entry/instrument/chopper1/transformations/location',
        )
        # Static geometry fields
        slits = chop.create_dataset('slits', data=2)
        chop.create_dataset(
            'slit_edges', data=np.array([0.0, 90.0, 180.0, 270.0])
        ).attrs['units'] = 'deg'
        chop.create_dataset('slit_height', data=0.1).attrs['units'] = 'm'
        chop.create_dataset('radius', data=0.35).attrs['units'] = 'm'
        slits.attrs['units'] = ''

        # Length-0 NXlog placeholders for streamed values. ``delay`` is
        # dynamic — operators retune it during a run.
        for log_name in ('rotation_speed', 'phase', 'delay'):
            log = chop.create_group(log_name)
            log.attrs['NX_class'] = 'NXlog'
            log.create_dataset('time', data=np.array([], dtype='uint64'))
            log.create_dataset('value', data=np.array([], dtype='float64'))

        tr = chop.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        ds = tr.create_dataset('location', data=15.0)
        ds.attrs['transformation_type'] = 'translation'
        ds.attrs['vector'] = [0.0, 0.0, 1.0]
        ds.attrs['units'] = 'm'
        ds.attrs['depends_on'] = '.'

    return path


def test_copies_disk_chopper_static_fields(nexus_with_disk_chopper, tmp_path):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_disk_chopper, output)

    with h5py.File(output, 'r') as f:
        chop = f['entry/instrument/chopper1']
        assert chop.attrs['NX_class'] == 'NXdisk_chopper'
        assert chop['slits'][()] == 2
        np.testing.assert_array_equal(chop['slit_edges'][:], [0.0, 90.0, 180.0, 270.0])
        assert chop['radius'][()] == pytest.approx(0.35)


def test_copies_disk_chopper_nxlog_placeholders(nexus_with_disk_chopper, tmp_path):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_disk_chopper, output)

    with h5py.File(output, 'r') as f:
        # ``delay`` is dynamic in production (operators tune it live), hence
        # an NXlog rather than a static dataset.
        for log_name in ('rotation_speed', 'phase', 'delay'):
            log = f[f'entry/instrument/chopper1/{log_name}']
            assert isinstance(log, h5py.Group)
            assert log.attrs['NX_class'] == 'NXlog'
            assert log['time'].shape == (0,)
            assert log['value'].shape == (0,)


def test_copies_disk_chopper_transformations(nexus_with_disk_chopper, tmp_path):
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(nexus_with_disk_chopper, output)

    with h5py.File(output, 'r') as f:
        tr = f['entry/instrument/chopper1/transformations/location']
        assert tr[()] == pytest.approx(15.0)
        assert tr.attrs['transformation_type'] == 'translation'


def test_nested_nxtransformations_inside_nxlog_does_not_conflict(tmp_path):
    """Case where an outer NXtransformations contains an NXlog whose own
    children include another NXtransformations (motor stage with chained
    transforms). The outer branch's recursive NXlog copy must not conflict
    with the visitor's later descent into the inner group.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        outer = inst.create_group('stage/transformations')
        outer.attrs['NX_class'] = 'NXtransformations'
        rx = outer.create_group('rx')
        rx.attrs['NX_class'] = 'NXlog'
        rx.create_dataset('time', data=np.arange(100, dtype='int64'))
        rx.create_dataset(
            'value', data=np.linspace(0.0, 1.0, 100, dtype='float64')
        ).attrs['units'] = 'deg'
        # Nested NXtransformations inside the NXlog.
        inner = rx.create_group('transformations')
        inner.attrs['NX_class'] = 'NXtransformations'
        ds = inner.create_dataset('rotation', data=0.0)
        ds.attrs['transformation_type'] = 'rotation'
        ds.attrs['vector'] = [0.0, 0.0, 1.0]
        ds.attrs['units'] = 'deg'
        ds.attrs['depends_on'] = '.'

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        # Outer NXtransformations preserved.
        assert f['entry/instrument/stage/transformations'].attrs['NX_class'] == (
            'NXtransformations'
        )
        # NXlog samples trimmed; dtype/units/attributes preserved.
        rx = f['entry/instrument/stage/transformations/rx']
        assert rx.attrs['NX_class'] == 'NXlog'
        assert rx['time'].shape == (0,)
        assert rx['value'].shape == (0,)
        assert rx['value'].dtype == np.float64
        assert rx['value'].attrs['units'] == 'deg'
        # Inner NXtransformations preserved with its dataset.
        inner_path = (
            'entry/instrument/stage/transformations/rx/transformations/rotation'
        )
        inner_ds = f[inner_path]
        assert inner_ds[()] == pytest.approx(0.0)
        assert inner_ds.attrs['transformation_type'] == 'rotation'


def test_nxlog_inside_nxtransformations_is_trimmed(tmp_path):
    """An NXtransformations group may contain a streamed transformation
    (NXlog with rotation/translation values). Its samples must be trimmed
    even though the parent group is the dedicated NXtransformations branch.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'
        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset(
            'depends_on', data='/entry/instrument/detector_0/transformations/rotation'
        )
        det.create_dataset('detector_number', data=np.arange(5))
        det.create_dataset('x_pixel_offset', data=np.zeros(5))
        det.create_dataset('y_pixel_offset', data=np.zeros(5))

        tr = det.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        log = tr.create_group('rotation')
        log.attrs['NX_class'] = 'NXlog'
        log.attrs['transformation_type'] = 'rotation'
        log.attrs['vector'] = np.array([0.0, 1.0, 0.0])
        log.attrs['depends_on'] = '.'
        log.create_dataset('time', data=np.arange(2000, dtype='int64'))
        log.create_dataset(
            'value', data=np.linspace(0.0, 90.0, 2000, dtype='float64')
        ).attrs['units'] = 'deg'

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        log = f['entry/instrument/detector_0/transformations/rotation']
        assert log.attrs['NX_class'] == 'NXlog'
        assert log.attrs['transformation_type'] == 'rotation'
        assert log['time'].shape == (0,)
        assert log['value'].shape == (0,)
        assert log['value'].attrs['units'] == 'deg'


def test_motor_log_reached_via_depends_on_is_trimmed(tmp_path):
    """NXpositioner whose value NXlog (reached via depends_on) carries real
    samples — production motor readback. The geometry artifact must trim
    these to length-0 while keeping the transformation attributes the
    depends_on chain needs.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        carriage = inst.create_group('carriage')
        carriage.attrs['NX_class'] = 'NXpositioner'
        value_log = carriage.create_group('value')
        value_log.attrs['NX_class'] = 'NXlog'
        value_log.attrs['transformation_type'] = 'translation'
        value_log.attrs['vector'] = np.array([0.0, 0.0, 1.0])
        value_log.attrs['depends_on'] = '.'
        # 5000 motor readbacks recorded during the run.
        value_log.create_dataset('time', data=np.arange(5000, dtype='int64')).attrs[
            'units'
        ] = 'ns'
        value_log.create_dataset(
            'value', data=np.linspace(0.0, 100.0, 5000, dtype='float64')
        ).attrs['units'] = 'mm'

        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset('depends_on', data='/entry/instrument/carriage/value')
        det.create_dataset('detector_number', data=np.arange(5))
        det.create_dataset('x_pixel_offset', data=np.zeros(5))
        det.create_dataset('y_pixel_offset', data=np.zeros(5))

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        log = f['entry/instrument/carriage/value']
        assert log.attrs['NX_class'] == 'NXlog'
        # Transformation attributes preserved — depends_on chain still resolves.
        assert log.attrs['transformation_type'] == 'translation'
        np.testing.assert_array_equal(log.attrs['vector'], [0.0, 0.0, 1.0])
        # Samples dropped, schema preserved.
        assert log['time'].shape == (0,)
        assert log['time'].dtype == np.int64
        assert log['value'].shape == (0,)
        assert log['value'].dtype == np.float64
        assert log['value'].attrs['units'] == 'mm'


def test_disk_chopper_log_data_is_trimmed(tmp_path):
    """NXdisk_chopper whose NXlog children carry real samples (as a
    production file would) — the geometry artifact must trim these to
    length-0 placeholders while preserving dtype, units, and attributes.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        chop = inst.create_group('chopper1')
        chop.attrs['NX_class'] = 'NXdisk_chopper'
        chop.create_dataset('radius', data=0.35).attrs['units'] = 'm'

        # Populated log: 1000 samples of phase readback.
        phase = chop.create_group('phase')
        phase.attrs['NX_class'] = 'NXlog'
        phase.create_dataset('time', data=np.arange(1000, dtype='int64')).attrs[
            'units'
        ] = 'ns'
        phase.create_dataset(
            'value', data=np.linspace(0.0, 359.0, 1000, dtype='float32')
        ).attrs['units'] = 'deg'
        # A scalar child that should survive verbatim.
        phase.create_dataset('average_value', data=180.0).attrs['units'] = 'deg'

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        phase = f['entry/instrument/chopper1/phase']
        assert phase.attrs['NX_class'] == 'NXlog'
        assert phase['time'].shape == (0,)
        assert phase['time'].dtype == np.int64
        assert phase['time'].attrs['units'] == 'ns'
        assert phase['value'].shape == (0,)
        assert phase['value'].dtype == np.float32
        assert phase['value'].attrs['units'] == 'deg'
        assert phase['average_value'][()] == pytest.approx(180.0)
        assert phase['average_value'].attrs['units'] == 'deg'


def test_copies_absolute_depends_on_target_outside_copied_classes(tmp_path):
    """A ``depends_on`` attribute may name its target absolutely, and that target
    may sit outside the NX classes copied by class (here an NXpositioner, as in
    ESTIA's detector arm). Such a path must be used as given, not re-anchored on
    the group holding the attribute, or it resolves to nothing, is skipped, and
    the detector loses its placement.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        det = inst.create_group('detector_0')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset(
            'depends_on', data='/entry/instrument/detector_0/transformations/arm'
        )
        det.create_dataset('detector_number', data=np.arange(5))
        det.create_dataset('x_pixel_offset', data=np.zeros(5))
        det.create_dataset('y_pixel_offset', data=np.zeros(5))

        tr = det.create_group('transformations')
        tr.attrs['NX_class'] = 'NXtransformations'
        arm = tr.create_dataset('arm', data=4.0)
        arm.attrs['transformation_type'] = 'translation'
        arm.attrs['vector'] = [0.0, 0.0, 1.0]
        arm.attrs['units'] = 'm'
        arm.attrs['depends_on'] = '/entry/instrument/arm_rotation/value'

        positioner = inst.create_group('arm_rotation')
        positioner.attrs['NX_class'] = 'NXpositioner'
        log = positioner.create_group('value')
        log.attrs['NX_class'] = 'NXlog'
        log.attrs['transformation_type'] = 'rotation'
        log.attrs['vector'] = np.array([0.0, 1.0, 0.0])
        log.attrs['depends_on'] = '.'
        log.create_dataset('time', data=np.arange(3, dtype='int64'))
        log.create_dataset('value', data=np.zeros(3)).attrs['units'] = 'deg'

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        assert 'entry/instrument/arm_rotation/value' in f
        assert (
            f['entry/instrument/detector_0/transformations/arm'].attrs['depends_on']
            == '/entry/instrument/arm_rotation/value'
        )
        # The mangled path the parent-anchoring bug produced must not appear.
        assert 'entry/instrument/detector_0/transformations/entry' not in f


def test_copies_probe_identifying_the_neutron_source(tmp_path):
    """ESS files hold several NXsource groups -- the beamline source, the
    accelerator, and on ODIN a lab xray_source. ``probe`` is what tells them
    apart, so the artifact must keep it; without it consumers cannot pick the
    neutron source and the ambiguity surfaces only at load time.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        for name, probe in (('source', 'neutron'), ('xray_source', None)):
            grp = inst.create_group(name)
            grp.attrs['NX_class'] = 'NXsource'
            grp.create_dataset('depends_on', data='.')
            if probe is not None:
                grp.create_dataset('probe', data=probe)

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        assert f['entry/instrument/source/probe'][()].decode() == 'neutron'
        assert 'probe' not in f['entry/instrument/xray_source']


def test_skips_ess_writer_bookkeeping_groups(tmp_path):
    """``.ESS_monitor`` holds a duplicate NXmonitor for every real monitor, plus
    MISSING_* placeholders that are not components at all. Data reduction ignores
    ``.ESS*`` groups by contract, so copying by class alone would ship every
    artifact with two groups per monitor.
    """
    src = tmp_path / 'input.nxs'
    with h5py.File(src, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        mon = inst.create_group('monitor_1')
        mon.attrs['NX_class'] = 'NXmonitor'
        mon.create_dataset('depends_on', data='.')

        hidden = entry.create_group('.ESS_monitor')
        for name in ('monitor_1', 'MISSING_JSON_topology_1'):
            dup = hidden.create_group(name)
            dup.attrs['NX_class'] = 'NXmonitor'
            dup.create_dataset('depends_on', data='.')

    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    with h5py.File(output, 'r') as f:
        assert 'entry/instrument/monitor_1' in f
        assert '.ESS_monitor' not in f['entry']


def _write_analyzer_chain(path, inputs_encoding: str) -> None:
    """BIFROST-like detector whose ``inputs`` lead to its analyzer crystal.

    The chain passes through an intermediate group that holds nothing but its
    own placement, as ``channel_*_detector_angle`` does in BIFROST files.
    """
    with h5py.File(path, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        inst = entry.create_group('instrument')
        inst.attrs['NX_class'] = 'NXinstrument'

        def add_inputs(group: h5py.Group, upstream: str) -> None:
            if inputs_encoding == 'dataset':
                group.create_dataset('inputs', data=f'/entry/instrument/{upstream}')
            else:
                group.attrs['inputs'] = upstream

        def add_placement(group: h5py.Group) -> None:
            group.create_dataset(
                'depends_on', data=f'{group.name}/transformations/offset'
            )
            tr = group.create_group('transformations')
            tr.attrs['NX_class'] = 'NXtransformations'
            ds = tr.create_dataset('offset', data=1.0)
            ds.attrs['transformation_type'] = 'translation'
            ds.attrs['vector'] = [0.0, 0.0, 1.0]
            ds.attrs['units'] = 'm'
            ds.attrs['depends_on'] = '.'

        det = inst.create_group('triplet')
        det.attrs['NX_class'] = 'NXdetector'
        det.create_dataset('detector_number', data=np.arange(3))
        det.create_dataset('x_pixel_offset', data=np.zeros(3))
        add_placement(det)
        add_inputs(det, 'detector_angle')

        angle = inst.create_group('detector_angle')
        angle.attrs['NX_class'] = 'NXcoordinate_system'
        angle.create_group('transformations').attrs['NX_class'] = 'NXtransformations'
        add_inputs(angle, 'analyzer')

        analyzer = inst.create_group('analyzer')
        analyzer.attrs['NX_class'] = 'NXcrystal'
        analyzer.create_dataset('d_spacing', data=3.355).attrs['units'] = 'angstrom'
        add_placement(analyzer)
        # Points at a component the artifact does not keep.
        add_inputs(analyzer, 'collimator')


@pytest.mark.parametrize('inputs_encoding', ['dataset', 'attribute'])
def test_keeps_inputs_chain_to_analyzer_crystal(tmp_path, inputs_encoding):
    """BIFROST finds each detector's analyzer by following ``inputs`` from the
    detector to an ``NXcrystal``, whose position and ``d_spacing`` give the
    final energy. The artifact must keep both the chain and the crystal.
    """
    src = tmp_path / 'input.nxs'
    _write_analyzer_chain(src, inputs_encoding)
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    def inputs(group: h5py.Group) -> str:
        if inputs_encoding == 'dataset':
            return group['inputs'][()].decode()
        return group.attrs['inputs']

    with h5py.File(output, 'r') as f:
        inst = f['entry/instrument']
        assert inputs(inst['triplet']).endswith('detector_angle')
        assert inputs(inst['detector_angle']).endswith('analyzer')
        analyzer = inst['analyzer']
        assert analyzer.attrs['NX_class'] == 'NXcrystal'
        assert inputs(analyzer).endswith('collimator')
        assert analyzer['d_spacing'][()] == pytest.approx(3.355)
        assert analyzer['d_spacing'].attrs['units'] == 'angstrom'
        assert analyzer['depends_on'][()].decode() == (
            '/entry/instrument/analyzer/transformations/offset'
        )
        assert analyzer['transformations/offset'][()] == pytest.approx(1.0)


def test_analyzer_lookup_finds_crystal_in_artifact(tmp_path):
    # The attribute encoding is the one every essspectroscopy version reads.
    src = tmp_path / 'input.nxs'
    _write_analyzer_chain(src, 'attribute')
    output = tmp_path / 'output.nxs'
    write_minimal_geometry(src, output)

    analyzer = load_bifrost_analyzer_for_detector(
        NeXusComponentLocationSpec[NXdetector, SampleRun](
            filename=output, component_name='triplet'
        )
    )
    assert sc.identical(analyzer['d_spacing'], sc.scalar(3.355, unit='angstrom'))
    assert analyzer['depends_on'].value == (
        '/entry/instrument/analyzer/transformations/offset'
    )
