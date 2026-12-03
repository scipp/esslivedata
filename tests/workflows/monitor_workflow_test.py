# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Tests for the monitor view workflow using StreamProcessor."""

import shutil
import uuid
from pathlib import Path

import h5py
import pytest
import scipp as sc

from ess.livedata.config.source_pulses import SourcePulses
from ess.livedata.config.spectral_coords import (
    SPECTRAL_RANGE_HIGH_COORD,
    SPECTRAL_RANGE_LOW_COORD,
)
from ess.livedata.config.workflow_spec import JobId
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.parameter_models import (
    TimeUnit,
    TOAEdges,
    TOAEdgesUnit,
    TOARange,
    WavelengthEdges,
    WavelengthRangeFilter,
    WavelengthUnit,
)
from ess.livedata.preprocessors.accumulation_mode import Cumulative, Current
from ess.livedata.preprocessors.accumulators import make_no_copy_accumulator_pair
from ess.livedata.workflows.detector_view_specs import CoordinateModeSettings
from ess.livedata.workflows.lut_context import MonitorLutContext
from ess.livedata.workflows.monitor_workflow import (
    MONITOR_TRANSFORM,
    accumulated_monitor_histogram,
    build_monitor_workflow,
    counts_in_range,
    counts_total,
    create_monitor_workflow,
    histogram_raw_monitor,
    histogram_wavelength_monitor,
)
from ess.livedata.workflows.monitor_workflow_specs import (
    MonitorDataParams,
    register_monitor_workflow_specs,
)
from ess.livedata.workflows.monitor_workflow_types import (
    AccumulatedMonitorHistogram,
    HistogramEdges,
    HistogramRange,
    MonitorHistogram,
)
from ess.livedata.workflows.wavelength_lut_workflow_specs import (
    LUT_STREAM_NAMES,
    MONITOR_LUT_OUTPUT,
)


class TestMonitorDataParams:
    """Tests for MonitorDataParams Pydantic model."""

    def test_default_values(self):
        """Test that MonitorDataParams has correct default values."""
        params = MonitorDataParams()

        # Default coordinate mode is TOA
        assert params.coordinate_mode.mode == 'toa'
        assert params.toa_edges.start == 0.0
        assert params.toa_edges.stop == 1.0
        assert params.toa_edges.num_bins == 100
        assert params.toa_edges.unit == TOAEdgesUnit.SOURCE_PERIOD
        # Ratemeter defaults
        assert params.toa_range.enabled is False
        assert params.toa_range.start == 0.0
        assert params.toa_range.stop == 10.0

    def test_custom_values(self):
        """Test MonitorDataParams with custom values."""
        custom_edges = TOAEdges(
            start=10.0,
            stop=50.0,
            num_bins=200,
            unit=TOAEdgesUnit.US,
        )
        params = MonitorDataParams(toa_edges=custom_edges)

        assert params.toa_edges.start == 10.0
        assert params.toa_edges.stop == 50.0
        assert params.toa_edges.num_bins == 200
        assert params.toa_edges.unit == TOAEdgesUnit.US

    def test_get_edges(self):
        """Test that get_edges returns correct scipp Variable."""
        params = MonitorDataParams()
        edges = params.toa_edges.get_edges()

        assert isinstance(edges, sc.Variable)
        # In units of the source period, resolved by the histogram provider.
        assert edges.unit == sc.units.dimensionless
        assert len(edges) == 101  # num_bins + 1

    def test_get_active_edges_toa_mode(self):
        """Test get_active_edges returns TOA edges in TOA mode."""
        params = MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='toa'),
            toa_edges=TOAEdges(start=0.0, stop=100.0, num_bins=50),
        )
        edges = params.get_active_edges()
        assert edges.dim == 'time_of_arrival'
        assert len(edges) == 51

    def test_get_active_edges_wavelength_mode(self):
        """Test get_active_edges returns wavelength edges in wavelength mode."""
        params = MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='wavelength'),
            wavelength_edges=WavelengthEdges(start=0.1, stop=10.0, num_bins=50),
        )
        edges = params.get_active_edges()
        assert edges.dim == 'wavelength'
        assert len(edges) == 51

    def test_get_active_range_returns_none_when_disabled(self):
        """Test get_active_range returns None when range filter is disabled."""
        params = MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='toa'),
        )
        assert params.get_active_range() is None

    @pytest.mark.parametrize(
        'unit', [TimeUnit.NS, TimeUnit.US, TimeUnit.MS, TimeUnit.S]
    )
    def test_get_active_range_toa_mode_preserves_user_unit(self, unit: TimeUnit):
        params = MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='toa'),
            toa_range=TOARange(enabled=True, start=0.0, stop=71.4, unit=unit),
        )
        range_filter = params.get_active_range()
        assert range_filter is not None
        low, high = range_filter
        assert low.unit == unit.value
        assert high.unit == unit.value

    @pytest.mark.parametrize(
        'unit', [WavelengthUnit.ANGSTROM, WavelengthUnit.NANOMETER]
    )
    def test_get_active_range_wavelength_mode_preserves_user_unit(
        self, unit: WavelengthUnit
    ):
        params = MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='wavelength'),
            wavelength_range=WavelengthRangeFilter(
                enabled=True, start=1.0, stop=5.0, unit=unit
            ),
        )
        range_filter = params.get_active_range()
        assert range_filter is not None
        low, high = range_filter
        assert low.unit == unit.value
        assert high.unit == unit.value


class TestMonitorWorkflowProviders:
    """Tests for individual workflow provider functions."""

    @pytest.fixture
    def sample_events(self):
        """Create sample binned events like ToNXevent_data produces."""
        toa = sc.array(dims=['event'], values=[1.0, 2.0, 3.0, 4.0, 5.0], unit='ns')
        weights = sc.ones(sizes={'event': 5}, dtype='float64', unit='counts')
        events = sc.DataArray(data=weights, coords={'event_time_offset': toa})
        sizes = sc.array(dims=['event_time_zero'], values=[5], unit=None, dtype='int64')
        begin = sc.cumsum(sizes, mode='exclusive')
        binned = sc.DataArray(sc.bins(begin=begin, dim='event', data=events))
        return binned

    @pytest.fixture
    def toa_edges(self):
        return sc.linspace('time_of_arrival', 0, 10, num=6, unit='ns')

    def test_histogram_raw_monitor_event_mode(self, sample_events, toa_edges):
        result = histogram_raw_monitor(sample_events, toa_edges, geometry=None)
        assert isinstance(result, sc.DataArray)
        assert result.dims == ('time_of_arrival',)
        assert result.sizes['time_of_arrival'] == 5  # 6 edges -> 5 bins
        assert result.unit == 'counts'
        # All 5 events should be histogrammed
        assert result.sum().value == 5.0

    def test_histogram_raw_monitor_preserves_edge_unit(self, sample_events):
        edges = sc.linspace('time_of_arrival', 0, 10, num=6, unit='us')
        result = histogram_raw_monitor(sample_events, edges, geometry=None)
        assert result.coords['time_of_arrival'].unit == 'us'

    def test_histogram_raw_monitor_histogram_mode(self, toa_edges):
        """Test rebinning of already-histogrammed monitor data."""
        # Create input histogram with different edges (finer binning)
        input_edges = sc.linspace('tof', 0, 10, num=11, unit='ns')
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
        histogram = sc.DataArray(
            sc.array(dims=['tof'], values=values, unit='counts'),
            coords={'tof': input_edges},
        )
        # Rebin to target edges (coarser binning)
        result = histogram_raw_monitor(histogram, toa_edges, geometry=None)
        assert isinstance(result, sc.DataArray)
        assert result.dims == ('time_of_arrival',)
        assert result.sizes['time_of_arrival'] == 5  # 6 edges -> 5 bins
        # Total counts should be preserved after rebinning
        assert result.sum().value == sum(values)

    def test_histogram_raw_monitor_histogram_mode_same_dim(self, toa_edges):
        """Test histogram-mode when input already has same dim name."""
        input_edges = sc.linspace('time_of_arrival', 0, 10, num=11, unit='ns')
        histogram = sc.DataArray(
            sc.array(dims=['time_of_arrival'], values=[1.0] * 10, unit='counts'),
            coords={'time_of_arrival': input_edges},
        )
        result = histogram_raw_monitor(histogram, toa_edges, geometry=None)
        assert result.dims == ('time_of_arrival',)
        assert result.sum().value == 10.0

    def test_accumulated_monitor_histogram_returns_same_data(self):
        hist = sc.DataArray(sc.array(dims=['x'], values=[1.0, 2.0], unit='counts'))
        result = accumulated_monitor_histogram(MonitorHistogram(hist))
        assert sc.identical(result, hist)

    @pytest.mark.parametrize('mode', [Current, Cumulative])
    def test_counts_total(self, mode):
        hist = sc.DataArray(
            sc.array(dims=['time_of_arrival'], values=[1.0, 2.0, 3.0], unit='counts'),
            coords={
                'time_of_arrival': sc.linspace('time_of_arrival', 0, 6, 4, unit='ns')
            },
        )
        result = counts_total(AccumulatedMonitorHistogram[mode](hist))
        assert result.value == 6.0
        assert result.unit == 'counts'
        assert sc.identical(
            result.coords[SPECTRAL_RANGE_LOW_COORD], sc.scalar(0.0, unit='ns')
        )
        assert sc.identical(
            result.coords[SPECTRAL_RANGE_HIGH_COORD], sc.scalar(6.0, unit='ns')
        )

    @pytest.mark.parametrize('mode', [Current, Cumulative])
    def test_counts_in_range(self, mode):
        edges = sc.linspace('time_of_arrival', 0, 10, num=6, unit='ns')
        hist = sc.DataArray(
            sc.array(dims=['time_of_arrival'], values=[1.0, 2.0, 3.0, 4.0, 5.0]),
            coords={'time_of_arrival': edges},
        )
        # Select bins 1-3 (values 2.0, 3.0, 4.0)
        histogram_range = HistogramRange(
            (sc.scalar(2, unit='ns'), sc.scalar(8, unit='ns'))
        )
        result = counts_in_range(
            AccumulatedMonitorHistogram[mode](hist), histogram_range
        )
        assert result.value == 9.0  # 2 + 3 + 4
        assert sc.identical(
            result.coords[SPECTRAL_RANGE_LOW_COORD], sc.scalar(2.0, unit='ns')
        )
        assert sc.identical(
            result.coords[SPECTRAL_RANGE_HIGH_COORD], sc.scalar(8.0, unit='ns')
        )


class TestBuildMonitorWorkflow:
    """Tests for the sciline workflow builder."""

    def test_returns_pipeline(self):
        workflow = build_monitor_workflow()
        import sciline

        assert isinstance(workflow, sciline.Pipeline)

    def test_workflow_can_compute_histogram(self):
        """Test that the workflow can compute a histogram from events."""
        workflow = build_monitor_workflow()

        # Create test data
        from ess.reduce.nexus.types import RawMonitor, SampleRun
        from scippnexus import NXmonitor

        toa = sc.array(dims=['event'], values=[1.0, 2.0, 3.0, 4.0, 5.0], unit='ns')
        weights = sc.ones(sizes={'event': 5}, dtype='float64', unit='counts')
        events = sc.DataArray(data=weights, coords={'event_time_offset': toa})
        sizes = sc.array(dims=['event_time_zero'], values=[5], unit=None, dtype='int64')
        begin = sc.cumsum(sizes, mode='exclusive')
        binned = sc.DataArray(sc.bins(begin=begin, dim='event', data=events))

        edges = sc.linspace('time_of_arrival', 0, 10, num=6, unit='ns')
        # Set RawMonitor directly (bypasses NeXus loading providers)
        workflow[RawMonitor[SampleRun, NXmonitor]] = binned
        workflow[HistogramEdges] = edges
        workflow[HistogramRange] = None

        result = workflow.compute(MonitorHistogram)
        assert isinstance(result, sc.DataArray)
        assert result.dims == ('time_of_arrival',)
        assert result.sum().value == 5.0


class TestCreateMonitorWorkflow:
    """Tests for the factory function."""

    @pytest.fixture
    def toa_edges(self):
        return sc.linspace('time_of_arrival', 0, 71_000_000, num=101, unit='ns')

    def test_creates_stream_processor_workflow(self, toa_edges):
        from ess.livedata.workflows.stream_processor_workflow import (
            StreamProcessorWorkflow,
        )

        workflow = create_monitor_workflow('monitor_1', toa_edges)
        assert isinstance(workflow, StreamProcessorWorkflow)

    def test_workflow_has_required_methods(self, toa_edges):
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        assert hasattr(workflow, 'accumulate')
        assert hasattr(workflow, 'finalize')
        assert hasattr(workflow, 'clear')

    def test_workflow_with_range_filter(self, toa_edges):
        range_filter = (
            sc.scalar(10_000_000, unit='ns'),
            sc.scalar(60_000_000, unit='ns'),
        )
        workflow = create_monitor_workflow(
            'monitor_1', toa_edges, range_filter=range_filter
        )
        assert workflow is not None

    def test_workflow_with_wavelength_mode_requires_geometry_file(self, toa_edges):
        """Test that wavelength mode requires geometry_filename."""
        with pytest.raises(ValueError, match="geometry_filename is required"):
            create_monitor_workflow(
                'monitor_1', toa_edges, coordinate_mode='wavelength'
            )

    def test_context_keys_injected_after_creation(self, toa_edges):
        """Context keys are injected post-creation, not via the factory.

        The factory declares no stream names at all -- the stream -> key
        mapping is the instrument's declaration and arrives via injection, so
        it is stated exactly once (ADR 0003, ADR 0010).
        """
        from ess.livedata.workflows.stream_processor_workflow import (
            StreamProcessorWorkflow,
        )

        workflow = create_monitor_workflow('monitor_1', toa_edges)
        assert isinstance(workflow, StreamProcessorWorkflow)
        assert workflow._context_keys == {}

        workflow.add_context_keys({'position': sc.Variable})
        assert workflow._context_keys['position'] is sc.Variable


class TestMonitorWorkflowIntegration:
    """Integration tests for the V2 monitor workflow."""

    @pytest.fixture
    def toa_edges(self):
        return sc.linspace('time_of_arrival', 0, 10, num=11, unit='ns')

    @pytest.fixture
    def sample_binned_events(self):
        """Create sample binned events like ToNXevent_data produces."""
        toa = sc.array(dims=['event'], values=[1.5, 2.5, 3.5, 7.5, 8.5], unit='ns')
        weights = sc.ones(sizes={'event': 5}, dtype='float64', unit='counts')
        events = sc.DataArray(data=weights, coords={'event_time_offset': toa})
        sizes = sc.array(dims=['event_time_zero'], values=[5], unit=None, dtype='int64')
        begin = sc.cumsum(sizes, mode='exclusive')
        binned = sc.DataArray(sc.bins(begin=begin, dim='event', data=events))
        return binned

    def test_full_workflow_cycle(self, toa_edges, sample_binned_events):
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()

        # Accumulate data
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )

        # Finalize to get results
        results = workflow.finalize()

        assert 'cumulative' in results
        assert 'current' in results
        assert 'counts_total' in results
        assert 'counts_in_toa_range' in results
        assert 'counts_total_cumulative' in results
        assert 'counts_in_toa_range_cumulative' in results

        # Check counts
        assert results['cumulative'].sum().value == 5.0
        assert results['current'].sum().value == 5.0
        assert results['counts_total'].value == 5.0
        assert results['counts_in_toa_range'].value == 5.0
        assert results['counts_total_cumulative'].value == 5.0
        assert results['counts_in_toa_range_cumulative'].value == 5.0

    @staticmethod
    def _at_source_rate(events: sc.DataArray, rate_hz: float) -> sc.DataArray:
        reference = sc.datetime('2026-11-30T08:00:00', unit='ns')
        pulses = SourcePulses(
            rate=sc.scalar(rate_hz, unit='Hz'),
            reference=reference if rate_hz < 14 else None,
        )
        return events.assign_coords(pulses.coords)

    def test_default_toa_edges_span_the_source_period_of_the_data(
        self, sample_binned_events
    ):
        workflow = create_monitor_workflow('monitor_1', TOAEdges().get_edges())
        workflow.build()
        workflow.accumulate(
            {'monitor_1': self._at_source_rate(sample_binned_events, rate_hz=1.0)},
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )

        edges = workflow.finalize()['cumulative'].coords['time_of_arrival']

        assert sc.identical(edges[0], sc.scalar(0.0, unit='ms'))
        assert sc.allclose(edges[-1], sc.scalar(1000.0, unit='ms'))

    def test_change_of_source_pulse_pattern_resets_cumulative(
        self, sample_binned_events
    ):
        workflow = create_monitor_workflow('monitor_1', TOAEdges().get_edges())
        workflow.build()
        for rate_hz in (1.0, 14.0):
            workflow.accumulate(
                {'monitor_1': self._at_source_rate(sample_binned_events, rate_hz)},
                start_time=Timestamp.from_ns(0),
                end_time=Timestamp.from_ns(1000),
            )
            results = workflow.finalize()

        edges = results['cumulative'].coords['time_of_arrival']
        assert sc.allclose(edges[-1], sc.scalar(1000 / 14, unit='ms'))
        assert results['counts_total_cumulative'].value == 5.0

    def test_time_coords_on_delta_outputs(self, toa_edges, sample_binned_events):
        """Delta outputs get start_time and time coords bounding the window."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        results = workflow.finalize()

        for name in ('current', 'counts_total', 'counts_in_toa_range'):
            coords = results[name].coords
            assert coords['start_time'].value == 1000, name
            assert coords['time'].value == 2000, name

    def test_cumulative_output_has_no_time_coords(
        self, toa_edges, sample_binned_events
    ):
        """Cumulative output should not have time coords (spans all time)."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        results = workflow.finalize()

        # Scalar totals span all time as well.
        for name in (
            'cumulative',
            'counts_total_cumulative',
            'counts_in_toa_range_cumulative',
        ):
            coords = results[name].coords
            assert 'start_time' not in coords, name
            assert 'time' not in coords, name

    def test_time_coords_track_first_start_last_end(
        self, toa_edges, sample_binned_events
    ):
        """start_time tracks the first accumulate, time the last."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()
        # Multiple accumulate calls before finalize
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(3000),
            end_time=Timestamp.from_ns(4000),
        )
        results = workflow.finalize()

        assert results['current'].coords['start_time'].value == 1000
        assert results['current'].coords['time'].value == 4000

    def test_time_coords_reset_after_finalize(self, toa_edges, sample_binned_events):
        """Time coords should reset between finalize cycles."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()

        # First cycle
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        results1 = workflow.finalize()
        assert results1['current'].coords['start_time'].value == 1000
        assert results1['current'].coords['time'].value == 2000

        # Second cycle should have fresh time tracking
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(5000),
            end_time=Timestamp.from_ns(6000),
        )
        results2 = workflow.finalize()
        assert results2['current'].coords['start_time'].value == 5000
        assert results2['current'].coords['time'].value == 6000

    def test_cumulative_accumulates_window_clears(
        self, toa_edges, sample_binned_events
    ):
        """Verify cumulative accumulates while window clears each cycle."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()

        # First cycle
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )
        results1 = workflow.finalize()
        assert results1['cumulative'].sum().value == 5.0
        assert results1['current'].sum().value == 5.0

        # Second cycle
        workflow.accumulate(
            {'monitor_1': sample_binned_events},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        results2 = workflow.finalize()

        # Cumulative has accumulated both cycles
        assert results2['cumulative'].sum().value == 10.0
        assert results2['counts_total_cumulative'].value == 10.0
        assert results2['counts_in_toa_range_cumulative'].value == 10.0
        # Current only has the latest cycle
        assert results2['current'].sum().value == 5.0
        assert results2['counts_total'].value == 5.0
        assert results2['counts_in_toa_range'].value == 5.0

    def test_full_workflow_cycle_histogram_mode(self, toa_edges):
        """Test full workflow cycle with histogram-mode monitor data."""
        workflow = create_monitor_workflow('monitor_1', toa_edges)
        workflow.build()

        # Create histogram data like Cumulative preprocessor produces
        input_edges = sc.linspace('tof', 0, 10, num=11, unit='ns')
        histogram = sc.DataArray(
            sc.array(dims=['tof'], values=[1.0] * 10, unit='counts'),
            coords={'tof': input_edges},
        )

        # Accumulate data
        workflow.accumulate(
            {'monitor_1': histogram},
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )

        # Finalize to get results
        results = workflow.finalize()

        assert 'cumulative' in results
        assert 'current' in results
        assert 'counts_total' in results
        assert 'counts_in_toa_range' in results

        # Check counts (10 total from input histogram)
        assert results['cumulative'].sum().value == 10.0
        assert results['current'].sum().value == 10.0
        assert results['counts_total'].value == 10.0
        assert results['counts_in_toa_range'].value == 10.0


class TestRegisterMonitorWorkflowSpecs:
    """Tests for explicit spec registration."""

    @pytest.fixture
    def test_instrument(self):
        """Create a minimal test instrument."""
        from ess.livedata.config.instrument import Instrument

        return Instrument(
            name='test_inst_monitor',
            monitors=['monitor_1', 'monitor_2'],
        )

    def test_register_with_empty_source_names_returns_none(self, test_instrument):
        """Explicit registration with empty source names returns None."""
        handle = register_monitor_workflow_specs(test_instrument, source_names=[])
        assert handle is None

    def test_registered_spec_has_correct_group(self, test_instrument):
        """Verify the spec is registered in the monitor_data group."""
        # Explicit registration
        handle = register_monitor_workflow_specs(
            test_instrument, source_names=['monitor_1', 'monitor_2']
        )
        assert handle is not None
        spec = test_instrument.workflow_factory[handle.workflow_id]
        assert spec.group.name == 'monitor_data'

    def test_spec_uses_monitor_data_params(self, test_instrument):
        """Verify the spec uses MonitorDataParams by default."""
        handle = register_monitor_workflow_specs(
            test_instrument, source_names=['monitor_1']
        )
        assert handle is not None

        factory = test_instrument.workflow_factory
        spec = factory[handle.workflow_id]
        assert issubclass(spec.params, MonitorDataParams)

    def test_can_attach_factory_to_handle(self, test_instrument):
        """Test that we can attach the factory to the registered spec."""
        from ess.livedata.config.workflow_spec import WorkflowConfig
        from ess.livedata.workflows.monitor_workflow import create_monitor_workflow

        # Explicit registration
        handle = register_monitor_workflow_specs(
            test_instrument, source_names=['monitor_1', 'monitor_2']
        )
        assert handle is not None

        factory = test_instrument.workflow_factory
        workflow_id = handle.workflow_id

        # Attach factory
        @handle.attach_factory()
        def _factory(source_name: str, params: MonitorDataParams):
            mode = params.coordinate_mode.mode
            if mode == 'wavelength':
                raise NotImplementedError("wavelength mode not yet implemented")
            return create_monitor_workflow(
                source_name=source_name,
                edges=params.get_active_edges(),
                range_filter=params.get_active_range(),
                coordinate_mode=mode,
            )

        # Verify factory works by creating a workflow
        config = WorkflowConfig(
            identifier=workflow_id,
            job_id=JobId(source_name='monitor_1', job_number=uuid.uuid4()),
        )
        workflow = factory.create(
            source_name='monitor_1',
            config=config,
            params=factory.validate_params(config),
        )
        assert workflow is not None
        assert hasattr(workflow, 'accumulate')


@pytest.mark.slow
class TestDreamMonitorWorkflowFactory:
    """Tests for the monitor workflow factory attached to DREAM."""

    @pytest.fixture
    def dream_params_wavelength_mode(self):
        """Create MonitorDataParams with wavelength mode enabled."""
        return MonitorDataParams(
            coordinate_mode=CoordinateModeSettings(mode='wavelength'),
        )

    @pytest.mark.parametrize(
        'monitor_name',
        [
            'monitor_bunker',  # Ltotal 6.62 m
            'monitor_cave',  # Ltotal 72.33 m
        ],
    )
    def test_wavelength_mode_allowed_for_all_monitors(
        self, monitor_name, dream_params_wavelength_mode
    ):
        """Test that wavelength mode is allowed for all DREAM monitors.

        Both monitors fall within the DREAM lookup table range (5-80 m).
        """
        from ess.livedata.config.instruments.dream.specs import instrument
        from ess.livedata.config.workflow_spec import WorkflowId

        instrument.load_factories()
        workflow_id = WorkflowId(
            instrument='dream',
            name='monitor_histogram',
            version=1,
        )
        factory = instrument.workflow_factory.registration(workflow_id).factory

        workflow = factory(monitor_name, dream_params_wavelength_mode)
        assert workflow is not None


@pytest.mark.slow
class TestMonitorWorkflowWavelengthModeHistogramInput:
    """Tests for wavelength coordinate mode with histogram input data.

    These tests require DREAM dependencies (essdiffraction) for the lookup table.
    """

    @pytest.fixture
    def wavelength_edges(self):
        return sc.linspace('wavelength', 0.1, 10.0, num=101, unit='Å')

    @pytest.fixture
    def geometry_filename(self):
        from ess.livedata.preprocessors.detector_data import (
            get_nexus_geometry_filename,
        )

        return get_nexus_geometry_filename('dream')

    @pytest.fixture
    def lookup_table_filename(self):
        import ess.dream

        return ess.dream.workflows._get_lookup_table_filename_from_configuration(
            ess.dream.InstrumentConfiguration.high_flux_BC215
        )

    def test_wavelength_mode_with_histogram_input(
        self, wavelength_edges, geometry_filename, lookup_table_filename
    ):
        """Test wavelength mode workflow with histogram input data.

        Histogram input data from da00/MONITOR_COUNTS.

        This is a regression test for the issue where histogram data with
        frame_time coordinate was not properly handled by the TOA-to-wavelength
        conversion. The essreduce unwrap function expects one of:
        'time_of_flight', 'tof', or 'frame_time' as the coordinate name.
        """
        # Use monitor_cave (Ltotal 72.33 m); both monitors are within the DREAM
        # lookup table range (5-80 m). monitor_bunker has Ltotal of 6.62 m.
        workflow = create_monitor_workflow(
            'monitor_cave',
            wavelength_edges,
            coordinate_mode='wavelength',
            geometry_filename=str(geometry_filename),
        )
        # Inject the spec's binding by hand, as WorkflowFactory.create does.
        workflow.build(
            context_keys={LUT_STREAM_NAMES[MONITOR_LUT_OUTPUT]: MonitorLutContext}
        )

        # Create histogram data like fake_monitors da00 mode produces
        # Using 'frame_time' which is what the production data uses
        input_edges = sc.linspace('frame_time', 0, 71_000_000, num=1001, unit='ns')
        histogram = sc.DataArray(
            sc.array(dims=['frame_time'], values=[1.0] * 1000, unit='counts'),
            coords={'frame_time': input_edges},
        )

        # Accumulate data, with the lookup table arriving as context.
        workflow.accumulate(
            {
                'monitor_cave': histogram,
                LUT_STREAM_NAMES[MONITOR_LUT_OUTPUT]: _streamed_lut(
                    lookup_table_filename
                ),
            },
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )

        # Finalize to get results
        results = workflow.finalize()

        assert 'cumulative' in results
        assert 'current' in results
        assert 'counts_total' in results
        assert 'counts_in_toa_range' in results

        # Check that we got valid results. In wavelength mode, counts may not be
        # exactly preserved due to rebinning - some frame_time bins may fall
        # outside the target wavelength range. We verify non-zero counts to confirm
        # the workflow processed data successfully.
        assert results['cumulative'].sum().value > 0
        assert results['current'].sum().value > 0
        assert results['counts_total'].value > 0


def _streamed_lut(filename) -> sc.DataArray:
    """A file-based table in the wire form the LUT workflow publishes.

    The file is a stand-in for the streamed producer here: these tests are about
    the monitor workflow consuming a table, not about how it was computed.
    """
    from ess.reduce.nexus.types import SourcePulsePattern
    from ess.reduce.unwrap.lut import load_lookup_table_from_file

    from ess.livedata.workflows.lut_blocks import pack_blocks

    return pack_blocks(
        [load_lookup_table_from_file(str(filename), SourcePulsePattern().period)]
    )


# Sentinel so a test can request create_monitor_workflow's own reset_coord default
# rather than passing a value explicitly.
_USE_FACTORY_DEFAULT = object()


@pytest.mark.slow
class TestMonitorMotion:
    """A motorised monitor's position drives the wavelength output (issue #780).

    Mirrors the detector-view dynamic-transform mechanism on a monitor: the
    geometry artifact stores the monitor's motorised translation as a length-0
    NXlog placeholder along its ``depends_on`` chain, and the workflow build
    fills it with the latest sample of a live f144 position stream. The monitor
    workflow itself is unchanged — motion support
    falls out of the same component-agnostic ``StreamProcessorWorkflow`` seam
    the detector uses.

    Drives the real wavelength-mode workflow (DREAM geometry + lookup table) and
    asserts the wavelength spectrum responds to the streamed position: the
    monitor's ``Ltotal`` is a lookup parameter into the time-of-flight table, so
    moving the monitor changes which wavelengths a given arrival time maps to.
    Whether that table is loaded from file or streamed as context does not affect
    the lookup, so this holds for the current file-based table.
    """

    # monitor_cave's depends_on chain holds a single static translation; the
    # geometry file fixture swaps it for a placeholder the stream then drives.
    _PATH = '/entry/instrument/monitor_cave/transformations/translation'

    @pytest.fixture
    def wavelength_edges(self):
        return sc.linspace('wavelength', 0.1, 10.0, num=101, unit='angstrom')

    @pytest.fixture
    def geometry_filename(self, tmp_path: Path) -> str:
        """The DREAM geometry with monitor_cave on a motor, as an artifact stores it."""
        from ess.livedata.preprocessors.detector_data import (
            get_nexus_geometry_filename,
        )

        filename = tmp_path / 'moving_monitor.nxs'
        shutil.copy(get_nexus_geometry_filename('dream'), filename)
        with h5py.File(filename, 'r+') as f:
            attrs = dict(f[self._PATH].attrs)
            del f[self._PATH]
            log = f.create_group(self._PATH)
            log.attrs.update(attrs)
            log.attrs['NX_class'] = 'NXlog'
            log.create_dataset('value', shape=(0,), dtype='float64').attrs['units'] = (
                'm'
            )
            log.create_dataset('time', shape=(0,), dtype='int64').attrs['units'] = 'ns'
        return str(filename)

    @pytest.fixture
    def lookup_table_filename(self):
        import ess.dream

        return str(
            ess.dream.workflows._get_lookup_table_filename_from_configuration(
                ess.dream.InstrumentConfiguration.high_flux_BC215
            )
        )

    @staticmethod
    def _histogram_input() -> sc.DataArray:
        """A flat monitor spectrum across the frame, in arrival-time bins."""
        edges = sc.linspace('frame_time', 0, 71_000_000, num=1001, unit='ns')
        return sc.DataArray(
            sc.array(dims=['frame_time'], values=[1.0] * 1000, unit='counts'),
            coords={'frame_time': edges},
        )

    @staticmethod
    def _position_log(z: float) -> sc.DataArray:
        """An f144 z-position log holding a single sample, in metres."""
        return sc.DataArray(
            sc.array(dims=['time'], values=[z], unit='m'),
            coords={
                'time': sc.array(dims=['time'], values=[0], unit='ns', dtype='int64')
            },
        )

    def _build(
        self,
        *,
        wavelength_edges,
        geometry_filename,
        reset_coord=_USE_FACTORY_DEFAULT,
    ):
        """A wavelength monitor workflow whose monitor_cave position is streamed."""
        extra = (
            {} if reset_coord is _USE_FACTORY_DEFAULT else {'reset_coord': reset_coord}
        )
        workflow = create_monitor_workflow(
            'monitor_cave',
            wavelength_edges,
            coordinate_mode='wavelength',
            geometry_filename=geometry_filename,
            **extra,
        )
        workflow.build(
            context_keys={LUT_STREAM_NAMES[MONITOR_LUT_OUTPUT]: MonitorLutContext},
            transform_streams={self._PATH: 'mon_z'},
        )
        return workflow

    def _cycle(self, workflow, z, *, start, end, lut):
        """Push one window of monitor data with the monitor parked at ``z``.

        The lookup table rides along as context, the way the LUT workflow
        delivers it in production.
        """
        workflow.accumulate(
            {
                'monitor_cave': self._histogram_input(),
                'mon_z': self._position_log(z),
                LUT_STREAM_NAMES[MONITOR_LUT_OUTPUT]: lut,
            },
            start_time=Timestamp.from_ns(start),
            end_time=Timestamp.from_ns(end),
        )
        return workflow.finalize()

    def test_wavelength_output_tracks_streamed_monitor_position(
        self, wavelength_edges, geometry_filename, lookup_table_filename
    ):
        files = {
            'wavelength_edges': wavelength_edges,
            'geometry_filename': geometry_filename,
        }

        lut = _streamed_lut(lookup_table_filename)

        def counts_at(z):
            return self._cycle(self._build(**files), z, start=0, end=1000, lut=lut)[
                'counts_total'
            ].value

        near = counts_at(-4.22)
        far = counts_at(-24.0)

        # Both positions keep the monitor within the lookup table's Ltotal range.
        assert near > 0
        assert far > 0
        # Moving the monitor changes Ltotal, hence the arrival-time -> wavelength
        # mapping, hence how many counts fall in the wavelength range.
        assert near != pytest.approx(far)
        # The streamed value is what drives it: the same position reproduces.
        assert counts_at(-24.0) == pytest.approx(far)

    def test_cumulative_resets_when_monitor_moves(
        self, wavelength_edges, geometry_filename, lookup_table_filename
    ):
        """A move resets the cumulative instead of crashing.

        The monitor workflow defaults to ``reset_coord=MONITOR_TRANSFORM``, so the
        stale pre-move histogram is discarded and the cumulative restarts from the
        new configuration -- after the move it matches the post-move window rather
        than summing across it.
        """
        workflow = self._build(
            wavelength_edges=wavelength_edges,
            geometry_filename=geometry_filename,
        )
        lut = _streamed_lut(lookup_table_filename)
        self._cycle(workflow, -4.22, start=0, end=1000, lut=lut)
        moved = self._cycle(workflow, -24.0, start=1000, end=2000, lut=lut)
        assert sc.allclose(moved['cumulative'].data, moved['current'].data)

    def test_disabling_reset_raises_on_move(
        self, wavelength_edges, geometry_filename, lookup_table_filename
    ):
        """Opting out (``reset_coord=None``) lets a move crash again.

        Documents what the default guards against: a loaded geometry stamps the
        scalar ``monitor_transform`` coord (and wavelength mode carries ``position``
        too), so summing the cumulative across a move raises on the coord mismatch.
        """
        workflow = self._build(
            wavelength_edges=wavelength_edges,
            geometry_filename=geometry_filename,
            reset_coord=None,
        )
        lut = _streamed_lut(lookup_table_filename)
        self._cycle(workflow, -4.22, start=0, end=1000, lut=lut)
        with pytest.raises(sc.DatasetError, match=r'position|monitor_transform'):
            self._cycle(workflow, -24.0, start=1000, end=2000, lut=lut)

    def test_toa_mode_with_geometry_stamps_reset_signal(self, geometry_filename):
        """Uniform with the detector view: a loaded geometry stamps the reset
        signal in TOA mode too, not only wavelength mode. The arrival-time
        spectrum does shift when the monitor moves (the flight path changes), so
        the cumulative must reset there as well.
        """
        edges = sc.linspace('time_of_arrival', 0, 71_000_000, num=11, unit='ns')
        workflow = create_monitor_workflow(
            'monitor_cave',
            edges,
            coordinate_mode='toa',
            geometry_filename=geometry_filename,
        )
        workflow.build(transform_streams={self._PATH: 'mon_z'})

        workflow.accumulate(
            {
                'monitor_cave': self._histogram_input(),
                'mon_z': self._position_log(-4.2),
            },
            start_time=Timestamp.from_ns(0),
            end_time=Timestamp.from_ns(1000),
        )

        current = workflow.finalize()['current']
        assert MONITOR_TRANSFORM in current.coords
        assert current.coords[MONITOR_TRANSFORM].ndim == 0


class TestPixellatedMonitorReset:
    """A pixellated monitor breaks the single-point assumption (issue #780).

    The standard monitor histogram collapses the pixel dimension, dropping the
    per-pixel ``position`` coord, so a position-based reset cannot see a move. The
    0-dim ``monitor_transform`` stamped by the histogram providers survives the
    collapse and resets correctly -- the same signal the detector view uses.
    """

    @staticmethod
    def _edges() -> sc.Variable:
        return sc.linspace('wavelength', 0.5, 3.5, num=4, unit='angstrom')

    @staticmethod
    def _pixellated_monitor(z_positions: list[float]) -> sc.DataArray:
        """Binned monitor events over a pixel dim, tagged with per-pixel position."""
        npix = len(z_positions)
        pixel = sc.array(dims=['event'], values=list(range(npix)) * 3, dtype='int64')
        wavelength = sc.array(
            dims=['event'], values=[1.0, 2.0, 3.0] * npix, unit='angstrom'
        )
        events = sc.DataArray(
            sc.ones(dims=['event'], shape=[3 * npix], unit='counts'),
            coords={'wavelength': wavelength, 'detector_number': pixel},
        )
        binned = events.group('detector_number')
        binned.coords['position'] = sc.vectors(
            dims=['detector_number'],
            values=[[0.0, 0.0, z] for z in z_positions],
            unit='m',
        )
        return binned

    def test_pixel_collapse_drops_position_coord(self):
        """Histogramming sums over pixels, so the per-pixel position coord is gone."""
        hist = histogram_wavelength_monitor(
            self._pixellated_monitor([10.0, 11.0]), self._edges(), geometry=None
        )
        assert 'detector_number' not in hist.dims
        assert 'position' not in hist.coords

    def test_position_reset_silently_fails_for_pixellated_monitor(self):
        """Reset keyed on the dropped ``position`` coord is a no-op: the cumulative
        sums across a move instead of restarting -- the bug this change fixes."""
        cumulative, _ = make_no_copy_accumulator_pair(reset_coords=('position',))
        before = histogram_wavelength_monitor(
            self._pixellated_monitor([10.0, 11.0]), self._edges(), geometry=None
        )
        after = histogram_wavelength_monitor(
            self._pixellated_monitor([20.0, 21.0]), self._edges(), geometry=None
        )
        cumulative.push(before)
        cumulative.push(after)
        assert cumulative.value.sum().value == pytest.approx(
            before.sum().value + after.sum().value
        )

    def test_transform_signal_survives_collapse_and_resets(self):
        """The 0-dim transform stamped by the provider survives the pixel collapse,
        so the default reset coord restarts accumulation on a move."""
        near = sc.spatial.translation(value=[0.0, 0.0, 10.0], unit='m')
        far = sc.spatial.translation(value=[0.0, 0.0, 20.0], unit='m')
        before = histogram_wavelength_monitor(
            self._pixellated_monitor([10.0, 11.0]), self._edges(), geometry=near
        )
        after = histogram_wavelength_monitor(
            self._pixellated_monitor([20.0, 21.0]), self._edges(), geometry=far
        )
        assert MONITOR_TRANSFORM in before.coords  # survived the collapse

        cumulative, _ = make_no_copy_accumulator_pair(reset_coords=(MONITOR_TRANSFORM,))
        cumulative.push(before)
        cumulative.push(after)
        assert sc.identical(cumulative.value, after)
