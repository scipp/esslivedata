# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Integration tests for detector view workflow via StreamProcessor."""

import uuid

import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import RawDetector, SampleRun

from ess.livedata.config.models import (
    ROI,
    Interval,
    PixelWeighting,
    PolygonROI,
    RectangleROI,
)
from ess.livedata.config.roi_names import roi_stream_name
from ess.livedata.config.workflow_spec import JobId, WorkflowId
from ess.livedata.core.job import Job, JobData
from ess.livedata.core.timestamp import Timestamp
from ess.livedata.parameter_models import TimeUnit, TOARange
from ess.livedata.workflows.detector_view.data_source import DetectorNumberSource
from ess.livedata.workflows.detector_view.factory import DetectorViewFactory
from ess.livedata.workflows.detector_view.types import (
    LogicalViewConfig,
    ROIPolygonRequest,
    ROIRectangleRequest,
)
from ess.livedata.workflows.detector_view_specs import (
    DetectorViewParams,
    make_detector_view_params,
)

from .utils import (
    ROI_CONTEXT_DEFAULTS,
    ROI_CONTEXT_KEYS,
    make_fake_detector_number,
    make_fake_nexus_detector_data,
    make_test_factory,
    make_test_params,
)


class TestIntegrationWithStreamProcessor:
    """Integration tests using the full StreamProcessorWorkflow via factory."""

    def test_window_outputs_have_time_coords(self):
        """Test that window outputs have start_time and time coords.

        The factory configures current, counts_total, counts_in_toa_range, and
        roi_spectra_current as window outputs. These should have time coords;
        cumulative outputs should NOT have them (added later by Job).
        """
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        # Add an ROI so roi_spectra outputs are non-empty
        roi = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        rectangle_request = ROI.to_concatenated_data_array({0: roi})

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        # Window outputs should have time coords
        for key in (
            'current',
            'counts_total',
            'counts_in_toa_range',
            'roi_spectra_current',
            'roi_counts_in_range_current',
        ):
            coords = result[key].coords
            assert coords['start_time'].value == 1000, key
            assert coords['time'].value == 2000, key
            assert coords['time'].unit == 'ns', key

        # Cumulative outputs should NOT have time coords at this level.
        # The Job layer (not tested here) adds start_time/time spanning
        # the full job duration to any output that doesn't already have them.
        for key in (
            'cumulative',
            'roi_spectra_cumulative',
            'roi_counts_in_range_cumulative',
            'counts_total_cumulative',
            'counts_in_toa_range_cumulative',
        ):
            coords = result[key].coords
            assert 'start_time' not in coords, key
            assert 'time' not in coords, key

    def test_full_workflow_accumulate_and_finalize(self):
        """Test the full workflow with accumulate and finalize."""
        # Use factory to create workflow (same code path as production)
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )

        # Finalize
        result = workflow.finalize()

        assert 'cumulative' in result
        assert 'current' in result
        assert 'counts_total' in result
        assert 'counts_in_toa_range' in result
        assert 'counts_total_cumulative' in result
        assert 'counts_in_toa_range_cumulative' in result

        # Verify output shapes
        assert result['cumulative'].dims == ('y', 'x')
        assert result['cumulative'].sizes == {'y': 4, 'x': 4}

        # Images go on the wire as float32; the count scalars are sums over the int32
        # histogram, which scipp promotes to int64.
        assert result['cumulative'].dtype == 'float32'
        assert result['current'].dtype == 'float32'
        assert result['counts_total_cumulative'].dtype == 'int64'

    def test_cumulative_accumulates_current_resets(self):
        """Test that cumulative accumulates and current resets after finalize."""
        # Use factory to create workflow (same code path as production)
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        # First batch
        events1 = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events1),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result1 = workflow.finalize()

        cumulative1 = result1['cumulative'].sum().value
        current1 = result1['current'].sum().value
        counts_total_cum1 = result1['counts_total_cumulative'].value
        counts_total_cur1 = result1['counts_total'].value

        # After first finalize, cumulative == current (same data)
        assert cumulative1 == current1
        assert counts_total_cum1 == counts_total_cur1

        # Second batch
        events2 = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )
        workflow.accumulate(
            {'detector': RawDetector[SampleRun](events2)},
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result2 = workflow.finalize()

        cumulative2 = result2['cumulative'].sum().value
        current2 = result2['current'].sum().value
        counts_total_cum2 = result2['counts_total_cumulative'].value
        counts_total_cur2 = result2['counts_total'].value

        # Cumulative should have doubled (events1 + events2)
        assert cumulative2 == pytest.approx(cumulative1 * 2, rel=0.1)
        assert counts_total_cum2 == pytest.approx(counts_total_cum1 * 2, rel=0.1)

        # Current should be approximately the same as first batch (only events2)
        assert current2 == pytest.approx(current1, rel=0.1)
        assert counts_total_cur2 == pytest.approx(counts_total_cur1, rel=0.1)


class TestROISpectraIntegration:
    """Integration tests for ROI spectra with StreamProcessor via factory."""

    def test_roi_spectra_via_context_keys(self):
        """Test ROI spectra extraction via context_keys in StreamProcessorWorkflow."""
        # Use factory to create workflow (same code path as production)
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        # Create fake pre-grouped events (format produced by GroupByPixel preprocessor)
        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        # First, accumulate events without ROI
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result1 = workflow.finalize()

        # Should have empty ROI spectra (no ROIs configured)
        assert result1['roi_spectra_cumulative'].sizes['roi'] == 0
        assert result1['roi_spectra_current'].sizes['roi'] == 0

        # Now add an ROI via context_keys and accumulate more events
        roi = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        rectangle_request = ROI.to_concatenated_data_array({0: roi})

        workflow.accumulate(
            {
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result2 = workflow.finalize()

        # Should now have ROI spectra
        assert result2['roi_spectra_cumulative'].sizes['roi'] == 1
        assert result2['roi_spectra_current'].sizes['roi'] == 1

        # Cumulative should include both batches
        # Current should only include second batch
        cumulative_sum = result2['roi_spectra_cumulative'].sum().value
        current_sum = result2['roi_spectra_current'].sum().value

        # Cumulative should be ~2x current (two batches)
        assert cumulative_sum > current_sum

    def test_roi_outputs_carry_detector_pixels(self):
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)
        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )
        roi = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': ROI.to_concatenated_data_array({3: roi}),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        for mode in ('cumulative', 'current'):
            spectra = result[f'roi_spectra_{mode}']
            counts = result[f'roi_counts_in_range_{mode}']
            assert counts.dims == ('roi',)
            assert counts.coords['roi'].values.tolist() == [3]
            assert counts.values[0] == spectra.sum().value
            assert counts.coords['detector_pixels'].values.tolist() == [4.0]
            assert spectra.coords['detector_pixels'].values.tolist() == [4.0]

    @pytest.mark.parametrize('pixel_weighting', [False, True])
    def test_counts_per_unit_area_match_area_weighted_image_with_reduction(
        self, pixel_weighting: bool
    ):
        # 4 detector pixels of 2 mm² are summed into each pixel of the 2x2 image.
        def fold(da: sc.DataArray, source_name: str) -> sc.DataArray:
            return da.fold(dim='detector_number', sizes={'y': 2, 'x': 2, 'z': 4})

        factory = DetectorViewFactory(
            data_source=DetectorNumberSource(make_fake_detector_number(4, 4)),
            view_config=LogicalViewConfig(
                transform=fold,
                reduction_dim='z',
                pixel_area=lambda _: sc.scalar(2.0, unit='mm**2'),
            ),
        )
        params = make_detector_view_params()(
            pixel_weighting=PixelWeighting(enabled=pixel_weighting)
        )
        workflow = factory.make_workflow('detector', params=params)
        workflow.build(context_keys=ROI_CONTEXT_KEYS)
        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )
        events.bins.unit = 'counts'
        roi = RectangleROI(
            x=Interval(min=0, max=1, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': ROI.to_concatenated_data_array({0: roi}),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        # 2 image pixels of 4 detector pixels with 10 events each
        counts = result['roi_counts_in_range_cumulative']
        assert counts.values.tolist() == [80]
        assert 'detector_pixels' not in counts.coords
        assert sc.identical(
            counts.coords['detector_area'],
            sc.array(dims=['roi'], values=[16.0], unit='mm**2'),
        )
        per_area = counts / counts.coords['detector_area']
        assert per_area.values.tolist() == [5.0]
        image = result['cumulative']
        if pixel_weighting:
            assert image.unit == 'counts/mm**2'
            assert image.values.tolist() == [[5.0] * 2] * 2
        else:
            assert image.unit == 'counts'
            assert image.values.tolist() == [[40.0] * 2] * 2

    def test_roi_counts_in_range_follow_the_range_filter_like_the_image(self):
        factory = make_test_factory(y_size=4, x_size=4)
        params = DetectorViewParams(
            toa_range=TOARange(enabled=True, start=0.0, stop=35.0, unit=TimeUnit.MS)
        )
        workflow = factory.make_workflow('detector', params=params)
        workflow.build(context_keys=ROI_CONTEXT_KEYS)
        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=100
        )
        small = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        full = RectangleROI(
            x=Interval(min=0, max=4, unit=None), y=Interval(min=0, max=4, unit=None)
        )
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': ROI.to_concatenated_data_array({0: small, 1: full}),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        counts = result['roi_counts_in_range_current']
        image = result['current']
        assert counts.values[0] == image['y', 0:2]['x', 0:2].sum().value
        assert counts.values[1] == result['counts_in_toa_range'].value
        # The filter removes events, and only the ROI spectra stay unfiltered.
        assert counts.values[1] < result['roi_spectra_current'].sum().value

    def test_roi_change_recomputes_from_accumulated_histogram(self):
        """Test that changing ROI recomputes spectra from full accumulated data."""
        # Use factory to create workflow (same code path as production)
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        # Create events with some reproducibility
        np.random.seed(42)
        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=100
        )

        # Set initial ROI (small region)
        roi_small = RectangleROI(
            x=Interval(min=0, max=1, unit=None), y=Interval(min=0, max=1, unit=None)
        )
        rectangle_request_small = ROI.to_concatenated_data_array({0: roi_small})

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request_small,
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result1 = workflow.finalize()
        small_roi_sum = result1['roi_spectra_cumulative'].sum().value

        # Change ROI to larger region
        roi_large = RectangleROI(
            x=Interval(min=0, max=4, unit=None), y=Interval(min=0, max=4, unit=None)
        )
        rectangle_request_large = ROI.to_concatenated_data_array({0: roi_large})

        # Accumulate same events again with new ROI
        # (workflow requires dynamic data for accumulation)
        workflow.accumulate(
            {
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request_large,
            },
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result2 = workflow.finalize()
        large_roi_sum = result2['roi_spectra_cumulative'].sum().value

        # Larger ROI should capture more counts from the accumulated data.
        # Even though we added the same events twice, the key point is that
        # the large ROI captures more of the full accumulated histogram.
        # small_roi covers 1/16 of detector (1x1 out of 4x4)
        # large_roi covers full detector (4x4 out of 4x4)
        assert large_roi_sum > small_roi_sum

    def test_roi_readback_is_always_published(self):
        """Test that ROI readback is published on every finalize when ROI is set.

        The current implementation always publishes readbacks when ROIs are
        configured, regardless of whether they changed. This simplifies the
        implementation and ensures downstream consumers always have current state.
        """
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        roi = RectangleROI(
            x=Interval(min=1.0, max=3.0, unit=None),
            y=Interval(min=1.0, max=3.0, unit=None),
        )
        rectangle_request = ROI.to_concatenated_data_array({0: roi})

        # First accumulate with ROI
        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result1 = workflow.finalize()

        # Readback should be published
        assert 'roi_rectangle' in result1

        # Verify readback round-trips correctly
        readback = result1['roi_rectangle']
        recovered_rois = ROI.from_concatenated_data_array(readback)
        assert 0 in recovered_rois
        assert recovered_rois[0].x.min == 1.0
        assert recovered_rois[0].x.max == 3.0

        # Second accumulate with SAME ROI (unchanged)
        workflow.accumulate(
            {
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(2000),
            end_time=Timestamp.from_ns(3000),
        )
        result2 = workflow.finalize()

        # Readback is still published (current behavior: always publish)
        assert 'roi_rectangle' in result2

    def test_stacked_spectra_sorted_by_roi_index(self):
        """Test that ROI spectra are sorted by index in the output.

        When multiple ROIs are configured with non-contiguous indices,
        the stacked output should have them sorted by index.
        """
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        # Create ROIs with indices 5 and 2 (out of order)
        roi_5 = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        roi_2 = RectangleROI(
            x=Interval(min=2, max=4, unit=None), y=Interval(min=2, max=4, unit=None)
        )
        rectangle_request = ROI.to_concatenated_data_array({5: roi_5, 2: roi_2})

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        stacked = result['roi_spectra_current']

        # Should have 2 ROIs
        assert stacked.sizes['roi'] == 2

        # ROI indices should be sorted: [2, 5] not [5, 2]
        roi_indices = list(stacked.coords['roi'].values)
        assert roi_indices == [
            2,
            5,
        ], f"Expected sorted indices [2, 5], got {roi_indices}"


class TestROIDeliveryViaJob:
    """ROI delivery through the real Job under the bound wire names."""

    def test_roi_request_via_job_wire_name_reaches_context(self):
        """ROI arriving under its bound wire name must reach the workflow.

        ROI requests arrive keyed by the wire name ``bind_roi_requests``
        declares, which must be what the routing layer injected as context
        key; a mismatch silently drops every request (empty readback).
        """
        factory = make_test_factory(y_size=4, x_size=4)
        workflow_id = WorkflowId(instrument='dummy', name='detector_view', version=1)
        job_id = JobId(source_name='detector', job_number=uuid.uuid4())
        rectangle_stream = roi_stream_name(workflow_id, 'detector', 'roi_rectangle')
        polygon_stream = roi_stream_name(workflow_id, 'detector', 'roi_polygon')
        context_keys = {
            rectangle_stream: ROIRectangleRequest,
            polygon_stream: ROIPolygonRequest,
        }
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=context_keys)  # as WorkflowFactory.create does

        job = Job(
            job_id=job_id,
            workflow_id=workflow_id,
            workflow=workflow,
            source_names=['detector'],
            input_streams=set(context_keys),
            gating_streams=set(),
        )

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )
        roi = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        rectangle_request = ROI.to_concatenated_data_array({0: roi})

        # Provide defaults for context keys (workflow requires all keys to have values)
        roi_context_defaults = {
            rectangle_stream: RectangleROI.to_concatenated_data_array({}),
            polygon_stream: PolygonROI.to_concatenated_data_array({}),
        }

        data = JobData(
            primary_data={'detector': RawDetector[SampleRun](events)},
            aux_data={**roi_context_defaults, rectangle_stream: rectangle_request},
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        _, result = job.process(data, finalize=True)
        readback = result.data['roi_rectangle']
        # Non-empty readback means the request reached set_context; a dropped
        # request yields an empty 'bounds' dim.
        assert readback.sizes.get('bounds', 0) > 0
        recovered = ROI.from_concatenated_data_array(readback)
        assert 0 in recovered


class TestUnitHandling:
    """Tests for unit handling in detector view workflow."""

    def test_toa_edges_with_microsecond_units(self):
        """Test that TOA edges in microseconds work correctly.

        The workflow should handle unit conversion internally and produce
        output with the user-specified unit.
        """
        from ess.livedata.parameter_models import TimeUnit, TOAEdges

        # Create params with microsecond TOA edges
        # Events have event_time_offset in nanoseconds (0-71ms = 0-71000 us)
        params = DetectorViewParams(
            toa_edges=TOAEdges(start=0.0, stop=80000.0, num_bins=10, unit=TimeUnit.US)
        )

        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=params)
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        # Output should have events binned
        assert result['current'].sum().value > 0

        # Verify the output has the expected histogram dimension
        # (time_of_arrival from the edges, projected down to 2D for detector image)
        assert result['current'].dims == ('y', 'x')

    def test_roi_spectra_output_structure(self):
        """Test that ROI spectra output has correct structure and units.

        The output should be a 2D DataArray with dims (roi, toa_dim) and
        have the correct coordinates and unit.
        """
        factory = make_test_factory(y_size=4, x_size=4)
        workflow = factory.make_workflow('detector', params=make_test_params())
        workflow.build(context_keys=ROI_CONTEXT_KEYS)

        events = make_fake_nexus_detector_data(
            y_size=4, x_size=4, n_events_per_pixel=10
        )

        roi = RectangleROI(
            x=Interval(min=0, max=2, unit=None), y=Interval(min=0, max=2, unit=None)
        )
        rectangle_request = ROI.to_concatenated_data_array({0: roi})

        workflow.accumulate(
            {
                **ROI_CONTEXT_DEFAULTS,
                'detector': RawDetector[SampleRun](events),
                'roi_rectangle': rectangle_request,
            },
            start_time=Timestamp.from_ns(1000),
            end_time=Timestamp.from_ns(2000),
        )
        result = workflow.finalize()

        spectra = result['roi_spectra_current']

        # Should be 2D: (roi, spectral_dim)
        assert spectra.ndim == 2
        assert 'roi' in spectra.dims

        # Should have roi coordinate
        assert 'roi' in spectra.coords

        # Second dimension should be time_of_arrival (the spectral dimension)
        assert 'time_of_arrival' in spectra.dims

        # Data should have a unit (dimensionless from histogram)
        assert spectra.data.unit is not None
