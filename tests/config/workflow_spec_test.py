# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import uuid
from typing import Annotated, ClassVar

import pytest
import scipp as sc
from pydantic import BaseModel, Field

from ess.livedata.config.spectral_coords import SpectralAxis
from ess.livedata.config.workflow_spec import (
    REDUCTION,
    TIMESERIES,
    AuxInput,
    AuxSources,
    CumulativeOutput,
    JobId,
    NoParams,
    OutputView,
    SeriesOutput,
    Temporality,
    WindowOutput,
    WorkflowConfig,
    WorkflowId,
    WorkflowOutputsBase,
    WorkflowSpec,
)
from ess.livedata.workflows.detector_view_specs import CoordinateModeSettings


class SimpleTestOutputs(WorkflowOutputsBase):
    """Simple outputs model for testing."""

    result: sc.DataArray = Field(title='Result')


@pytest.fixture
def sample_workflow_id() -> WorkflowId:
    return WorkflowId(
        instrument="INSTRUMENT",
        name="NAME",
        version=1,
    )


@pytest.fixture
def sample_workflow_config(sample_workflow_id: WorkflowId) -> WorkflowConfig:
    return WorkflowConfig(
        identifier=sample_workflow_id,
        job_id=JobId(source_name="test_source", job_number=uuid.uuid4()),
        params={"param1": 10, "param2": "value"},
    )


class TestWorkflowId:
    def test_validates_from_nested_object(self) -> None:
        wid = WorkflowId.model_validate(
            {"instrument": "bifrost", "name": "monitor_histogram", "version": 1}
        )
        assert wid == WorkflowId(
            instrument="bifrost", name="monitor_histogram", version=1
        )

    def test_validates_from_contract_string(self) -> None:
        """The instrument/name/version string exported in device_contract.yaml
        validates directly, so NICOS can send it verbatim in a reset command."""
        wid = WorkflowId.model_validate("bifrost/monitor_histogram/1")
        assert wid == WorkflowId(
            instrument="bifrost", name="monitor_histogram", version=1
        )
        assert isinstance(wid.version, int)

    def test_string_and_nested_forms_are_equal(self) -> None:
        assert WorkflowId.model_validate("bifrost/monitor_histogram/1") == (
            WorkflowId.model_validate(
                {"instrument": "bifrost", "name": "monitor_histogram", "version": 1}
            )
        )

    def test_str_round_trips_through_validation(self) -> None:
        wid = WorkflowId(instrument="bifrost", name="monitor_histogram", version=1)
        assert WorkflowId.model_validate(str(wid)) == wid

    def test_from_string_delegates_to_validation(self) -> None:
        assert WorkflowId.from_string("dummy/x/2") == WorkflowId(
            instrument="dummy", name="x", version=2
        )

    @pytest.mark.parametrize("bad", ["a/b", "a/b/c/d", "a/b/c/", "no-slashes"])
    def test_malformed_string_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError, match="Invalid WorkflowId string format"):
            WorkflowId.model_validate(bad)


class TestWorkflowSpecAuxSources:
    """Tests for WorkflowSpec.aux_sources field."""

    def test_workflow_spec_without_aux_sources(self) -> None:
        """Test that WorkflowSpec can be created without aux_sources."""
        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=SimpleTestOutputs,
            group=REDUCTION,
        )
        assert spec.aux_sources is None

    def test_workflow_spec_with_aux_sources_model(self) -> None:
        """Test WorkflowSpec with aux_sources as an AuxSources instance."""
        aux = AuxSources(
            {
                'monitor': AuxInput(
                    choices=('monitor1', 'monitor2'),
                    default='monitor1',
                    title='Monitor',
                    description='Select which monitor to use',
                )
            }
        )

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            aux_sources=aux,
            outputs=SimpleTestOutputs,
            group=REDUCTION,
        )
        assert spec.aux_sources is not None
        assert isinstance(spec.aux_sources, AuxSources)


class TestWorkflowSpecOutputs:
    """Tests for WorkflowSpec.outputs field and get_output_template()."""

    def test_workflow_spec_with_outputs_model(self) -> None:
        """Test WorkflowSpec with outputs as a Pydantic model."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[0], unit='counts'),
                    coords={'x': sc.arange('x', 0, unit='m')},
                ),
                title='Result',
                description='Test output',
            )

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=TestOutputs,
            group=REDUCTION,
        )
        assert spec.outputs is TestOutputs

    def test_get_output_template_returns_dataarray(self) -> None:
        """Test that get_output_template returns a DataArray from default_factory."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x', 'y'], shape=[0, 0], unit='counts'),
                    coords={
                        'x': sc.arange('x', 0, unit='m'),
                        'y': sc.arange('y', 0, unit='m'),
                    },
                ),
                title='Result',
            )

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=TestOutputs,
            group=REDUCTION,
        )

        template = spec.get_output_template('result')

        assert template is not None
        assert isinstance(template, sc.DataArray)
        assert template.dims == ('x', 'y')
        assert set(template.coords.keys()) == {'x', 'y'}
        assert template.unit == 'counts'

    def test_get_output_template_returns_none_for_missing_output(self) -> None:
        """Test that get_output_template returns None for non-existent output."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[0]),
                    coords={'x': sc.arange('x', 0)},
                )
            )

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=TestOutputs,
            group=REDUCTION,
        )

        template = spec.get_output_template('nonexistent')
        assert template is None

    def test_get_output_template_returns_none_without_default_factory(
        self,
    ) -> None:
        """Test that get_output_template returns None without default_factory."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(title='Result')

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=TestOutputs,
            group=REDUCTION,
        )

        template = spec.get_output_template('result')
        assert template is None

    def test_get_output_template_creates_fresh_instances(self) -> None:
        """Test that get_output_template creates a new instance each time."""

        class TestOutputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[0]),
                    coords={'x': sc.arange('x', 0)},
                )
            )

        spec = WorkflowSpec(
            instrument="test",
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            outputs=TestOutputs,
            group=REDUCTION,
        )

        template1 = spec.get_output_template('result')
        template2 = spec.get_output_template('result')

        # Should be different instances (not the same mutable object)
        assert template1 is not template2


class _CouplingParams(BaseModel):
    coordinate_mode: BaseModel = Field(
        default_factory=BaseModel, title="Coordinate Mode"
    )
    toa_edges: BaseModel = Field(
        default_factory=BaseModel, title="Time of Arrival Edges"
    )
    toa_range: BaseModel = Field(
        default_factory=BaseModel, title="Time of Arrival Range"
    )


class _CouplingOutputs(WorkflowOutputsBase):
    output_views: ClassVar[tuple[OutputView, ...]] = (
        OutputView(
            name='histogram',
            title='Histogram',
            fields=('histogram',),
            params=('coordinate_mode', 'toa_edges'),
        ),
        OutputView(
            name='total',
            title='Total',
            fields=('total',),
        ),
        OutputView(
            name='total_in_range',
            title='Total in range',
            fields=('total_in_range',),
            params=('coordinate_mode', 'toa_range'),
        ),
    )

    histogram: sc.DataArray = Field(title='Histogram')
    total: sc.DataArray = Field(title='Total')
    total_in_range: sc.DataArray = Field(title='Total in range')


def _coupling_spec(params: type[BaseModel] = _CouplingParams) -> WorkflowSpec:
    return WorkflowSpec(
        instrument="test",
        name="test_workflow",
        version=1,
        title="Test Workflow",
        description="A test workflow",
        params=params,
        outputs=_CouplingOutputs,
        group=REDUCTION,
    )


class TestParamOutputCoupling:
    """Tests for OutputView.params and the WorkflowSpec coupling resolvers."""

    def test_output_view_params_default_empty(self) -> None:
        view = OutputView(name='x', title='X', fields=('x',))
        assert view.params == ()

    def test_get_output_param_titles_resolves_in_model_order(self) -> None:
        # Declared params order is (coordinate_mode, toa_edges) but resolution
        # follows params-model field order.
        spec = _coupling_spec()
        assert spec.get_output_param_titles('histogram') == [
            'Coordinate Mode',
            'Time of Arrival Edges',
        ]

    def test_get_output_param_titles_empty_for_uncoupled_output(self) -> None:
        assert _coupling_spec().get_output_param_titles('total') == []

    def test_get_output_param_titles_empty_for_unknown_view(self) -> None:
        assert _coupling_spec().get_output_param_titles('nonexistent') == []

    def test_get_output_param_titles_empty_without_params(self) -> None:
        assert (
            _coupling_spec(params=NoParams).get_output_param_titles('histogram') == []
        )

    def test_get_output_param_titles_skips_absent_params(self) -> None:
        # An output may be shared with a params variant lacking some fields;
        # absent names are skipped rather than raising.
        class PartialParams(BaseModel):
            coordinate_mode: BaseModel = Field(
                default_factory=BaseModel, title="Coordinate Mode"
            )

        spec = _coupling_spec(params=PartialParams)
        assert spec.get_output_param_titles('histogram') == ['Coordinate Mode']

    def test_get_param_output_titles_inverts_the_mapping(self) -> None:
        assert _coupling_spec().get_param_output_titles() == {
            'coordinate_mode': ['Histogram', 'Total in range'],
            'toa_edges': ['Histogram'],
            'toa_range': ['Total in range'],
        }

    def test_get_param_output_titles_skips_absent_params(self) -> None:
        class PartialParams(BaseModel):
            coordinate_mode: BaseModel = Field(
                default_factory=BaseModel, title="Coordinate Mode"
            )

        assert _coupling_spec(params=PartialParams).get_param_output_titles() == {
            'coordinate_mode': ['Histogram', 'Total in range'],
        }


class TestWorkflowConfigAuxSourceNames:
    """Tests for WorkflowConfig.aux_source_names field."""

    def test_workflow_config_default_aux_source_names(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test that WorkflowConfig has empty aux_source_names by default."""
        config = WorkflowConfig(
            identifier=sample_workflow_id,
            job_id=JobId(source_name="test_source", job_number=uuid.uuid4()),
        )
        assert config.aux_source_names == {}

    def test_workflow_config_with_aux_source_names(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test that WorkflowConfig can store aux_source_names as dict."""
        config = WorkflowConfig(
            identifier=sample_workflow_id,
            job_id=JobId(source_name="test_source", job_number=uuid.uuid4()),
            aux_source_names={"monitor": "monitor1", "rotation": "rotation_a"},
        )
        assert config.aux_source_names == {
            "monitor": "monitor1",
            "rotation": "rotation_a",
        }

    def test_workflow_config_serialization_with_aux_source_names(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test that WorkflowConfig with aux_source_names serializes correctly."""
        job_id = JobId(source_name="test_source", job_number=uuid.uuid4())
        config = WorkflowConfig(
            identifier=sample_workflow_id,
            job_id=job_id,
            aux_source_names={"monitor": "monitor2"},
            params={"param1": 10},
        )

        dumped = config.model_dump()
        loaded = WorkflowConfig.model_validate(dumped)

        assert loaded.aux_source_names == {"monitor": "monitor2"}
        assert loaded.params == {"param1": 10}


class TestWorkflowConfigFromParams:
    """Tests for WorkflowConfig.from_params() helper method."""

    def test_from_params_with_all_arguments(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test from_params with params and aux_source_names."""
        params = {"param1": 20, "param2": "custom"}
        aux_sources = {"monitor": "monitor1"}
        job_id = JobId(source_name="test_source", job_number=uuid.uuid4())

        config = WorkflowConfig.from_params(
            workflow_id=sample_workflow_id,
            job_id=job_id,
            params=params,
            aux_source_names=aux_sources,
        )

        assert config.identifier == sample_workflow_id
        assert config.params == {"param1": 20, "param2": "custom"}
        assert config.aux_source_names == {"monitor": "monitor1"}
        assert config.job_id == job_id

    def test_from_params_with_none_params(self, sample_workflow_id: WorkflowId) -> None:
        """Test from_params with no params (None)."""
        job_id = JobId(source_name="test_source", job_number=uuid.uuid4())
        config = WorkflowConfig.from_params(
            workflow_id=sample_workflow_id,
            job_id=job_id,
            aux_source_names=None,
        )

        assert config.identifier == sample_workflow_id
        assert config.params == {}
        assert config.aux_source_names == {}
        assert config.job_id == job_id

    def test_from_params_with_custom_job_id(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test from_params with explicit job_id."""
        custom_job_id = JobId(source_name="custom_source", job_number=uuid.uuid4())

        config = WorkflowConfig.from_params(
            workflow_id=sample_workflow_id,
            job_id=custom_job_id,
        )

        assert config.job_id == custom_job_id

    def test_from_params_with_complex_params(
        self, sample_workflow_id: WorkflowId
    ) -> None:
        """Test from_params with complex nested dict params."""
        params = {"nested_value": 10, "string_list": ["x", "y", "z"]}
        job_id = JobId(source_name="test_source", job_number=uuid.uuid4())

        config = WorkflowConfig.from_params(
            workflow_id=sample_workflow_id,
            job_id=job_id,
            params=params,
        )

        assert isinstance(config.params, dict)
        assert config.params == {"nested_value": 10, "string_list": ["x", "y", "z"]}


class TestAuxSourcesConstruction:
    """Tests for AuxSources construction and get_defaults()."""

    def test_string_shorthand_creates_single_fixed_choice(self) -> None:
        aux = AuxSources({'rotation': 'det_rotation'})
        inp = aux.inputs['rotation']
        assert inp.choices == ('det_rotation',)
        assert inp.default == 'det_rotation'

    def test_string_shorthand_leaves_title_empty(self) -> None:
        aux = AuxSources({'rotation': 'det_rotation'})
        assert aux.inputs['rotation'].title == ''

    def test_aux_input_preserves_metadata(self) -> None:
        aux = AuxSources(
            {
                'monitor': AuxInput(
                    choices=('mon1', 'mon2'),
                    default='mon1',
                    title='Monitor',
                    description='Select monitor',
                ),
            }
        )
        inp = aux.inputs['monitor']
        assert inp.choices == ('mon1', 'mon2')
        assert inp.default == 'mon1'
        assert inp.title == 'Monitor'
        assert inp.description == 'Select monitor'

    def test_get_defaults_single_input(self) -> None:
        aux = AuxSources({'monitor': 'mon1'})
        assert aux.get_defaults() == {'monitor': 'mon1'}

    def test_get_defaults_multiple_inputs(self) -> None:
        aux = AuxSources(
            {
                'incident': AuxInput(choices=('mon1', 'mon2'), default='mon1'),
                'transmission': AuxInput(choices=('mon3', 'mon4'), default='mon4'),
            }
        )
        assert aux.get_defaults() == {'incident': 'mon1', 'transmission': 'mon4'}

    def test_inputs_returns_copy(self) -> None:
        aux = AuxSources({'a': 'x'})
        inputs1 = aux.inputs
        inputs2 = aux.inputs
        assert inputs1 is not inputs2
        assert inputs1 == inputs2


class TestAuxSourcesRender:
    """Tests for AuxSources render() method."""

    def test_default_render_returns_fixed_values(self) -> None:
        aux_sources = AuxSources({'monitor': 'monitor1'})

        assert aux_sources.render() == {'monitor': 'monitor1'}

    def test_render_with_selections_overrides_defaults(self) -> None:
        aux_sources = AuxSources(
            {
                'monitor': AuxInput(choices=('mon1', 'mon2'), default='mon1'),
            }
        )

        rendered = aux_sources.render(selections={'monitor': 'mon2'})

        assert rendered == {'monitor': 'mon2'}

    def test_render_with_partial_selections(self) -> None:
        aux_sources = AuxSources(
            {
                'a': AuxInput(choices=('x', 'y'), default='x'),
                'b': AuxInput(choices=('p', 'q'), default='p'),
            }
        )

        rendered = aux_sources.render(selections={'a': 'y'})

        assert rendered == {'a': 'y', 'b': 'p'}

    def test_render_ignores_unknown_selection_keys(self) -> None:
        aux_sources = AuxSources({'monitor': 'mon1'})

        rendered = aux_sources.render(
            selections={'monitor': 'mon1', 'unknown': 'ignored'}
        )

        assert rendered == {'monitor': 'mon1'}

    def test_render_with_none_selections_uses_defaults(self) -> None:
        aux_sources = AuxSources({'monitor': 'mon1'})

        assert aux_sources.render(selections=None) == {'monitor': 'mon1'}

    def test_render_with_multiple_fields(self) -> None:
        aux_sources = AuxSources(
            {
                'incident_monitor': 'monitor1',
                'transmission_monitor': 'monitor2',
            }
        )

        assert aux_sources.render() == {
            'incident_monitor': 'monitor1',
            'transmission_monitor': 'monitor2',
        }


class TestJobId:
    """Test cases for JobId."""

    def test_str_format(self) -> None:
        """Test that __str__ returns source_name/job_number format."""
        import uuid

        job_number = uuid.uuid4()
        job_id = JobId(source_name='detector', job_number=job_number)

        result = str(job_id)

        assert result == f'detector/{job_number}'

    def test_str_with_different_source_names(self) -> None:
        """Test __str__ with various source_name values."""
        import uuid

        test_cases = ['detector', 'monitor', 'mantle', 'source_1']

        for source_name in test_cases:
            job_number = uuid.uuid4()
            job_id = JobId(source_name=source_name, job_number=job_number)

            result = str(job_id)

            assert result == f'{source_name}/{job_number}'
            assert '/' in result
            assert result.startswith(source_name + '/')

    def test_str_ensures_uniqueness_across_detectors(self) -> None:
        """Test that __str__ provides unique identifiers for different detectors."""
        import uuid

        job_number = uuid.uuid4()  # Same job number
        job_id_1 = JobId(source_name='detector_1', job_number=job_number)
        job_id_2 = JobId(source_name='detector_2', job_number=job_number)

        # Should be different due to different source names
        assert str(job_id_1) != str(job_id_2)
        assert str(job_id_1) == f'detector_1/{job_number}'
        assert str(job_id_2) == f'detector_2/{job_number}'


class TestTemporality:
    """Tests for the per-field Temporality declaration."""

    class Outputs(WorkflowOutputsBase):
        current: WindowOutput = Field(title='Current')
        total: CumulativeOutput = Field(title='Total')
        readings: SeriesOutput = Field(title='Readings')
        readback: sc.DataArray = Field(title='Readback')

    @pytest.mark.parametrize(
        ('field_name', 'expected'),
        [
            ('current', Temporality.window),
            ('total', Temporality.cumulative),
            ('readings', Temporality.series),
        ],
    )
    def test_returns_declared_temporality(
        self, field_name: str, expected: Temporality
    ) -> None:
        assert self.Outputs.temporality(field_name) is expected

    def test_undeclared_field_defaults_to_cumulative(self) -> None:
        assert self.Outputs.temporality('readback') is Temporality.cumulative

    def test_fields_with_selects_by_temporality(self) -> None:
        assert self.Outputs.fields_with(Temporality.window) == ('current',)
        assert self.Outputs.fields_with(Temporality.series) == ('readings',)
        assert self.Outputs.fields_with(Temporality.cumulative) == ('total', 'readback')

    def test_declaration_is_inherited_and_overridable(self) -> None:
        class Derived(self.Outputs):
            readback: WindowOutput = Field(title='Readback')
            extra: WindowOutput = Field(title='Extra')

        assert Derived.temporality('current') is Temporality.window
        assert Derived.fields_with(Temporality.window) == (
            'current',
            'readback',
            'extra',
        )

    def test_unknown_field_raises(self) -> None:
        with pytest.raises(KeyError):
            self.Outputs.temporality('nonexistent')


class TestFindTimeseriesOutputs:
    """Tests for find_timeseries_outputs() helper function."""

    def test_finds_0d_series_output(self) -> None:
        """Test that 0-D outputs declaring Temporality.series are found."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        class TimeseriesOutputs(WorkflowOutputsBase):
            delta: SeriesOutput = Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
            )

        workflow_id = WorkflowId(instrument='test', name='test', version=1)
        spec = WorkflowSpec(
            instrument='test',
            name='test',
            version=1,
            title='Test',
            description='Test',
            outputs=TimeseriesOutputs,
            source_names=['source1', 'source2'],
            group=TIMESERIES,
        )

        results = find_timeseries_outputs({workflow_id: spec})

        # Should find 2 entries (one per source_name)
        assert len(results) == 2
        assert (workflow_id, 'source1', 'delta') in results
        assert (workflow_id, 'source2', 'delta') in results

    def test_ignores_multidimensional_outputs(self) -> None:
        """Test that outputs with ndim > 0 are not identified as timeseries."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        class NonTimeseriesOutputs(WorkflowOutputsBase):
            histogram: WindowOutput = Field(
                default_factory=lambda: sc.DataArray(sc.zeros(dims=['x'], shape=[10])),
            )

        workflow_id = WorkflowId(instrument='test', name='test', version=1)
        spec = WorkflowSpec(
            instrument='test',
            name='test',
            version=1,
            title='Test',
            description='Test',
            outputs=NonTimeseriesOutputs,
            source_names=['source1'],
            group=REDUCTION,
        )

        results = find_timeseries_outputs({workflow_id: spec})

        assert len(results) == 0

    def test_ignores_cumulative_outputs(self) -> None:
        """Test that 0-D cumulative outputs are not identified as timeseries."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        class NoTimeCoordOutputs(WorkflowOutputsBase):
            value: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
            )

        workflow_id = WorkflowId(instrument='test', name='test', version=1)
        spec = WorkflowSpec(
            instrument='test',
            name='test',
            version=1,
            title='Test',
            description='Test',
            outputs=NoTimeCoordOutputs,
            source_names=['source1'],
            group=REDUCTION,
        )

        results = find_timeseries_outputs({workflow_id: spec})

        assert len(results) == 0

    def test_ignores_outputs_without_default_factory(self) -> None:
        """Test that outputs without default_factory are skipped."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        class NoFactoryOutputs(WorkflowOutputsBase):
            delta: sc.DataArray = Field(title='Delta')

        workflow_id = WorkflowId(instrument='test', name='test', version=1)
        spec = WorkflowSpec(
            instrument='test',
            name='test',
            version=1,
            title='Test',
            description='Test',
            outputs=NoFactoryOutputs,
            source_names=['source1'],
            group=REDUCTION,
        )

        results = find_timeseries_outputs({workflow_id: spec})

        assert len(results) == 0

    def test_empty_registry_returns_empty_list(self) -> None:
        """Test that empty registry returns empty list."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        results = find_timeseries_outputs({})

        assert results == []

    def test_multiple_workflows_combined(self) -> None:
        """Test that timeseries from multiple workflows are combined."""
        from ess.livedata.config.workflow_spec import find_timeseries_outputs

        class TimeseriesOutputs(WorkflowOutputsBase):
            delta: SeriesOutput = Field(
                default_factory=lambda: sc.DataArray(sc.scalar(0.0)),
            )

        class NonTimeseriesOutputs(WorkflowOutputsBase):
            histogram: sc.DataArray = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[10]),
                ),
            )

        workflow_id_1 = WorkflowId(instrument='test', name='ts1', version=1)
        workflow_id_2 = WorkflowId(instrument='test', name='det1', version=1)

        spec1 = WorkflowSpec(
            instrument='test',
            name='ts1',
            version=1,
            title='TS 1',
            description='Test',
            outputs=TimeseriesOutputs,
            source_names=['src1'],
            group=TIMESERIES,
        )
        spec2 = WorkflowSpec(
            instrument='test',
            name='det1',
            version=1,
            title='Det 1',
            description='Test',
            outputs=NonTimeseriesOutputs,
            source_names=['src2'],
            group=REDUCTION,
        )

        results = find_timeseries_outputs({workflow_id_1: spec1, workflow_id_2: spec2})

        # Only workflow_id_1 has timeseries outputs
        assert len(results) == 1
        assert (workflow_id_1, 'src1', 'delta') in results


class TestOutputViews:
    """Tests for OutputView declaration and resolution."""

    def test_default_fallback_one_view_per_field(self) -> None:
        """Outputs without ``output_views`` get one view per pydantic field."""

        class Outputs(WorkflowOutputsBase):
            result: sc.DataArray = Field(title='I(Q)')
            transmission: sc.DataArray = Field(title='Transmission')

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )
        views = spec.get_output_views()
        assert [v.name for v in views] == ['result', 'transmission']
        assert [v.title for v in views] == ['I(Q)', 'Transmission']
        # Default fallback creates views with field names as tuple; windowing is
        # derived from field Temporality annotations (defaulting to cumulative).
        assert views[0].fields == ('result',)

    def test_declared_views_take_precedence(self) -> None:
        """When ``output_views`` is declared, it overrides the fallback."""

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(
                    name='histogram',
                    title='Histogram',
                    fields=('cumulative', 'current'),
                ),
            )
            cumulative: CumulativeOutput = Field(title='cumulative-field')
            current: WindowOutput = Field(title='current-field')

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )
        views = spec.get_output_views()
        assert [v.name for v in views] == ['histogram']
        assert views[0].title == 'Histogram'

    def test_get_output_view_returns_none_for_unknown(self) -> None:
        class Outputs(WorkflowOutputsBase):
            result: sc.DataArray = Field()

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )
        assert spec.get_output_view('nonexistent') is None

    def test_get_output_template_via_view(self) -> None:
        """``get_output_template`` resolves a view name to its backing field."""

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(
                    name='histogram',
                    title='Histogram',
                    fields=('cumulative', 'current'),
                ),
            )
            cumulative: CumulativeOutput = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[3], unit='counts')
                )
            )
            current: WindowOutput = Field(
                default_factory=lambda: sc.DataArray(
                    sc.zeros(dims=['x'], shape=[3], unit='counts')
                )
            )

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )
        template = spec.get_output_template('histogram')
        assert template is not None
        assert template.dims == ('x',)

    def test_validator_rejects_duplicate_view_titles(self) -> None:
        """Two views sharing the same title fail validation."""

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='a', title='Same', fields=('field_a',)),
                OutputView(name='b', title='Same', fields=('field_b',)),
            )
            field_a: sc.DataArray = Field()
            field_b: sc.DataArray = Field()

        with pytest.raises(ValueError, match='unique'):
            WorkflowSpec(
                instrument='test',
                name='wf',
                version=1,
                title='T',
                description='D',
                outputs=Outputs,
                group=REDUCTION,
            )

    def test_validator_accepts_unique_view_titles(self) -> None:
        """Two views with distinct titles are accepted."""

        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='a', title='A', fields=('field_a',)),
                OutputView(name='b', title='B', fields=('field_b',)),
            )
            field_a: sc.DataArray = Field()
            field_b: sc.DataArray = Field()

        spec = WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=Outputs,
            group=REDUCTION,
        )
        assert [v.title for v in spec.get_output_views()] == ['A', 'B']


class TestViewResolution:
    """Tests for resolving a view to a field by window mode and spectral axis."""

    def _spec(self, outputs: type[WorkflowOutputsBase]) -> WorkflowSpec:
        return WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            outputs=outputs,
            group=REDUCTION,
        )

    def test_rejects_two_fields_backing_the_same_windowing(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: WindowOutput = Field(title='A')
            b: WindowOutput = Field(title='B')

        with pytest.raises(ValueError, match="multiple fields backing 'per_update'"):
            self._spec(Outputs)

    def test_rejects_missing_annotation_colliding_on_cumulative(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: sc.DataArray = Field(title='A')
            b: sc.DataArray = Field(title='B')

        with pytest.raises(ValueError, match="multiple fields backing 'since_start'"):
            self._spec(Outputs)

    def test_accepts_distinct_windowings(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: CumulativeOutput = Field(title='A')
            b: WindowOutput = Field(title='B')

        spec = self._spec(Outputs)
        assert spec.field_for('v', 'since_start', SpectralAxis.toa) == 'a'
        assert spec.field_for('v', 'per_update', SpectralAxis.toa) == 'b'
        assert spec.windowing_options('v') == frozenset({'since_start', 'per_update'})

    def test_series_field_backs_per_update_only(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('delta',)),
            )
            delta: SeriesOutput = Field(title='Delta')

        spec = self._spec(Outputs)
        assert spec.windowing_options('v') == frozenset({'per_update'})
        assert spec.field_for('v', 'since_start', SpectralAxis.toa) == 'delta'

    def test_unannotated_view_ignores_spectral_axis(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: CumulativeOutput = Field(title='A')
            b: WindowOutput = Field(title='B')

        spec = self._spec(Outputs)
        assert spec.spectral_axis_options('v') == frozenset()
        assert spec.field_for('v', 'since_start', SpectralAxis.wavelength) == 'a'

    def test_resolves_by_window_mode_and_spectral_axis(self) -> None:
        spec = self._spec(_BothAxesOutputs)
        assert spec.spectral_axis_options('v') == frozenset(SpectralAxis)
        assert spec.windowing_options('v') == frozenset({'since_start', 'per_update'})
        assert spec.field_for('v', 'since_start', SpectralAxis.toa) == 'cumulative'
        assert spec.field_for('v', 'per_update', SpectralAxis.toa) == 'current'
        assert (
            spec.field_for('v', 'since_start', SpectralAxis.wavelength)
            == 'cumulative_wavelength'
        )
        assert (
            spec.field_for('v', 'per_update', SpectralAxis.wavelength)
            == 'current_wavelength'
        )

    def test_window_mode_and_spectral_axis_fall_back_independently(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('total',)),
            )
            total: Annotated[
                sc.DataArray, Temporality.window, SpectralAxis.wavelength
            ] = Field(title='Total')

        spec = self._spec(Outputs)
        assert spec.spectral_axis_options('v') == frozenset({SpectralAxis.wavelength})
        assert spec.field_for('v', 'since_start', SpectralAxis.toa) == 'total'

    def test_rejects_two_fields_backing_the_same_pair(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: Annotated[sc.DataArray, SpectralAxis.toa] = Field(title='A')
            b: Annotated[sc.DataArray, SpectralAxis.toa] = Field(title='B')

        with pytest.raises(
            ValueError, match="backing 'since_start' on spectral axis 'toa'"
        ):
            self._spec(Outputs)

    def test_rejects_mixing_annotated_and_unannotated_fields(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b')),
            )
            a: Annotated[sc.DataArray, SpectralAxis.toa] = Field(title='A')
            b: WindowOutput = Field(title='B')

        with pytest.raises(ValueError, match='mixes fields with and without'):
            self._spec(Outputs)

    def test_rejects_window_mode_missing_on_one_axis(self) -> None:
        class Outputs(WorkflowOutputsBase):
            output_views: ClassVar[tuple[OutputView, ...]] = (
                OutputView(name='v', title='V', fields=('a', 'b', 'c')),
            )
            a: Annotated[sc.DataArray, SpectralAxis.toa] = Field(title='A')
            b: Annotated[WindowOutput, SpectralAxis.toa] = Field(title='B')
            c: Annotated[sc.DataArray, SpectralAxis.wavelength] = Field(title='C')

        with pytest.raises(ValueError, match='does not back every window mode'):
            self._spec(Outputs)


class TestPublishedSpectralAxes:
    @staticmethod
    def _spec(params: type[BaseModel]) -> WorkflowSpec:
        return WorkflowSpec(
            instrument='test',
            name='wf',
            version=1,
            title='T',
            description='D',
            params=params,
            outputs=_BothAxesOutputs,
            group=REDUCTION,
        )

    @pytest.mark.parametrize(
        ('mode', 'axes'),
        [
            ('toa', (SpectralAxis.toa,)),
            ('wavelength', (SpectralAxis.wavelength,)),
            ('both', (SpectralAxis.toa, SpectralAxis.wavelength)),
        ],
    )
    def test_follows_the_coordinate_mode_of_the_params(
        self, mode: str, axes: tuple[SpectralAxis, ...]
    ) -> None:
        spec = self._spec(_CoordinateModeParams)
        params = {'coordinate_mode': {'mode': mode}}
        assert spec.published_spectral_axes(params) == axes

    def test_params_without_coordinate_mode_publish_on_no_axis(self) -> None:
        class Params(BaseModel):
            threshold: float = 1.0

        assert self._spec(Params).published_spectral_axes({}) == ()

    def test_params_that_do_not_validate_publish_on_no_axis(self) -> None:
        spec = self._spec(_CoordinateModeParams)
        params = {'coordinate_mode': {'mode': 'energy'}}
        assert spec.published_spectral_axes(params) == ()


class _CoordinateModeParams(BaseModel):
    coordinate_mode: CoordinateModeSettings = Field(
        default_factory=CoordinateModeSettings
    )


class _BothAxesOutputs(WorkflowOutputsBase):
    output_views: ClassVar[tuple[OutputView, ...]] = (
        OutputView(
            name='v',
            title='V',
            fields=(
                'cumulative',
                'current',
                'cumulative_wavelength',
                'current_wavelength',
            ),
        ),
    )
    cumulative: Annotated[sc.DataArray, Temporality.cumulative, SpectralAxis.toa] = (
        Field(title='Cumulative')
    )
    current: Annotated[sc.DataArray, Temporality.window, SpectralAxis.toa] = Field(
        title='Current'
    )
    cumulative_wavelength: Annotated[
        sc.DataArray, Temporality.cumulative, SpectralAxis.wavelength
    ] = Field(title='Cumulative wavelength')
    current_wavelength: Annotated[
        sc.DataArray, Temporality.window, SpectralAxis.wavelength
    ] = Field(title='Current wavelength')
