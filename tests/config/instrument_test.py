# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import uuid

import pydantic
import pytest
import scipp as sc

from ess.livedata.config.instrument import (
    DEFAULT_DIM_TITLES,
    Instrument,
    InstrumentRegistry,
    SourceMetadata,
)
from ess.livedata.config.stream import NO_DEFAULT, F144Stream
from ess.livedata.config.workflow_spec import (
    MONITORS,
    REDUCTION,
    JobId,
    NoParams,
    WorkflowId,
    WorkflowOutputsBase,
)
from ess.livedata.workflows.workflow_factory import (
    SpecHandle,
    Workflow,
    WorkflowFactory,
)


class SimpleTestOutputs(WorkflowOutputsBase):
    """Simple outputs model for testing."""

    result: sc.DataArray = pydantic.Field(title='Result')


class TestInstrumentRegistry:
    def test_registry_creation(self):
        """Test that registry can be created and behaves like a dict."""
        registry = InstrumentRegistry()
        assert len(registry) == 0

    def test_register_instrument(self):
        """Test registering an instrument."""
        registry = InstrumentRegistry()
        instrument = Instrument(name="test_instrument")

        registry.register(instrument)

        assert len(registry) == 1
        assert "test_instrument" in registry
        assert registry["test_instrument"] is instrument

    def test_register_duplicate_instrument_raises_error(self):
        """Test that registering duplicate instrument names raises an error."""
        registry = InstrumentRegistry()
        instrument1 = Instrument(name="test_instrument")
        instrument2 = Instrument(name="test_instrument")

        registry.register(instrument1)

        with pytest.raises(
            ValueError, match="Instrument test_instrument is already registered"
        ):
            registry.register(instrument2)

    def test_registry_dict_operations(self):
        """Test that registry supports standard dict operations."""
        registry = InstrumentRegistry()
        instrument1 = Instrument(name="instrument1")
        instrument2 = Instrument(name="instrument2")

        registry.register(instrument1)
        registry.register(instrument2)

        assert len(registry) == 2
        assert list(registry.keys()) == ["instrument1", "instrument2"]
        assert list(registry.values()) == [instrument1, instrument2]
        assert ("instrument1", instrument1) in registry.items()

    def test_registry_access_nonexistent_instrument(self):
        """Test accessing non-existent instrument raises KeyError."""
        registry = InstrumentRegistry()

        with pytest.raises(KeyError):
            registry["nonexistent"]


class TestInstrument:
    def test_instrument_creation_with_defaults(self):
        """Test creating instrument with default values."""
        instrument = Instrument(name="test_instrument")

        assert instrument.name == "test_instrument"
        assert isinstance(instrument.workflow_factory, WorkflowFactory)
        assert instrument.streams == {}
        assert instrument.f144_streams == {}
        assert instrument.detector_names == []

    def test_instrument_creation_with_custom_values(self):
        """Test creating instrument with custom values."""
        custom_factory = WorkflowFactory()
        stream = F144Stream(source='src', topic='topic', units='mm')

        instrument = Instrument(
            name="custom_instrument",
            workflow_factory=custom_factory,
            streams={'attr1': stream},
        )

        assert instrument.name == "custom_instrument"
        assert instrument.workflow_factory is custom_factory
        assert instrument.streams == {'attr1': stream}
        assert instrument.f144_streams == {'attr1': stream}

    def test_configure_detector_with_explicit_number(self):
        """Test configuring detector with explicit detector number."""
        instrument = Instrument(name="test_instrument", detector_names=["detector1"])
        detector_number = sc.array(dims=['detector'], values=[1, 2, 3])

        instrument.configure_detector("detector1", detector_number)

        assert "detector1" in instrument.detector_names
        assert sc.identical(
            instrument.get_detector_number("detector1"), detector_number
        )

    def test_configure_detector_fails_if_not_in_detector_names(self):
        """Test that configure_detector fails if detector not in detector_names."""
        instrument = Instrument(name="test_instrument")

        with pytest.raises(ValueError, match="not in declared detector_names"):
            instrument.configure_detector(
                "detector1", sc.array(dims=['detector'], values=[1, 2, 3])
            )

    def test_get_detector_number_for_nonexistent_detector(self):
        """Test getting detector number for non-existent detector raises KeyError."""
        instrument = Instrument(name="test_instrument")

        with pytest.raises(KeyError):
            instrument.get_detector_number("nonexistent_detector")

    def test_load_factories_loads_detector_numbers_from_nexus_file(self):
        """Test that load_factories automatically loads detector_numbers from nexus."""
        instrument = Instrument(name="dream", detector_names=["mantle_detector"])
        # Before load_factories, detector_number is not available
        with pytest.raises(KeyError):
            instrument.get_detector_number("mantle_detector")
        # load_factories should load it from nexus
        instrument.load_factories()
        detector_number = instrument.get_detector_number("mantle_detector")
        assert isinstance(detector_number, sc.Variable)

    def test_multiple_detectors(self):
        """Test managing multiple detectors."""
        instrument = Instrument(
            name="test_instrument", detector_names=["detector1", "detector2"]
        )
        detector1_number = sc.array(dims=['detector'], values=[1, 2])
        detector2_number = sc.array(dims=['detector'], values=[3, 4, 5])

        instrument.configure_detector("detector1", detector1_number)
        instrument.configure_detector("detector2", detector2_number)

        assert len(instrument.detector_names) == 2
        assert "detector1" in instrument.detector_names
        assert "detector2" in instrument.detector_names
        assert sc.identical(
            instrument.get_detector_number("detector1"), detector1_number
        )
        assert sc.identical(
            instrument.get_detector_number("detector2"), detector2_number
        )

    def test_configure_pixellated_monitor(self):
        instrument = Instrument(name="test_instrument", monitors=["mon1", "mon2"])
        det_num = sc.array(dims=['event_id'], values=[4, 5, 6], unit=None)
        instrument.configure_pixellated_monitor("mon1", detector_number=det_num)

        assert instrument.pixellated_monitor_sources == frozenset({"mon1"})
        assert sc.identical(instrument.get_detector_number("mon1"), det_num)

    def test_configure_pixellated_monitor_without_detector_number(self):
        instrument = Instrument(name="test_instrument", monitors=["mon1"])
        instrument.configure_pixellated_monitor("mon1")

        assert instrument.pixellated_monitor_sources == frozenset({"mon1"})
        with pytest.raises(KeyError):
            instrument.get_detector_number("mon1")

    def test_configure_pixellated_monitor_fails_if_not_in_monitors(self):
        instrument = Instrument(name="test_instrument", monitors=["mon1"])

        with pytest.raises(ValueError, match="not in declared monitors"):
            instrument.configure_pixellated_monitor("nonexistent")

    def test_register_spec_and_attach_factory(self):
        """Test two-phase spec registration and factory attachment."""
        instrument = Instrument(name="test_instrument")

        # Phase 1: Register spec
        handle = instrument.register_spec(
            group=MONITORS,
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="A test workflow",
            source_names=["source1", "source2"],
            outputs=SimpleTestOutputs,
        )

        # Verify spec is registered
        specs = instrument.workflow_factory
        assert len(specs) == 1
        spec = next(iter(specs.values()))
        assert spec.instrument == "test_instrument"
        assert spec.group is MONITORS
        assert spec.name == "test_workflow"
        assert spec.version == 1
        assert spec.title == "Test Workflow"
        assert spec.description == "A test workflow"
        assert spec.source_names == ["source1", "source2"]
        assert spec.aux_sources is None
        assert spec.outputs is SimpleTestOutputs

        # Phase 2: Attach factory
        def simple_processor_factory(source_name: str) -> Workflow:
            # Return a mock processor for testing
            class MockProcessor(Workflow):
                def accumulate(self, data, *, start_time: int, end_time: int) -> None:
                    pass

                def finalize(self):
                    return {"source": source_name}

                def clear(self) -> None:
                    pass

            return MockProcessor()

        # Attach factory using decorator
        decorator = handle.attach_factory()
        registered_factory = decorator(simple_processor_factory)

        # Verify the factory is returned unchanged
        assert registered_factory is simple_processor_factory

    def test_register_spec_with_defaults(self):
        """Test spec registration with default values."""
        instrument = Instrument(name="test_instrument")

        instrument.register_spec(
            name="minimal_workflow",
            version=1,
            title="Minimal Workflow",
            outputs=SimpleTestOutputs,
        )

        specs = instrument.workflow_factory
        assert len(specs) == 1
        spec = next(iter(specs.values()))
        assert spec.group is REDUCTION  # default
        assert spec.description == ""  # default
        assert spec.source_names == []  # default
        assert spec.aux_sources is None  # default
        assert spec.outputs is SimpleTestOutputs

    def test_register_spec_with_aux_sources_explicit(self):
        """Test that aux_sources can be set explicitly."""
        from ess.livedata.config.workflow_spec import AuxSources

        instrument = Instrument(name="test_instrument")

        aux_sources = AuxSources(
            {
                'monitor1': 'monitor1',
                'aux_stream': 'aux_stream',
            }
        )

        instrument.register_spec(
            name="workflow_with_aux",
            version=1,
            title="Workflow with Aux Sources",
            aux_sources=aux_sources,
            outputs=SimpleTestOutputs,
        )

        specs = instrument.workflow_factory
        assert len(specs) == 1
        spec = next(iter(specs.values()))

        assert spec.aux_sources is aux_sources
        assert 'monitor1' in spec.aux_sources.inputs
        assert 'aux_stream' in spec.aux_sources.inputs
        assert spec.aux_sources.get_defaults() == {
            'monitor1': 'monitor1',
            'aux_stream': 'aux_stream',
        }

    def test_multiple_spec_registrations(self):
        """Test registering multiple specs."""
        instrument = Instrument(name="test_instrument")

        # Register two specs
        instrument.register_spec(
            name="workflow1", version=1, title="Workflow 1", outputs=SimpleTestOutputs
        )
        instrument.register_spec(
            name="workflow2", version=1, title="Workflow 2", outputs=SimpleTestOutputs
        )

        specs = instrument.workflow_factory
        assert len(specs) == 2

        workflow_names = {spec.name for spec in specs.values()}
        assert workflow_names == {"workflow1", "workflow2"}

    def test_add_logical_view_rejects_reverse_for_unknown_source(self):
        instrument = Instrument(name="test_instrument")
        with pytest.raises(ValueError, match="unknown sources"):
            instrument.add_logical_view(
                name="view",
                title="View",
                description="",
                source_names=["bank_0"],
                reverse={"bank_1": ("y",)},
            )


class _Key:
    """Sentinel Sciline-key stand-in for binding tests."""


def _f144(name: str) -> F144Stream:
    return F144Stream(
        source=name,
        topic='topic',
        units='mm',
        nexus_path=f'/entry/instrument/{name}/value',
    )


class TestContextBindings:
    def test_validates_context_vs_aux_field_collision(self):
        """A context stream_name must not match any aux_sources field name.

        At ``JobFactory.create``, context wire names and rendered aux names
        are merged into a single field→wire dict; a clashing key would
        silently overwrite the aux entry. The validator must catch the
        collision at registration.
        """
        from ess.livedata.config.workflow_spec import AuxInput, AuxSources

        instrument = Instrument(
            name='test', detector_names=['det1'], streams={'rot': _f144('rot')}
        )
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1'],
            outputs=SimpleTestOutputs,
            aux_sources=AuxSources(
                {'rot': AuxInput(choices=('other',), default='other')}
            ),
        )
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)

        with pytest.raises(ValueError, match='aux_sources field'):
            instrument.validate()

    def test_same_stream_on_disjoint_sources_is_not_a_conflict(self):
        instrument = Instrument(
            name='test', detector_names=['det1', 'det2'], streams={'rot': _f144('rot')}
        )
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1', 'det2'],
            outputs=SimpleTestOutputs,
        )
        handle.add_context_binding(
            stream_name='rot', workflow_key=_Key, dependent_sources=['det1']
        )
        handle.add_context_binding(
            stream_name='rot', workflow_key=_Key, dependent_sources=['det2']
        )

        instrument.validate()

    def test_declared_context_keys_matches_binding_by_source(self):
        instrument = Instrument(
            name='test', detector_names=['det1', 'det2'], streams={'rot': _f144('rot')}
        )
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1', 'det2'],
            outputs=SimpleTestOutputs,
        )
        handle.add_context_binding(
            stream_name='rot', workflow_key=_Key, dependent_sources=['det1']
        )

        assert instrument.bound_context_keys(handle.workflow_id, 'det1') == {
            'rot': _Key
        }
        assert instrument.bound_context_keys(handle.workflow_id, 'det2') == {}

    def test_declared_context_keys_includes_spec_binding(self):
        instrument = Instrument(
            name='test', detector_names=['det1'], streams={'rot': _f144('rot')}
        )
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1'],
            outputs=SimpleTestOutputs,
        )
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)

        assert instrument.bound_context_keys(handle.workflow_id, 'det1') == {
            'rot': _Key
        }

    def test_declared_context_keys_raises_for_unregistered_workflow(self):
        instrument = Instrument(name='test', detector_names=['det1'])
        workflow_id = WorkflowId(
            instrument='test', namespace='spec', name='ghost', version=1
        )

        with pytest.raises(KeyError, match=r'not.*registered'):
            instrument.bound_context_keys(workflow_id, 'det1')

    def test_two_bindings_naming_one_stream_with_different_keys_raise(self):
        # One stream feeds one key. Nothing a job selects reaches a stream name,
        # so this is a declaration mistake and is caught at registration.
        class _OtherKey: ...

        instrument = Instrument(name='test', detector_names=['det1'])
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1'],
            outputs=SimpleTestOutputs,
        )
        handle.add_context_binding(stream_name='lut', workflow_key=_Key)
        handle.add_context_binding(stream_name='lut', workflow_key=_OtherKey)

        with pytest.raises(ValueError, match='conflicting workflow keys'):
            instrument.validate()


class TestOfferedContextStreams:
    """Streams a workflow requests by asking for their key.

    No spec, source or params are named: what consumes the stream is settled by
    the graph a job builds, so the only thing that can go wrong here is the
    offer disagreeing with itself.
    """

    def test_offered_stream_is_keyed_by_workflow_key(self):
        instrument = Instrument(name='test')

        instrument.offer_context_stream(workflow_key=_Key, stream_name='lut')

        assert instrument.offered_context_streams == {_Key: 'lut'}

    def test_reoffering_the_same_pair_is_idempotent(self):
        """Instrument modules are imported once but ``load_factories`` may run
        again in a long-lived process; a repeated offer is not a mistake.
        """
        instrument = Instrument(name='test')

        instrument.offer_context_stream(workflow_key=_Key, stream_name='lut')
        instrument.offer_context_stream(workflow_key=_Key, stream_name='lut')

        assert instrument.offered_context_streams == {_Key: 'lut'}

    def test_one_key_cannot_take_two_streams(self):
        class _OtherKey: ...

        instrument = Instrument(name='test')
        instrument.offer_context_stream(workflow_key=_Key, stream_name='lut')

        with pytest.raises(ValueError, match='already offered'):
            instrument.offer_context_stream(workflow_key=_Key, stream_name='other_lut')

    def test_one_stream_cannot_serve_two_keys(self):
        # The reverse mapping is what routes an arriving value, so it has to be
        # a function too.
        class _OtherKey: ...

        instrument = Instrument(name='test')
        instrument.offer_context_stream(workflow_key=_Key, stream_name='lut')

        with pytest.raises(ValueError, match='already offered'):
            instrument.offer_context_stream(workflow_key=_OtherKey, stream_name='lut')

    @pytest.fixture
    def spec_on_det1(self) -> tuple[Instrument, SpecHandle]:
        instrument = Instrument(
            name='test',
            detector_names=['det1'],
            streams={'rot': _f144('rot'), 'roi': _f144('roi')},
        )
        handle = instrument.register_spec(
            name='w',
            version=1,
            title='W',
            source_names=['det1'],
            outputs=SimpleTestOutputs,
        )
        return instrument, handle

    def test_spec_binding_default_is_absent_unless_declared(
        self, spec_on_det1: tuple[Instrument, SpecHandle]
    ):
        instrument, handle = spec_on_det1
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)
        handle.add_context_binding(stream_name='roi', workflow_key=_Key, default=7)

        rot, roi = instrument.workflow_factory.registration(
            handle.workflow_id
        ).context_bindings
        assert rot.default is NO_DEFAULT
        assert roi.default == 7

    def test_every_binding_gates_whether_or_not_it_has_a_default(
        self, spec_on_det1: tuple[Instrument, SpecHandle]
    ):
        """A default satisfies the gate rather than removing it."""
        instrument, handle = spec_on_det1
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)
        handle.add_context_binding(stream_name='roi', workflow_key=_Key, default=7)

        assert instrument.bound_context_keys(handle.workflow_id, 'det1') == {
            'rot': _Key,
            'roi': _Key,
        }
        assert instrument.bound_gating_streams(handle.workflow_id, 'det1') == {
            'rot',
            'roi',
        }

    def test_bound_context_defaults_covers_only_bindings_declaring_one(
        self, spec_on_det1: tuple[Instrument, SpecHandle]
    ):
        instrument, handle = spec_on_det1
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)
        handle.add_context_binding(stream_name='roi', workflow_key=_Key, default=7)

        assert instrument.bound_context_defaults(handle.workflow_id, 'det1') == {
            'roi': 7
        }

    def test_a_default_of_none_is_a_declared_value_not_an_absent_one(
        self, spec_on_det1: tuple[Instrument, SpecHandle]
    ):
        """``None`` is a value a binding may declare, so it must not read as absent."""
        instrument, handle = spec_on_det1
        handle.add_context_binding(stream_name='roi', workflow_key=_Key, default=None)

        assert instrument.bound_context_defaults(handle.workflow_id, 'det1') == {
            'roi': None
        }

    def test_binding_without_default_gates_and_declares_none(
        self, spec_on_det1: tuple[Instrument, SpecHandle]
    ):
        instrument, handle = spec_on_det1
        handle.add_context_binding(stream_name='rot', workflow_key=_Key)

        (binding,) = instrument.workflow_factory.registration(
            handle.workflow_id
        ).context_bindings
        assert binding.default is NO_DEFAULT
        assert instrument.bound_gating_streams(handle.workflow_id, 'det1') == {'rot'}
        assert instrument.bound_context_defaults(handle.workflow_id, 'det1') == {}


class TestInstrumentRegisterSpec:
    """Test the new register_spec() convenience method for two-phase registration."""

    def test_register_spec_returns_handle(self):
        """Test that register_spec() returns a SpecHandle."""
        from ess.livedata.workflows.workflow_factory import SpecHandle

        instrument = Instrument(name="test_instrument")

        handle = instrument.register_spec(
            name="test_workflow",
            version=1,
            title="Test Workflow",
            outputs=SimpleTestOutputs,
        )

        assert isinstance(handle, SpecHandle)

    def test_register_spec_with_all_params(self):
        """Test register_spec() with all parameters."""
        import pydantic

        from ess.livedata.config.workflow_spec import AuxSources, WorkflowOutputsBase
        from ess.livedata.workflows.workflow_factory import SpecHandle

        class MyParams(pydantic.BaseModel):
            value: int

        my_aux_sources = AuxSources({'monitor': 'monitor1'})

        class MyOutputs(WorkflowOutputsBase):
            result: int

        instrument = Instrument(name="test_instrument")

        handle = instrument.register_spec(
            group=REDUCTION,
            name="test_workflow",
            version=1,
            title="Test Workflow",
            description="Test description",
            source_names=["source1", "source2"],
            params=MyParams,
            aux_sources=my_aux_sources,
            outputs=MyOutputs,
        )

        assert isinstance(handle, SpecHandle)

        # Verify spec was registered
        spec_id = handle.workflow_id
        spec = instrument.workflow_factory[spec_id]
        assert spec.instrument == "test_instrument"
        assert spec.group is REDUCTION
        assert spec.name == "test_workflow"
        assert spec.version == 1
        assert spec.title == "Test Workflow"
        assert spec.description == "Test description"
        assert spec.source_names == ["source1", "source2"]
        assert spec.params is MyParams
        assert spec.aux_sources is my_aux_sources
        assert spec.outputs is MyOutputs

    def test_register_spec_with_defaults(self):
        """Test register_spec() with default values."""
        instrument = Instrument(name="test_instrument")

        handle = instrument.register_spec(
            name="minimal_workflow",
            version=1,
            title="Minimal",
            outputs=SimpleTestOutputs,
        )

        spec = instrument.workflow_factory[handle.workflow_id]
        assert spec.group is REDUCTION  # default
        assert spec.description == ""  # default
        assert spec.source_names == []  # default
        assert spec.params is NoParams  # default
        assert spec.aux_sources is None  # default
        assert spec.outputs is SimpleTestOutputs

    def test_register_spec_then_attach_factory(self):
        """Test two-phase registration via Instrument.register_spec()."""
        import pydantic

        class MyParams(pydantic.BaseModel):
            value: int

        instrument = Instrument(name="test_instrument")

        handle = instrument.register_spec(
            name="test_workflow",
            version=1,
            title="Test Workflow",
            params=MyParams,
            outputs=SimpleTestOutputs,
        )

        @handle.attach_factory()
        def factory(*, params: MyParams) -> Workflow:
            class MockProcessor(Workflow):
                def accumulate(self, data, *, start_time: int, end_time: int) -> None:
                    pass

                def finalize(self):
                    return {"value": params.value}

                def clear(self) -> None:
                    pass

            return MockProcessor()

        # Verify factory was attached
        from ess.livedata.config.workflow_spec import WorkflowConfig

        config = WorkflowConfig(
            identifier=handle.workflow_id,
            job_id=JobId(source_name="test_source", job_number=uuid.uuid4()),
            params={"value": 42},
        )
        workflow_factory = instrument.workflow_factory
        processor = workflow_factory.create(
            source_name="any-source",
            config=config,
            params=workflow_factory.validate_params(config),
        )
        # Verify processor has the Workflow protocol methods
        assert hasattr(processor, 'accumulate')
        assert hasattr(processor, 'finalize')
        assert hasattr(processor, 'clear')


class TestSourceMetadata:
    """Tests for SourceMetadata model and Instrument title/description lookup."""

    def test_source_metadata_creation(self):
        """Test creating SourceMetadata with title and description."""
        metadata = SourceMetadata(
            title='Detector One', description='First detector bank'
        )

        assert metadata.title == 'Detector One'
        assert metadata.description == 'First detector bank'

    def test_source_metadata_default_description(self):
        """Test that description defaults to empty string."""
        metadata = SourceMetadata(title='Detector')

        assert metadata.title == 'Detector'
        assert metadata.description == ''

    def test_get_source_title_returns_title_when_defined(self):
        """Test get_source_title returns the title when metadata is defined."""
        instrument = Instrument(
            name='test',
            detector_names=['det1'],
            source_metadata={'det1': SourceMetadata(title='Detector One')},
        )

        assert instrument.get_source_title('det1') == 'Detector One'

    def test_get_source_title_falls_back_to_name(self):
        """Test get_source_title returns source name when no metadata defined."""
        instrument = Instrument(name='test', detector_names=['det1'])

        assert instrument.get_source_title('det1') == 'det1'

    def test_get_source_title_unknown_source_returns_name(self):
        """Test get_source_title returns the name for unknown sources."""
        instrument = Instrument(name='test')

        assert instrument.get_source_title('unknown_source') == 'unknown_source'

    def test_get_source_description_returns_description_when_defined(self):
        """Test get_source_description returns the description when defined."""
        instrument = Instrument(
            name='test',
            detector_names=['det1'],
            source_metadata={
                'det1': SourceMetadata(
                    title='Detector One', description='Main detector bank'
                )
            },
        )

        assert instrument.get_source_description('det1') == 'Main detector bank'

    def test_get_source_description_returns_empty_when_not_defined(self):
        """Test get_source_description returns empty string when no metadata."""
        instrument = Instrument(name='test', detector_names=['det1'])

        assert instrument.get_source_description('det1') == ''

    def test_get_source_description_returns_empty_for_title_only_metadata(self):
        """Test get_source_description returns empty when only title is defined."""
        instrument = Instrument(
            name='test',
            detector_names=['det1'],
            source_metadata={'det1': SourceMetadata(title='Detector One')},
        )

        assert instrument.get_source_description('det1') == ''

    def test_source_metadata_for_multiple_sources(self):
        """Test source metadata works for multiple sources of different types."""
        instrument = Instrument(
            name='test',
            detector_names=['det1', 'det2'],
            monitors=['monitor1'],
            source_metadata={
                'det1': SourceMetadata(title='First Detector', description='Desc 1'),
                'det2': SourceMetadata(title='Second Detector'),
                'monitor1': SourceMetadata(title='Beam Monitor'),
            },
        )

        assert instrument.get_source_title('det1') == 'First Detector'
        assert instrument.get_source_title('det2') == 'Second Detector'
        assert instrument.get_source_title('monitor1') == 'Beam Monitor'

        assert instrument.get_source_description('det1') == 'Desc 1'
        assert instrument.get_source_description('det2') == ''
        assert instrument.get_source_description('monitor1') == ''


class TestDimTitles:
    """Tests for coord/dim display title lookup on Instrument."""

    def test_default_dim_title_known_name(self):
        instrument = Instrument(name='test')

        assert instrument.get_dim_title('wavelength') == 'λ'
        assert instrument.get_dim_title('two_theta') == '2θ'
        assert instrument.get_dim_title('time_of_arrival') == 'Time of arrival'

    def test_default_dim_title_unknown_falls_back_to_name(self):
        instrument = Instrument(name='test')

        assert instrument.get_dim_title('detector_number') == 'detector_number'
        assert instrument.get_dim_title('foo_bar') == 'foo_bar'

    def test_per_instrument_override(self):
        instrument = Instrument(
            name='test',
            dim_titles={'detector_number': 'Pixel ID'},
        )

        assert instrument.get_dim_title('detector_number') == 'Pixel ID'

    def test_per_instrument_override_takes_precedence_over_default(self):
        # Default maps 'wavelength' -> 'Wavelength'; override wins.
        instrument = Instrument(name='test', dim_titles={'wavelength': 'λ'})

        assert instrument.get_dim_title('wavelength') == 'λ'

    def test_default_dim_titles_unaffected_by_overrides(self):
        # Sanity check: setting an override does not mutate the global default
        # (which would leak across instruments).
        before = dict(DEFAULT_DIM_TITLES)
        Instrument(name='test', dim_titles={'wavelength': 'λ'})

        assert DEFAULT_DIM_TITLES == before


class TestDetectorDownsampling:
    """Opt-in reduced-resolution ingest, configured per detector.

    The rules for resolving the settings against a geometry file live in
    ``detector_downsampling_test``; what is tested here is the opt-in itself:
    argument validation, which detectors it applies to, and that the resolved
    settings reach the rest of ``Instrument``.
    """

    @pytest.fixture
    def instrument(self) -> Instrument:
        return Instrument(name='test', detector_names=['det', 'other'])

    @staticmethod
    def square_grid(side: int, first_id: int = 0) -> sc.Variable:
        return sc.arange(
            'detector_number', first_id, first_id + side * side, unit=None
        ).fold(dim='detector_number', sizes={'dim_0': side, 'dim_1': side})

    def configure(self, instrument: Instrument, name: str = 'det') -> None:
        instrument.configure_detector_downsampling(
            name, resolution=512, max_source_resolution=4096
        )

    def test_is_off_unless_configured(self, instrument: Instrument) -> None:
        assert instrument.get_downsampling('det') is None

    def test_applies_only_to_the_configured_detector(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector('det', detector_number=self.square_grid(4096))
        instrument.configure_detector('other', detector_number=self.square_grid(4096))
        self.configure(instrument)

        assert instrument.get_downsampling('det').grid.shape == (512, 512)
        assert instrument.get_downsampling('other') is None

    def test_detector_number_becomes_the_target_grid(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector('det', detector_number=self.square_grid(4096))
        self.configure(instrument)

        assert instrument.get_detector_number('det').sizes == {
            'dim_0': 512,
            'dim_1': 512,
        }

    def test_resolves_against_the_configured_detector_number(
        self, instrument: Instrument
    ) -> None:
        # The settings are resolved lazily, so that the geometry file loaded by
        # load_factories is consulted rather than the file-less fallback.
        instrument.configure_detector(
            'det', detector_number=self.square_grid(4096, first_id=1)
        )
        self.configure(instrument)

        assert instrument.get_downsampling('det').first_id == 1

    def test_records_the_configured_readout_resolution(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector('det', detector_number=self.square_grid(4096))
        self.configure(instrument)

        assert instrument.get_downsampling('det').max_source_shape == (4096, 4096)

    def test_rejects_unknown_detector(self, instrument: Instrument) -> None:
        with pytest.raises(ValueError, match='not in declared detector_names'):
            self.configure(instrument, 'nope')

    @pytest.mark.parametrize('resolution', [0, -1])
    def test_rejects_a_resolution_that_is_not_positive(
        self, instrument: Instrument, resolution: int
    ) -> None:
        with pytest.raises(ValueError, match='must be positive'):
            instrument.configure_detector_downsampling(
                'det', resolution=resolution, max_source_resolution=4096
            )

    @pytest.mark.parametrize('max_source_resolution', [0, -256, 768, 256])
    def test_rejects_a_source_the_resolution_cannot_reach_by_doubling(
        self, instrument: Instrument, max_source_resolution: int
    ) -> None:
        # Below the target, or above it by a ratio that is not a power of two.
        with pytest.raises(ValueError, match='times a power of two'):
            instrument.configure_detector_downsampling(
                'det', resolution=512, max_source_resolution=max_source_resolution
            )

    def test_accepts_resolutions_that_are_not_powers_of_two(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector_downsampling(
            'det', resolution=250, max_source_resolution=4000
        )

        assert instrument.get_downsampling('det').grid.shape == (250, 250)

    def test_an_int_resolution_leaves_the_stride_to_be_inferred(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector('det', detector_number=self.square_grid(4096))
        self.configure(instrument)

        assert instrument.get_downsampling('det').inferred

    def test_an_int_resolution_requires_the_maximum_readout(
        self, instrument: Instrument
    ) -> None:
        with pytest.raises(ValueError, match='needs max_source_resolution'):
            instrument.configure_detector_downsampling('det', resolution=512)

    def test_a_mapping_takes_the_stride_from_the_declared_grid(
        self, instrument: Instrument
    ) -> None:
        declared = sc.arange('detector_number', 1, 1 + 12 * 100 * 100, unit=None)
        instrument.configure_detector(
            'det',
            detector_number=declared.fold(
                dim='detector_number', sizes={'panel': 12, 'y': 100, 'x': 100}
            ),
        )
        instrument.configure_detector_downsampling('det', resolution={'y': 25, 'x': 25})

        downsampling = instrument.get_downsampling('det')
        assert not downsampling.inferred
        assert downsampling.max_source_shape == (12, 100, 100)
        assert instrument.get_detector_number('det').sizes == {
            'panel': 12,
            'y': 25,
            'x': 25,
        }

    def test_a_mapping_rejects_a_max_source_resolution(
        self, instrument: Instrument
    ) -> None:
        with pytest.raises(ValueError, match='applies only to an inferred'):
            instrument.configure_detector_downsampling(
                'det', resolution={'y': 25}, max_source_resolution=100
            )

    @pytest.mark.parametrize(
        'resolution',
        [{}, {'y': 0}, {'y': 25, 'x': -1}, {'y': 25.0}, {'y': True}, {'y': '25'}],
    )
    def test_a_mapping_rejects_sizes_that_are_not_positive_integers(
        self, instrument: Instrument, resolution: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match='positive'):
            instrument.configure_detector_downsampling('det', resolution=resolution)

    def test_a_mapping_without_a_declared_grid_fails_on_resolution(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector_downsampling('det', resolution={'y': 25})
        with pytest.raises(ValueError, match='none is declared'):
            instrument.get_downsampling('det')


def test_source_pulses_override_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ess.livedata.config.source_pulses import RATE_ENV_VAR, REFERENCE_ENV_VAR

    monkeypatch.setenv(RATE_ENV_VAR, '1')
    monkeypatch.setenv(REFERENCE_ENV_VAR, '2026-11-30T08:00:00')

    instrument = Instrument(name='with_source_pulses_override')

    assert instrument.source_pulses_override.ticks_per_pulse == 14


class TestPixelSize:
    """Pixel sizes, and the per-area weighting of logical views they select."""

    @pytest.fixture
    def instrument(self) -> Instrument:
        return Instrument(name='test', detector_names=['det', 'other'])

    @staticmethod
    def configure(instrument: Instrument, name: str = 'det') -> None:
        instrument.configure_pixel_size(
            name, x=sc.scalar(2.0, unit='mm'), y=sc.scalar(500.0, unit='um')
        )

    @staticmethod
    def add_view(instrument: Instrument, source_names: list[str]):
        return instrument.add_logical_view(
            name='view', title='View', description='', source_names=source_names
        )

    def test_without_pixel_size_the_area_is_unknown(
        self, instrument: Instrument
    ) -> None:
        assert instrument.get_pixel_area('det') is None

    def test_area_is_in_square_millimetres(self, instrument: Instrument) -> None:
        self.configure(instrument)

        assert sc.identical(
            instrument.get_pixel_area('det'), sc.scalar(1.0, unit='mm**2')
        )

    def test_area_of_a_fixed_downsampled_pixel_covers_its_block(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector(
            'det',
            detector_number=sc.arange('detector_number', 1, 3 * 40 * 60 + 1).fold(
                dim='detector_number', sizes={'panel': 3, 'y': 40, 'x': 60}
            ),
        )
        instrument.configure_detector_downsampling('det', resolution={'y': 10, 'x': 20})
        self.configure(instrument)

        # 4x3 blocks of 1 mm² pixels; the panels are kept.
        assert sc.identical(
            instrument.get_pixel_area('det'), sc.scalar(12.0, unit='mm**2')
        )

    def test_area_of_an_inferred_downsampled_pixel_is_at_the_largest_readout(
        self, instrument: Instrument
    ) -> None:
        instrument.configure_detector(
            'det',
            detector_number=sc.arange('detector_number', 1024 * 1024).fold(
                dim='detector_number', sizes={'y': 1024, 'x': 1024}
            ),
        )
        instrument.configure_detector_downsampling(
            'det', resolution=512, max_source_resolution=4096
        )
        self.configure(instrument)

        # The size is that of the 4096 grid, whatever the file records.
        assert sc.identical(
            instrument.get_pixel_area('det'), sc.scalar(64.0, unit='mm**2')
        )

    def test_rejects_unknown_detector(self, instrument: Instrument) -> None:
        with pytest.raises(ValueError, match='not in declared detector_names'):
            self.configure(instrument, 'nope')

    @pytest.mark.parametrize(
        'size',
        [
            sc.scalar(1.0, unit='s'),
            sc.scalar(1.0),
            sc.scalar(1.0, unit='mm**2'),
            sc.scalar(0.0, unit='mm'),
            sc.array(dims=['x'], values=[1.0], unit='mm'),
        ],
    )
    def test_rejects_a_size_that_is_not_a_positive_scalar_length(
        self, instrument: Instrument, size: sc.Variable
    ) -> None:
        with pytest.raises(ValueError, match='positive scalar length'):
            instrument.configure_pixel_size('det', x=size, y=sc.scalar(1, unit='mm'))

    def test_rejects_a_size_configured_after_a_view_of_the_detector(
        self, instrument: Instrument
    ) -> None:
        self.add_view(instrument, ['det'])

        with pytest.raises(ValueError, match='before registering logical views'):
            self.configure(instrument)

    def test_view_of_sources_with_pixel_size_weights_by_area(
        self, instrument: Instrument
    ) -> None:
        from ess.livedata.workflows.detector_view_specs import PixelWeightingFields

        self.configure(instrument, 'det')
        self.configure(instrument, 'other')
        spec = self.add_view(instrument, ['det', 'other']).spec

        assert instrument.get_logical_view('view').per_area
        assert issubclass(spec.params, PixelWeightingFields)
        template = spec.get_output_template('roi_total_in_range')
        assert template.coords['detector_area'].unit == 'mm**2'
        assert 'detector_pixels' not in template.coords

    def test_view_of_sources_without_pixel_size_has_no_pixel_weighting(
        self, instrument: Instrument
    ) -> None:
        spec = self.add_view(instrument, ['det']).spec

        assert not instrument.get_logical_view('view').per_area
        assert 'pixel_weighting' not in spec.params.model_fields
        template = spec.get_output_template('roi_total_in_range')
        assert 'detector_pixels' in template.coords
        assert 'detector_area' not in template.coords

    def test_view_mixing_sources_with_and_without_pixel_size_is_rejected(
        self, instrument: Instrument
    ) -> None:
        self.configure(instrument, 'det')

        with pytest.raises(ValueError, match='mixes sources'):
            self.add_view(instrument, ['det', 'other'])

    @pytest.mark.parametrize(
        'reduction_dim', [None, 'y', ['x', 'y']], ids=['none', 'other', 'list']
    )
    def test_view_with_depth_dims_outside_its_reduction_dims_is_rejected(
        self, instrument: Instrument, reduction_dim: str | list[str] | None
    ) -> None:
        with pytest.raises(ValueError, match='not among its reduction dims'):
            instrument.add_logical_view(
                name='view',
                title='View',
                description='',
                source_names=['det'],
                reduction_dim=reduction_dim,
                depth_dims=('panel',),
            )
