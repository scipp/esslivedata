# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

import math
from collections import UserDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ess.reduce.nexus.types import SourcePulsePattern

    from ess.livedata.workflows.detector_view import (
        LogicalViewConfig as ScilineLogicalViewConfig,
    )
    from ess.livedata.workflows.detector_view_specs import SpectrumViewSpec

import pydantic
import scipp as sc
import scippnexus as snx

from ess.livedata.workflows.workflow_factory import (
    SpecHandle,
    WorkflowFactory,
)

from .detector_downsampling import (
    DetectorDownsampling,
    is_reachable_resolution,
    resolve_downsampling,
)
from .source_pulses import NI_ACQ_START_PV, source_pulses_from_env
from .stream import (
    NO_DEFAULT,
    AxisRange,
    ContextBinding,
    Device,
    F144Stream,
    Stream,
    match_transform_streams,
)
from .workflow_spec import (
    DETECTORS,
    REDUCTION,
    AuxSources,
    NoParams,
    WorkflowGroup,
    WorkflowId,
    WorkflowSpec,
)

DEFAULT_DIM_TITLES: dict[str, str] = {
    'wavelength': 'λ',
    'time_of_arrival': 'Time of arrival',
    'time_of_flight': 'Time of flight',
    'tof': 'Time of flight',
    'Q': 'Q',
    'dspacing': 'd-spacing',
    'two_theta': '2θ',
}
"""Default display titles for canonical coord/dim names, shared across instruments.

Per-instrument :attr:`Instrument.dim_titles` entries take precedence."""


class SourceMetadata(pydantic.BaseModel):
    """Metadata for a data source (detector, monitor, or timeseries).

    Parameters
    ----------
    title:
        Human-readable title for display in the UI.
    description:
        Longer description shown in tooltips.
    """

    title: str = pydantic.Field(description="Human-readable title for UI display")
    description: str = pydantic.Field(
        default='', description="Longer description for tooltips"
    )


@dataclass
class LogicalViewConfig:
    """Configuration for a single logical detector view."""

    name: str
    title: str
    description: str
    source_names: list[str]
    transform: Callable[[sc.DataArray, str], sc.DataArray] | None
    roi_support: bool = True
    output_ndim: int | None = None
    reduction_dim: str | list[str] | None = None
    spectrum_view: SpectrumViewSpec | None = None
    wavelength: bool = False
    reverse: Sequence[str] | Mapping[str, Sequence[str]] = ()
    depth_dims: tuple[str, ...] = ()
    #: Whether the view weights by detector area: all its sources have a
    #: configured pixel size.
    per_area: bool = False

    def view_config(
        self, pixel_area: Callable[[str], sc.Variable | None]
    ) -> ScilineLogicalViewConfig:
        """Return the detector-view workflow's configuration of this view.

        Parameters
        ----------
        pixel_area:
            Area of one pixel per source, used if the view has :attr:`per_area`;
            see :meth:`Instrument.get_pixel_area`.
        """
        from ess.livedata.workflows.detector_view import (
            LogicalViewConfig as ScilineLogicalViewConfig,
        )

        return ScilineLogicalViewConfig(
            transform=self.transform,
            reduction_dim=self.reduction_dim,
            roi_support=self.roi_support,
            spectrum_view=self.spectrum_view,
            reverse=self.reverse,
            depth_dims=self.depth_dims,
            pixel_area=pixel_area if self.per_area else None,
        )


class InstrumentRegistry(UserDict[str, 'Instrument']):
    """
    Registry for instrument configurations.

    This class is used to register and retrieve instrument configurations
    based on their names. It allows for easy access to the configuration
    settings for different instruments.

    Note that in practice instruments are registered only when their module, creating
    an :py:class:`Instrument`, is imported. ESSlivedata does currently not import all
    instrument modules but only the requested one (since importing can be slow). This
    means that the registry will typically contain only a single instrument.
    """

    def register(self, instrument: Instrument) -> None:
        """Register an instrument configuration."""
        if instrument.name in self:
            raise ValueError(f"Instrument {instrument.name} is already registered.")
        self[instrument.name] = instrument


@dataclass(kw_only=True)
class Instrument:
    """
    Class for instrument configuration.

    This class is used to define the configuration for a specific instrument.
    It includes the stream mapping, processor factory, and other settings
    required for the instrument to function correctly.

    Instances must be explicitly registered with the global registry using
    `instrument_registry.register(instrument)`.
    """

    name: str
    detector_names: list[str] = field(default_factory=list)
    monitors: list[str] = field(default_factory=list)
    #: Disk-chopper component names (as in the NeXus geometry artifact). Single
    #: source of truth for the wavelength-LUT factory (which assembles
    #: ``DiskChoppers`` and declares per-chopper setpoint context bindings) and
    #: the ``ChopperSynthesizer`` wired into the timeseries service.
    choppers: list[str] = field(default_factory=list)
    #: Value ranges of the instrument's moving axes, keyed by NeXus transform
    #: path. Needed because the geometry artifact stores an f144-driven
    #: transform as an empty NXlog, carrying no value at all; the range is
    #: therefore a declaration. Consumed when deriving per-component wavelength
    #: lookup-table ranges. Which components ride an axis is derived from their
    #: ``depends_on`` chains, not restated here.
    axis_ranges: dict[str, AxisRange] = field(default_factory=dict)
    #: Flight path at which a component's consumers look up the wavelength
    #: table, declared instead of derived from the geometry artifact. Needed
    #: where the derivation refuses a component whose flight path is known
    #: anyway, e.g., a detector on an arm rotating about the sample. Overrides
    #: the derived range for that component.
    declared_ltotal: dict[str, sc.Variable] = field(default_factory=dict)
    #: Components the lookup-table workflow can actually place, filled in when
    #: its factory is attached. Empty until then, and for chopperless
    #: instruments.
    _lut_components: frozenset[str] = field(default_factory=frozenset, init=False)
    #: NeXus path -> stream, for each transform the geometry artifact has driven by
    #: a stream. Filled in by :meth:`load_factories`. Empty until then, and without
    #: an artifact.
    _transform_streams: dict[str, str] = field(default_factory=dict, init=False)
    #: Context streams a workflow can request by asking for the key, filled in
    #: by :meth:`offer_context_stream`.
    _offered_context_streams: dict[Any, str] = field(default_factory=dict, init=False)
    #: Noise scale of the chopper delay readback. The readback stream's unit is
    #: enforced to ``ns`` by ``declare_chopper_setpoint_streams``.
    #: ``ChopperSynthesizer`` locks a plateau once the rolling-window standard
    #: deviation drops below this, and counts a move as a new setpoint only
    #: several times further out, so the smallest resolvable delay change is a
    #: few microseconds at the default. Default 1 us is tight; loosen
    #: per-instrument once real readback noise is measured.
    chopper_delay_atol_ns: float = 1000.0
    #: Fixed source pulse pattern overriding :attr:`source_pulse_stream`, read
    #: from the environment of each process. ``None`` if unset, which leaves the
    #: pattern to the stream. See :mod:`~ess.livedata.config.source_pulses`.
    source_pulses_override: SourcePulsePattern | None = field(
        default_factory=source_pulses_from_env
    )
    workflow_factory: WorkflowFactory = field(default_factory=WorkflowFactory)
    streams: dict[str, Stream] = field(default_factory=dict)
    source_metadata: dict[str, SourceMetadata] = field(default_factory=dict)
    dim_titles: dict[str, str] = field(default_factory=dict)
    _detector_numbers: dict[str, sc.Variable] = field(default_factory=dict)
    #: name -> (resolution, max_source_resolution), as configure_detector_downsampling
    _downsampled_detectors: dict[str, tuple[int | Mapping[str, int], int | None]] = (
        field(default_factory=dict)
    )
    _downsampling_cache: dict[str, DetectorDownsampling] = field(default_factory=dict)
    #: name -> (x, y), as configure_pixel_size
    _pixel_sizes: dict[str, tuple[sc.Variable, sc.Variable]] = field(
        default_factory=dict, init=False
    )
    _nexus_file: str | None = None
    _timeseries_workflow_handle: SpecHandle | None = field(default=None, init=False)
    _wavelength_lut_handle: SpecHandle | None = field(default=None, init=False)
    _logical_views: list[LogicalViewConfig] = field(default_factory=list, init=False)
    _logical_view_handles: dict[str, SpecHandle] = field(
        default_factory=dict, init=False
    )
    _pixellated_monitors: set[str] = field(default_factory=set, init=False)
    _factories_loaded: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """Auto-register standard workflow specs based on instrument metadata."""
        from ess.livedata.workflows.timeseries_workflow_specs import (
            register_timeseries_workflow_specs,
        )

        from .chopper import declare_chopper_setpoint_streams

        # Choppers are an instrument concern: declaring them implies the
        # synthetic delay_setpoint streams the ChopperSynthesizer emits. Done
        # before the f144 snapshot below so they register as timeseries sources.
        declare_chopper_setpoint_streams(self.streams, self.choppers)

        self._timeseries_workflow_handle = register_timeseries_workflow_specs(
            instrument=self, source_names=self._timeseries_source_names()
        )
        # Choppers imply the wavelength-LUT workflow: its synthetic source, spec,
        # and per-chopper setpoint context all derive from the chopper list, so
        # registration is auto-wired here and the factory in load_factories.
        if self.choppers:
            from ess.livedata.workflows.wavelength_lut_workflow_specs import (
                register_wavelength_lut_workflow_spec,
            )

            self._wavelength_lut_handle = register_wavelength_lut_workflow_spec(self)

    def _timeseries_source_names(self) -> list[str]:
        """Plain f144 streams plus merged Device streams, minus device substreams.

        Device substreams are suppressed by :class:`DeviceSynthesizer` and must
        not appear as standalone timeseries entries; the merged Device stream
        takes their place. Sorted alphabetically for stable UI ordering.
        """
        suppressed = {n for d in self.devices.values() for n in d.substream_names}
        return sorted((set(self.f144_streams) - suppressed) | set(self.devices))

    @property
    def f144_streams(self) -> dict[str, F144Stream]:
        """Subset of :attr:`streams` carrying f144 (NXlog) data."""
        return {
            name: stream
            for name, stream in self.streams.items()
            if isinstance(stream, F144Stream)
        }

    @property
    def source_pulse_stream(self) -> str | None:
        """Name of the timing stream the source pulse pattern is derived from.

        The f144 stream of :data:`~ess.livedata.config.source_pulses.NI_ACQ_START_PV`,
        ``None`` if the instrument has no such stream. :attr:`source_pulses_override`
        takes precedence over it. Without either, the source has a pulse on every
        14 Hz tick.
        """
        return next(
            (
                name
                for name, stream in self.f144_streams.items()
                if stream.source == NI_ACQ_START_PV
            ),
            None,
        )

    @property
    def devices(self) -> dict[str, Device]:
        """Subset of :attr:`streams` carrying synthesised :class:`Device` streams."""
        return {
            name: stream
            for name, stream in self.streams.items()
            if isinstance(stream, Device)
        }

    def offer_context_stream(self, *, workflow_key: Any, stream_name: str) -> None:
        """Offer a stream to every workflow, keyed by the Sciline key it fills.

        The counterpart to
        :meth:`~ess.livedata.workflows.workflow_factory.SpecHandle.add_context_binding`.
        Both end up as ``{stream name: workflow key}`` entries in a job's
        ``context_keys`` and in its gate; they differ in what decides *which jobs*
        get the entry.

        An offer names no spec, source or params. A graph asks for the stream
        simply by containing ``workflow_key``, and the workflow build
        (``StreamProcessorWorkflow.build``) reads that request off the finished
        graph. The streamed wavelength lookup table (ADR 0010) is the motivating
        case: one spec feeds a job either through the table or straight from
        time-of-arrival depending on its params, and only the built graph knows
        which.

        A binding is needed where that reading cannot work: when the stream
        filling a key varies per source. Offers are bijective -- one stream per key
        and one key per stream, instrument-wide -- and so cannot express the latter.

        A binding also routes more precisely, which is what keeps a stream
        private to one spec off the offer side. Route derivation runs at startup
        with no params, whereas an offer is taken up per job from the built
        graph, so every service hosting any spec must subscribe to every offered
        stream. A spec-scope binding subscribes only the service running that
        spec -- the wavelength-LUT chopper setpoints, consumed by one workflow on
        the timeseries service, stay bindings for this reason.

        Offer only streams that are actually published; :meth:`validate` checks
        this. Gating on a stream nobody publishes would leave the job in
        ``pending_context`` forever, whereas a graph asking for a key nobody
        offers fails loudly at job creation on the unsatisfied key.
        """
        if (previous := self._offered_context_streams.get(workflow_key)) not in (
            None,
            stream_name,
        ):
            raise ValueError(
                f"Context stream for workflow key {workflow_key} already "
                f"offered as {previous!r}, cannot also offer {stream_name!r}"
            )
        for key, name in self._offered_context_streams.items():
            if name == stream_name and key != workflow_key:
                raise ValueError(
                    f"Context stream {stream_name!r} is already offered for "
                    f"workflow key {key}, cannot also serve {workflow_key}"
                )
        self._offered_context_streams[workflow_key] = stream_name

    @property
    def offered_context_streams(self) -> dict[Any, str]:
        """Offered context streams, as workflow key -> wire name.

        Handed to every workflow build, which keeps whichever entries its graph
        turns out to need (see :meth:`offer_context_stream`).
        """
        return dict(self._offered_context_streams)

    @property
    def transform_streams(self) -> dict[str, str]:
        """NeXus path -> name of the stream driving the transform at that path.

        Lists the motor-driven transforms of the geometry artifact. A job looks up
        the placeholders on the chains it reads here (see
        ``StreamProcessorWorkflow.build``). Only a job's graph says which it reads,
        so a service hosting specs subscribes to all of them.
        """
        return dict(self._transform_streams)

    @property
    def lut_components(self) -> frozenset[str]:
        """Components covered by a block of a wavelength lookup table.

        A component riding a live axis with no declared :class:`AxisRange`
        cannot be placed from the geometry artifact, so no block covers it. A
        group with no such component publishes no table, which is what decides
        whether its context stream is declared at all.
        """
        return self._lut_components

    def _matching_bindings(
        self, workflow_id: WorkflowId, source_name: str
    ) -> list[ContextBinding]:
        """Spec-scope bindings applying to a ``(spec, source)``.

        A binding applies when its ``dependent_sources`` include ``source_name``.

        Raises :class:`KeyError` for an unregistered ``workflow_id``: an empty
        result means "this workflow binds nothing" and must not be conflated
        with "no such workflow".
        """
        registration = self.workflow_factory.registration(workflow_id)
        if registration is None:
            raise KeyError(
                f"Cannot resolve context keys: workflow {workflow_id} is not "
                "registered with this instrument's workflow factory"
            )
        return [
            binding
            for binding in registration.context_bindings
            if source_name in binding.dependent_sources
        ]

    def bound_context_keys(
        self, workflow_id: WorkflowId, source_name: str
    ) -> dict[str, Any]:
        """The context keys bound by :class:`ContextBinding` for a ``(spec, source)``.

        Returns ``{stream_name: workflow_key}``, the inverse orientation of
        :attr:`offered_context_streams`; context wire names equal their stream
        names, so the keys are the context streams the job subscribes to. The
        subset it waits for is :meth:`bound_gating_streams`. A binding applies
        to every job on a dependent source, which is why this needs no params: a
        stream only some of a spec's jobs consume is offered instead (see
        :meth:`offer_context_stream`), and resolved per job against the graph it
        builds.

        Two bindings naming one stream for different keys is a declaration
        mistake and is rejected at registration by :meth:`validate`, not here.
        """
        return {
            binding.stream_name: binding.workflow_key
            for binding in self._matching_bindings(workflow_id, source_name)
        }

    def bound_gating_streams(
        self, workflow_id: WorkflowId, source_name: str
    ) -> set[str]:
        """The context streams a ``(spec, source)`` job waits for (ADR 0002).

        The stream names of every matching binding. This is the
        binding-declared half of the gate; the streams a job's built graph asks
        for out of those merely *offered* are the other half, and are added by
        ``JobFactory`` (ADR 0010).

        A binding with a :attr:`ContextBinding.default` gates too, and opens on
        the first tick: :meth:`bound_context_defaults` supplies the value the
        ``JobManager`` satisfies the gate with when the cache has none.
        """
        return {
            binding.stream_name
            for binding in self._matching_bindings(workflow_id, source_name)
        }

    def bound_context_defaults(
        self, workflow_id: WorkflowId, source_name: str
    ) -> dict[str, Any]:
        """Cold-start values for the bound context streams that declare one.

        ``{stream_name: default}`` over the matching bindings whose
        :attr:`ContextBinding.default` is set, i.e. those whose absence is a
        representable state rather than something to wait for. The
        ``JobManager`` opens the gate on these without the producer having
        published, delivering the default by the same path a cached value
        takes.
        """
        return {
            binding.stream_name: binding.default
            for binding in self._matching_bindings(workflow_id, source_name)
            if binding.default is not NO_DEFAULT
        }

    @property
    def nexus_file(self) -> str:
        from ess.livedata.preprocessors.detector_data import (
            get_nexus_geometry_filename,
        )

        if self._nexus_file is None:
            try:
                self._nexus_file = get_nexus_geometry_filename(self.name)
            except ValueError as e:
                raise ValueError(
                    f"Nexus file not set or found for instrument {self.name}."
                ) from e
        return self._nexus_file

    def configure_detector_downsampling(
        self,
        name: str,
        *,
        resolution: int | Mapping[str, int],
        max_source_resolution: int | None = None,
    ) -> None:
        """
        Ingest a detector at reduced resolution.

        Opt-in per detector. Event ids are remapped to a coarser grid in the
        preprocessor, before pixel grouping, so the full-resolution grid is
        never materialized. For a 4096x4096 panel downsampled to 512x512 this
        replaces a 16.7-million-bin group-and-merge per update with a
        262-thousand-bin grouping.

        The type of ``resolution`` selects how the preprocessor learns the
        layout of the grid the detector streams:

        - ``int``: a square readout that is reconfigured during operation and
          announces it on no stream we consume. The preprocessor infers the
          streamed side length from the observed event ids and follows it when
          it changes; see
          :class:`~ess.livedata.preprocessors.downsample_pixel_ids.DownsamplePixelIds`.
          Counts taken at different source resolutions are not commensurable,
          so a change resets the cumulative accumulators, exactly as a
          detector move does. ``max_source_resolution`` is required.
        - ``Mapping[str, int]``: a fixed readout. Its layout is the declared
          ``detector_number``, which must therefore be present, and the mapping
          gives the target size per named dim of it, e.g.
          ``{'y': 250, 'x': 250}``. Dims omitted keep their full size. Each
          target size must divide the declared one. ``max_source_resolution`` must
          not be given.

        What the declared grid is trusted for, and why, is
        :func:`~ess.livedata.config.detector_downsampling.resolve_downsampling`.

        Only meaningful for logical views, which address pixels by index. A
        geometric view resolves pixel positions from the file and would need
        those positions merged to match, which this does not do.

        Parameters
        ----------
        name:
            Name of the detector (must be in ``self.detector_names``).
        resolution:
            Side length of the square target grid, or target size per dim.
        max_source_resolution:
            Inferred readout only: the largest side length the hardware can
            read out, which bounds the inference so that a corrupt id cannot
            raise it. A hardware fact, which is why it is stated here rather
            than read from the geometry file: that file records one past
            configuration of a setting that changes during operation. Must be
            ``resolution`` times a power of two, since the inference reaches
            candidates by doubling; see ``is_reachable_resolution``.
        """
        if name not in self.detector_names:
            raise ValueError(
                f"Detector {name} not in declared detector_names. "
                f"Available detectors: {self.detector_names}"
            )
        if isinstance(resolution, Mapping):
            if max_source_resolution is not None:
                raise ValueError(
                    f"Detector {name}: max_source_resolution applies only to an "
                    "inferred readout (int resolution). A fixed readout takes "
                    "its layout from the declared detector_number."
                )
            if not resolution or not all(
                isinstance(size, int) and not isinstance(size, bool) and size > 0
                for size in resolution.values()
            ):
                raise ValueError(
                    "resolution must give positive integer sizes, got "
                    f"{dict(resolution)}"
                )
            resolution = dict(resolution)
        else:
            if resolution <= 0:
                raise ValueError(f"resolution must be positive, got {resolution}")
            if max_source_resolution is None:
                raise ValueError(
                    f"Detector {name}: an inferred readout (int resolution) "
                    "needs max_source_resolution, the largest it can be."
                )
            if not is_reachable_resolution(max_source_resolution, resolution):
                raise ValueError(
                    f"max_source_resolution {max_source_resolution} must be the "
                    f"resolution {resolution} times a power of two, for "
                    f"detector {name}."
                )
        self._downsampled_detectors[name] = (resolution, max_source_resolution)

    def get_downsampling(self, name: str) -> DetectorDownsampling | None:
        """
        Resolved reduced-resolution ingest settings, or None if not configured.

        Resolved lazily so that the geometry file, loaded by
        :meth:`load_factories`, can be consulted where it is available.
        Because the result is cached, :meth:`load_factories` resolves every
        configured detector once the file has been read, so that an earlier
        caller cannot latch the file-less fallback.
        """
        configured = self._downsampled_detectors.get(name)
        if configured is None:
            return None
        if (cached := self._downsampling_cache.get(name)) is None:
            resolution, max_source_resolution = configured
            cached = resolve_downsampling(
                name,
                resolution,
                max_source_resolution,
                self._detector_numbers.get(name),
            )
            self._downsampling_cache[name] = cached
        return cached

    def configure_pixel_size(
        self, name: str, *, x: sc.Variable, y: sc.Variable
    ) -> None:
        """
        Declare the physical size of a detector's pixels.

        Logical views over detectors with a pixel size weight their image pixels
        by detector area, see :meth:`add_logical_view`. Must therefore be called
        before registering a logical view of the detector.

        The size is a hardware fact, which is why it is stated here rather than
        read from the geometry file at runtime: the views it determines are
        registered without the file.

        Parameters
        ----------
        name:
            Name of the detector (must be in ``self.detector_names``).
        x, y:
            Pixel size along the two axes, as scalars with a length unit. For the
            pixels of the declared grid: the ``detector_number`` of the geometry
            file or of :meth:`configure_detector`, or for an inferred readout (see
            :meth:`configure_detector_downsampling`) the grid at
            ``max_source_resolution``.
        """
        if name not in self.detector_names:
            raise ValueError(
                f"Detector {name} not in declared detector_names. "
                f"Available detectors: {self.detector_names}"
            )
        for size in (x, y):
            if (
                size.ndim != 0
                or size.unit is None
                or size.unit.to_dict().get('powers') != {'m': 1}
                or not size.value > 0
            ):
                raise ValueError(
                    f"Pixel size of {name} must be a positive scalar length, "
                    f"got {size}."
                )
        if covering := [
            view.name for view in self._logical_views if name in view.source_names
        ]:
            raise ValueError(
                f"Configure the pixel size of {name} before registering logical "
                f"views of it: {covering} are registered already and do not weight "
                "by area."
            )
        self._pixel_sizes[name] = (x, y)

    def get_pixel_area(self, name: str) -> sc.Variable | None:
        """
        Area of one pixel of the grid :meth:`get_detector_number` returns.

        For a detector downsampled at ingest, the area of one pixel of the
        downsampled grid: the configured pixel covers the largest grid the
        detector can stream, and downsampling preserves the total area.

        Parameters
        ----------
        name:
            Name of the detector.

        Returns
        -------
        :
            Area in mm², or None if no pixel size is configured.
        """
        if (size := self._pixel_sizes.get(name)) is None:
            return None
        x, y = size
        area = (x * y).to(unit='mm**2', dtype='float64')
        if (downsampling := self.get_downsampling(name)) is not None:
            area *= math.prod(downsampling.max_source_shape) / downsampling.grid.size
        return area

    def configure_detector(
        self,
        name: str,
        detector_number: sc.Variable | None = None,
    ) -> None:
        """
        Configure detector-specific metadata.

        Parameters
        ----------
        name
            Name of the detector (must be in self.detector_names).
        detector_number
            Optional explicit detector_number array (e.g., computed arrays for NMX).
        """
        if name not in self.detector_names:
            raise ValueError(
                f"Detector {name} not in declared detector_names. "
                f"Available detectors: {self.detector_names}"
            )
        if detector_number is not None:
            self._detector_numbers[name] = detector_number

    def _load_detector_from_nexus(self, name: str) -> None:
        """Load detector_number from nexus file."""
        candidate = snx.load(
            self.nexus_file,
            root=f'entry/instrument/{name}/detector_number',
        )
        if not isinstance(candidate, sc.Variable):
            raise ValueError(
                f"Detector {name} not found in {self.nexus_file}. "
                "Please provide a detector_number explicitly via configure_detector()."
            )
        self._detector_numbers[name] = candidate

    def get_detector_number(self, name: str) -> sc.Variable:
        if (downsampling := self.get_downsampling(name)) is not None:
            return downsampling.grid
        return self._detector_numbers[name]

    def configure_pixellated_monitor(
        self,
        name: str,
        detector_number: sc.Variable | None = None,
    ) -> None:
        """Mark a monitor as pixellated (has meaningful per-pixel event IDs).

        This tells the adapter to emit ``DetectorEvents`` (preserving pixel_id)
        instead of plain ``MonitorEvents`` for this source.

        Parameters
        ----------
        name
            Name of the monitor (must be in self.monitors).
        detector_number
            Optional explicit detector_number array. If not provided,
            ``load_factories`` will attempt to load it from the NeXus file.
        """
        if name not in self.monitors:
            raise ValueError(
                f"Source '{name}' not in declared monitors. "
                f"Available monitors: {self.monitors}"
            )
        self._pixellated_monitors.add(name)
        if detector_number is not None:
            self._detector_numbers[name] = detector_number

    @property
    def pixellated_monitor_sources(self) -> frozenset[str]:
        """Source names of monitors registered as pixellated."""
        return frozenset(self._pixellated_monitors)

    def get_source_title(self, source_name: str) -> str:
        """Get display title for a source, falling back to source_name.

        Parameters
        ----------
        source_name:
            Internal source name (e.g., detector name, monitor name).

        Returns
        -------
        :
            Human-readable title if defined, otherwise the source_name itself.
        """
        if metadata := self.source_metadata.get(source_name):
            return metadata.title
        return source_name

    def get_dim_title(self, dim: str) -> str:
        """Get display title for a coord/dim name.

        Per-instrument ``dim_titles`` take precedence over
        :data:`DEFAULT_DIM_TITLES`. Falls back to the raw ``dim`` if no
        mapping is defined.
        """
        return self.dim_titles.get(dim, DEFAULT_DIM_TITLES.get(dim, dim))

    def get_source_description(self, source_name: str) -> str:
        """Get description for a source.

        Parameters
        ----------
        source_name:
            Internal source name (e.g., detector name, monitor name).

        Returns
        -------
        :
            Description if defined, otherwise an empty string.
        """
        if metadata := self.source_metadata.get(source_name):
            return metadata.description
        return ''

    def register_detector_view(
        self,
        *,
        name: str,
        title: str,
        description: str,
        source_names: Sequence[str],
        group: WorkflowGroup = DETECTORS,
        service: str | None = None,
        roi_support: bool = True,
        output_ndim: int | None = None,
        output_template: sc.DataArray | None = None,
        spectrum_view: SpectrumViewSpec | None = None,
        params: type[pydantic.BaseModel] | None = None,
        device_outputs: dict[str, str] | None = None,
        _per_area: bool = False,
    ) -> SpecHandle:
        """
        Register a detector-view spec, deriving its params and outputs models.

        ``roi_support`` is the sole declaration of whether the view has ROI:
        it selects the outputs model carrying the ROI readbacks, from which
        :meth:`load_factories` in turn binds the request streams (see
        :func:`~ess.livedata.workflows.detector_view.bind_roi_requests`).

        Use this for a view whose factory is attached by hand in
        ``factories.py`` -- a geometric projection, or one reading
        instrument-specific ``params``. :meth:`add_logical_view` builds on it
        for views the standard logical-view factory serves, which need no
        ``factories.py`` code at all.

        Parameters
        ----------
        name:
            Unique name for the view within the given group.
        title:
            Human-readable title for the view.
        description:
            Description of the view.
        source_names:
            List of source names this view applies to.
        group:
            Display-oriented :class:`WorkflowGroup` this view belongs to.
        service:
            Name of the backend service responsible for running this workflow.
            Defaults to ``group.name``.
        roi_support:
            Whether ROI selection is supported for this view. Geometric
            projections always support it; a logical view that does not map
            output pixels back to input pixels does not.
        output_ndim:
            Number of dimensions for spatial outputs. Defaults to 2.
        output_template:
            Template for the spatial outputs, in place of the generic one of
            ``output_ndim`` dims. Pass it when the output's dims and coords are
            known at registration, so the dashboard can select plotters by them.
        spectrum_view:
            Optional ``SpectrumViewSpec`` enabling a ``spectrum_view`` output
            derived from the cumulative accumulated histogram via a
            per-instrument transform.
        params:
            Params model, when the factory needs fields beyond the standard
            detector-view ones. Defaults to the model derived from
            ``spectrum_view``.
        device_outputs:
            Outputs of this view exposed to NICOS as derived devices. Pass
            :data:`~ess.livedata.config.device_contract.DETECTOR_VIEW_DEVICES`
            (total plus image) on the one view per detector bank whose outputs
            are the bank's devices; pass
            :data:`~ess.livedata.config.device_contract.COUNTS_TOTAL_DEVICE`
            alone for the total only.
        _per_area:
            Whether the ROI outputs carry the detector area (``detector_area``)
            in place of the number of detector pixels (``detector_pixels``).
            Private to :meth:`add_logical_view`, which sets it for views weighting
            by area; geometric projections always count detector pixels.

        Returns
        -------
        :
            Handle for the registered spec.
        """
        from ess.livedata.workflows.detector_view_specs import (
            make_detector_view_outputs,
            make_detector_view_params,
        )

        return self.register_spec(
            group=group,
            service=service,
            name=name,
            version=1,
            title=title,
            description=description,
            source_names=list(source_names),
            params=(
                make_detector_view_params(spectrum_view=spectrum_view)
                if params is None
                else params
            ),
            outputs=make_detector_view_outputs(
                output_ndim,
                output_template=output_template,
                roi_support=roi_support,
                per_area=_per_area,
                spectrum_view=spectrum_view,
            ),
            device_outputs=device_outputs,
        )

    def add_logical_view(
        self,
        *,
        name: str,
        title: str,
        description: str,
        source_names: Sequence[str],
        transform: Callable[[sc.DataArray, str], sc.DataArray] | None = None,
        group: WorkflowGroup = DETECTORS,
        service: str | None = None,
        roi_support: bool = True,
        output_ndim: int | None = None,
        output_template: sc.DataArray | None = None,
        reduction_dim: str | list[str] | None = None,
        reverse: Sequence[str] | Mapping[str, Sequence[str]] = (),
        depth_dims: Sequence[str] = (),
        spectrum_view: SpectrumViewSpec | None = None,
        device_outputs: dict[str, str] | None = None,
        wavelength: bool = False,
    ) -> SpecHandle:
        """
        Register a logical detector view.

        This registers the view spec immediately (lightweight) and stores the
        configuration for later factory attachment during load_factories().
        Parameters other than those below are as for
        :meth:`register_detector_view`, which registers the spec.

        A 2D output is plotted with ``dims[0]`` vertical and ``dims[-1]``
        horizontal, index 0 at the bottom left. Orient the image as the detector
        is seen from the sample: lab +y up, and for a forward detector (looking
        downstream) screen-right is lab -x, since NeXus x points left. Geometry
        files often number pixels from the top or from +x, so check each axis
        against the file's pixel positions (``tests/helpers/logical_view.py``)
        and fix directions with ``reverse``, not in ``transform``.

        If its sources have a pixel size (:meth:`configure_pixel_size`), the view
        weights by detector area: pixel weighting divides each image pixel by the
        total area of the detector pixels behind it, giving counts/mm², and the
        ROI outputs carry that area as the ``detector_area`` coord. Otherwise its
        images are not weighted, since every image pixel has the same number of
        detector pixels behind it, and the ROI outputs carry the number of
        detector pixels as the ``detector_pixels`` coord. Either all sources of a
        view have a pixel size or none.

        Parameters
        ----------
        transform:
            Function that transforms raw detector data to the view output.
            Signature: ``(da: DataArray, source_name: str) -> DataArray``.
            The ``source_name`` identifies which detector bank the data is from,
            allowing a single transform to handle multiple banks with different
            parameters (e.g., different fold sizes).
            If reduction_dim is specified, the transform should NOT include
            summing - that is handled separately to enable proper ROI index mapping.
            If None, identity (no reshaping).
        reduction_dim:
            Dimension(s) to sum over after applying transform. If specified,
            enables proper ROI support by tracking which input pixels contribute
            to each output pixel.
        reverse:
            Output dimension(s) whose order is reversed, applied after the
            ``reduction_dim`` sum: for all sources, or as a mapping from source name
            to dims for sources that differ. It costs only the output's bin
            indices per batch, while reversing in ``transform`` would cost every
            input pixel's.
        depth_dims:
            Reduction dims along which the detector's pixels lie one behind the
            other, as seen from the sample, such as stacked detection planes. A
            view weighting by area counts the front face of such a stack once,
            so its images are counts per mm² of detector face.
        wavelength:
            Offer wavelength mode in addition to TOA. The view then takes its
            pixels, and their positions, from the instrument's geometry file
            instead of the configured ``detector_number``: wavelength needs
            ``Ltotal`` per pixel to index the lookup table with. The positions
            are used as the file states them.

        Returns
        -------
        :
            Handle for the registered spec.
        """
        from ess.livedata.workflows.detector_view_specs import (
            DetectorViewParams,
            TOAOnlyDetectorViewParams,
            make_detector_view_params,
        )

        if isinstance(reverse, Mapping) and (
            unknown := set(reverse) - set(source_names)
        ):
            raise ValueError(
                f"Logical view '{name}' reverses dims for unknown sources "
                f"{sorted(unknown)}; its sources are {list(source_names)}."
            )
        reduced = (
            {reduction_dim}
            if isinstance(reduction_dim, str)
            else set(reduction_dim or ())
        )
        if unreduced := set(depth_dims) - reduced:
            raise ValueError(
                f"Logical view '{name}' has depth dims {sorted(unreduced)} that are "
                f"not among its reduction dims {sorted(reduced)}."
            )
        sized = [source for source in source_names if source in self._pixel_sizes]
        if sized and len(sized) != len(source_names):
            raise ValueError(
                f"Logical view '{name}' mixes sources with a pixel size {sized} "
                "and without. Its image and ROI outputs would be in counts/mm² for "
                "some sources and unweighted for others."
            )
        per_area = bool(sized)
        # Without ``wavelength`` a view runs on ``InstrumentDetectorSource``,
        # which carries no geometry, so there is no Ltotal to index a wavelength
        # lookup table with. Offering the mode would fail at job start.
        handle = self.register_detector_view(
            name=name,
            title=title,
            description=description,
            source_names=source_names,
            group=group,
            service=service,
            roi_support=roi_support,
            output_ndim=output_ndim,
            output_template=output_template,
            spectrum_view=spectrum_view,
            params=make_detector_view_params(
                spectrum_view=spectrum_view,
                base=DetectorViewParams if wavelength else TOAOnlyDetectorViewParams,
                pixel_weighting=per_area,
            ),
            device_outputs=device_outputs,
            _per_area=per_area,
        )
        self._logical_view_handles[name] = handle
        self._logical_views.append(
            LogicalViewConfig(
                name=name,
                title=title,
                description=description,
                source_names=list(source_names),
                transform=transform,
                roi_support=roi_support,
                output_ndim=output_ndim,
                reduction_dim=reduction_dim,
                spectrum_view=spectrum_view,
                wavelength=wavelength,
                reverse=reverse,
                depth_dims=tuple(depth_dims),
                per_area=per_area,
            )
        )
        return handle

    def get_logical_view(self, name: str) -> LogicalViewConfig:
        """Return the configuration of the logical view registered as ``name``."""
        for config in self._logical_views:
            if config.name == name:
                return config
        raise KeyError(f"No logical view named '{name}' in {self.name}.")

    def register_spec(
        self,
        *,
        group: WorkflowGroup = REDUCTION,
        service: str | None = None,
        name: str,
        version: int,
        title: str,
        description: str = '',
        source_names: Sequence[str] | None = None,
        params: type[pydantic.BaseModel] = NoParams,
        aux_sources: AuxSources | None = None,
        outputs: type[Any],
        device_outputs: dict[str, str] | None = None,
        context_outputs: dict[str, str] | None = None,
        reset_on_run_transition: bool = True,
        supports_reset: bool = True,
    ) -> SpecHandle:
        """
        Register workflow spec, return handle for later factory attachment.

        This is the first phase of two-phase registration. The spec is registered
        with explicit parameters and a handle is returned that can be used later
        to attach the factory implementation.

        Parameters
        ----------
        group:
            Display-oriented :class:`WorkflowGroup` for the workflow
            (default: ``REDUCTION``).
        service:
            Name of the backend service responsible for running this workflow.
            Defaults to ``group.name``.
        name:
            Name to register the workflow under.
        version:
            Version of the workflow. This is used to differentiate between different
            versions of the same workflow.
        title:
            Title of the workflow. This is used for display in the UI.
        description:
            Optional description of the workflow.
        source_names:
            Optional list of source names that the workflow can handle. This is used to
            create a workflow specification.
        params:
            Pydantic model class defining workflow parameters. Must be explicit
            (not inferred from factory). Defaults to :class:`NoParams` for
            workflows that take no configuration.
        aux_sources:
            Optional declarative auxiliary source definitions. If provided,
            this will be used for validation and UI generation. The auxiliary source
            configuration is handled by the Job layer and is not passed to the workflow
            factory function.
        outputs:
            Pydantic model class defining workflow outputs with metadata.
            Field names should be simplified identifiers (e.g., 'i_of_d_two_theta')
            that match keys returned by workflow.finalize(). Field metadata (title,
            description) provides human-readable information for the UI.

        Returns
        -------
        Handle for attaching factory later.
        """
        spec = WorkflowSpec(
            instrument=self.name,
            group=group,
            name=name,
            version=version,
            title=title,
            description=description,
            source_names=list(source_names or []),
            params=params,
            aux_sources=aux_sources,
            outputs=outputs,
            device_outputs=device_outputs or {},
            context_outputs=context_outputs or {},
            reset_on_run_transition=reset_on_run_transition,
            supports_reset=supports_reset,
        )
        return self.workflow_factory.register_spec(spec, service=service)

    def load_factories(self) -> None:
        """
        Load and initialize instrument-specific factories.

        This method:
        1. Imports the instrument package (lightweight - just specs)
        2. Auto-attaches timeseries factory if specs were registered
        3. Auto-attaches logical view factories if views were registered
        4. Calls instrument-specific setup_factories(self)
        5. Binds the ROI request streams of every ROI-publishing spec
        6. Auto-loads detector_numbers from nexus for unconfigured detectors

        Idempotent: a second call on a loaded instrument is a no-op. The steps
        append registration state (context bindings, LUT ranges), and the
        synthesised per-chopper setpoint keys are fresh objects on every run,
        so re-running would leave duplicate bindings with conflicting keys.
        """
        import importlib

        if self._factories_loaded:
            return

        module = importlib.import_module(f'ess.livedata.config.instruments.{self.name}')

        if self._timeseries_workflow_handle is not None:
            from ess.livedata.workflows.timeseries import (
                TimeseriesStreamProcessor,
            )

            self._timeseries_workflow_handle.attach_factory()(
                TimeseriesStreamProcessor.create_workflow
            )

        if self._logical_views:
            from ess.livedata.workflows.detector_view import (
                DetectorViewFactory,
                InstrumentDetectorSource,
                NeXusDetectorSource,
            )

            for config in self._logical_views:
                handle = self._logical_view_handles[config.name]
                # get_pixel_area resolves downsampling, so it is called when a
                # workflow is created, after the detector numbers have loaded.
                view_config = config.view_config(pixel_area=self.get_pixel_area)
                factory = DetectorViewFactory(
                    data_source=(
                        NeXusDetectorSource(self.nexus_file)
                        if config.wavelength
                        else InstrumentDetectorSource(self)
                    ),
                    view_config=view_config,
                )
                handle.attach_factory()(factory.make_workflow)

        if self.choppers:
            from ess.livedata.preprocessors.detector_data import (
                get_nexus_geometry_filename,
            )
            from ess.livedata.workflows.lut_context import (
                offer_lut_context_streams,
            )
            from ess.livedata.workflows.wavelength_lut_workflow import (
                attach_wavelength_lut_factory,
            )

            self._lut_components = attach_wavelength_lut_factory(
                self._wavelength_lut_handle,
                choppers=self.choppers,
                nexus_filename=str(get_nexus_geometry_filename(self.name)),
                detectors=self.detector_names,
                monitors=self.monitors,
                axis_ranges=self.axis_ranges,
                declared_ltotal=self.declared_ltotal,
            )
            # Before setup_factories: a consuming spec neither declares nor
            # inherits anything here, it just inserts a provider taking the key.
            offer_lut_context_streams(self)

        if hasattr(module, 'setup_factories'):
            module.setup_factories(self)

        self._attach_default_monitor_factories()

        from ess.livedata.workflows.detector_view import bind_roi_requests

        bind_roi_requests(self.workflow_factory)

        self.validate()
        self._transform_streams = self._find_transform_streams()

        for name in (*self.detector_names, *self._pixellated_monitors):
            if name not in self._detector_numbers:
                try:
                    self._load_detector_from_nexus(name)
                except (ValueError, KeyError):
                    # NeXus file not available, or detector_number not found at
                    # the expected path (e.g., monitors lack a detector_number
                    # dataset — they must provide it via configure_pixellated_monitor)
                    pass
        self._factories_loaded = True

        # Must follow the loop above: get_downsampling caches, so resolving it
        # any earlier would freeze the file-less fallback for the process.
        for name in self._downsampled_detectors:
            self.get_downsampling(name)

    def _find_transform_streams(self) -> dict[str, str]:
        from ess.livedata.nexus_helpers import live_transform_paths

        try:
            filename = self.nexus_file
        except ValueError:
            return {}
        return match_transform_streams(self.streams, live_transform_paths(filename))

    def _attach_default_monitor_factories(self) -> None:
        """Attach the shared monitor workflow factory where none was provided.

        Monitor specs are parameterized by a :class:`MonitorDataParamsBase`
        model and otherwise share a single factory. An instrument needing a
        different one can attach its own in ``setup_factories``; this fills in
        the default for the rest. Done in
        this backend-only factory phase rather than at spec registration so the
        dashboard, which imports specs but never calls ``load_factories``, holds
        no factory references.
        """
        from ess.livedata.workflows.monitor_workflow_specs import (
            MonitorDataParamsBase,
            make_monitor_workflow_factory,
        )

        factory = make_monitor_workflow_factory(self)
        for reg in list(self.workflow_factory.registrations()):
            if reg.factory is None and issubclass(
                reg.spec.params, MonitorDataParamsBase
            ):
                self.workflow_factory.attach_factory(reg.spec.get_id())(factory)

    def validate(self) -> None:
        """Check registration-time invariants across all bindings and specs.

        Run at the end of :meth:`load_factories`; exposed separately so a
        synthetic instrument assembled in a test can be checked without the
        package-import and NeXus-loading machinery. Raises :class:`ValueError`
        on the first violation.
        """
        self._validate_context_binding_declarations()
        self._validate_offered_context_streams()

    def _validate_offered_context_streams(self) -> None:
        """Raise if an offered context stream is not published by anything.

        A gate on a name nothing publishes never opens, leaving every consuming
        job in ``pending_context`` forever. Two publishers are legitimate: a
        declared instrument stream, and a workflow output republished as a
        context stream (:attr:`WorkflowSpec.context_outputs`). Device substreams
        are excluded: ``DeviceSynthesizer`` suppresses them in favour of the merged
        device stream.
        """
        published = set(self.streams) - {
            name for device in self.devices.values() for name in device.substream_names
        }
        for spec in self.workflow_factory.values():
            published.update(spec.context_outputs.values())
        for key, name in self._offered_context_streams.items():
            if name not in published:
                raise ValueError(
                    f"Context stream {name!r} offered for workflow key {key} is "
                    "published by neither a declared stream nor a workflow's "
                    "context_outputs; jobs asking for the key would gate forever"
                )

    def _validate_context_binding_declarations(self) -> None:
        """Raise if context bindings that apply together disagree.

        Two collisions are detected, both of them properties of the
        declarations alone: a stream name is fixed at declaration time and a
        binding applies to every job on a dependent source, so no job can create
        or avoid one.

        - **Conflicting keys.** Two bindings naming one stream for different
          Sciline keys. The gate maps each name to one key, so one of the two
          would silently win.
        - **Context-vs-aux.** A context wire name must not match any
          ``aux_sources`` field name on the spec: at ``JobFactory.create``
          time the context and aux mappings are merged into a single
          field→wire dict, and a key clash would silently overwrite the
          aux entry.
        """
        for reg in self.workflow_factory.registrations():
            spec = reg.spec
            aux_field_names: set[str] = (
                set(spec.aux_sources.inputs) if spec.aux_sources is not None else set()
            )
            for source in spec.source_names:
                keys: dict[str, Any] = {}
                for binding in self._matching_bindings(spec.get_id(), source):
                    previous = keys.setdefault(
                        binding.stream_name, binding.workflow_key
                    )
                    if previous != binding.workflow_key:
                        raise ValueError(
                            f"ContextBindings of spec {spec.name!r} on source "
                            f"{source!r} name stream {binding.stream_name!r} for "
                            f"conflicting workflow keys {previous} and "
                            f"{binding.workflow_key}"
                        )
                aux_collisions = set(keys) & aux_field_names
                if aux_collisions:
                    raise ValueError(
                        f"ContextBinding stream-name collision with aux field "
                        f"for spec {spec.name!r} on source {source!r}: "
                        f"{sorted(aux_collisions)} declared as both a "
                        f"context stream and an aux_sources field; the merged "
                        f"field→wire mapping at JobFactory.create would "
                        f"silently overwrite the aux entry"
                    )


instrument_registry = InstrumentRegistry()
