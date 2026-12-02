# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
DREAM instrument spec registration.
"""

import pydantic
import scipp as sc

from ess.livedata import parameter_models
from ess.livedata.config import (
    Instrument,
    SourceMetadata,
    filter_authorized_streams,
    instrument_registry,
    name_streams,
)
from ess.livedata.config.device_contract import DETECTOR_VIEW_DEVICES
from ess.livedata.config.workflow_spec import (
    AuxInput,
    AuxSources,
    WorkflowOutputsBase,
)
from ess.livedata.workflows.monitor_workflow_specs import (
    register_monitor_workflow_specs,
)

from .streams_parsed import PARSED_STREAMS
from .views import get_mantle_front_layer, get_strip_view, get_wire_view

monitor_names = ['monitor_bunker', 'monitor_cave']
detector_names = [
    'mantle_detector',
    'endcap_backward_detector',
    'endcap_forward_detector',
    'high_resolution_detector',
    'sans_detector',
]


# Create instrument
instrument = Instrument(
    name='dream',
    detector_names=detector_names,
    monitors=monitor_names,
    choppers=[
        'pulse_shaping_chopper1',
        'pulse_shaping_chopper2',
        'band_chopper',
        'overlap_chopper',
        'T0_chopper',
    ],
    streams=name_streams(filter_authorized_streams(PARSED_STREAMS)),
    source_metadata={
        'mantle_detector': SourceMetadata(
            title='Mantle',
            description='Main cylindrical detector covering the mantle region',
        ),
        'endcap_backward_detector': SourceMetadata(
            title='Backward Endcap',
            description='Endcap detector at backward scattering angles',
        ),
        'endcap_forward_detector': SourceMetadata(
            title='Forward Endcap',
            description='Endcap detector at forward scattering angles',
        ),
        'high_resolution_detector': SourceMetadata(
            title='High Resolution',
            description='High-resolution detector bank',
        ),
        'sans_detector': SourceMetadata(
            title='SANS',
            description='Small-angle neutron scattering detector',
        ),
        'monitor_bunker': SourceMetadata(title='Bunker Monitor'),
        'monitor_cave': SourceMetadata(title='Cave Monitor'),
    },
)

# Register instrument
instrument_registry.register(instrument)

monitor_handle = register_monitor_workflow_specs(instrument, monitor_names)

# Register logical detector views
instrument.add_logical_view(
    name='mantle_front_layer',
    title='Mantle front layer',
    description='All voxels of the front layer of the mantle detector.',
    source_names=['mantle_detector'],
    transform=get_mantle_front_layer,
    # The ICD numbers mantle rows from the top; reverse to put lab +y up.
    reverse=('module/cassette/counter',),
)
wire_view_handle = instrument.add_logical_view(
    name='wire_view',
    title='Wire view',
    description=(
        'Counts per wire, summed over strips. One pixel per wire, grouped by the '
        'wire plane (unit, cassette, counter) it belongs to.'
    ),
    source_names=detector_names,
    transform=get_wire_view,
    roi_support=False,
    reduction_dim='strip',
    # The ICD numbers mantle rows from the top; reverse to put lab +y up. The other
    # banks keep the ICD figure layout.
    reverse={'mantle_detector': ('module/cassette/counter',)},
)
strip_view_handle = instrument.add_logical_view(
    name='strip_view',
    title='Strip view',
    description=(
        'Counts per strip, summed over the wires of both counters. One pixel per '
        'strip, grouped by the cassette (unit, cassette) it belongs to.'
    ),
    source_names=detector_names,
    transform=get_strip_view,
    roi_support=False,
    reduction_dim=['counter', 'wire'],
    reverse={'mantle_detector': ('module/cassette',)},
)


# Register detector projection spec. Replaces both the legacy
# DetectorProjection and the Sciline detector view registrations. Which
# projection each bank uses is declared once, on the
# ``GeometricViewConfig`` entries in ``factories.py``.
projection_handle = instrument.register_detector_view(
    name='detector_projection',
    title='Detector Projection',
    description=(
        'Projection of detector banks onto 2D planes. '
        'Uses the appropriate projection for each detector.'
    ),
    source_names=detector_names,
    # The projection carries the NICOS devices, not the logical views.
    device_outputs=DETECTOR_VIEW_DEVICES,
)


dream_aux_sources = AuxSources(
    {
        'cave_monitor': AuxInput(
            choices=('monitor_cave',),
            default='monitor_cave',
            title='Cave Monitor',
            description='Normalization monitor in the instrument cave.',
        ),
    }
)


class PowderWorkflowParams(pydantic.BaseModel):
    """Parameters for DREAM powder reduction workflows."""

    dspacing_edges: parameter_models.DspacingEdges = pydantic.Field(
        title='d-spacing bins',
        description='Define the bin edges for binning in d-spacing.',
        default=parameter_models.DspacingEdges(
            start=0.4,
            stop=3.5,
            num_bins=500,
            unit=parameter_models.DspacingUnit.ANGSTROM,
        ),
    )
    two_theta_edges: parameter_models.TwoTheta = pydantic.Field(
        title='Two-theta bins',
        description='Define the bin edges for binning in 2-theta.',
        default=parameter_models.TwoTheta(
            start=0.4, stop=3.1415, num_bins=100, unit=parameter_models.AngleUnit.RADIAN
        ),
    )
    wavelength_range: parameter_models.WavelengthRange = pydantic.Field(
        title='Wavelength range',
        description='Range of wavelengths to include in the reduction.',
        default=parameter_models.WavelengthRange(
            start=1.1, stop=4.5, unit=parameter_models.WavelengthUnit.ANGSTROM
        ),
    )


class PowderReductionOutputs(WorkflowOutputsBase):
    """Outputs for DREAM powder reduction workflow."""

    focussed_data_dspacing: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['dspacing'], shape=[0], unit='dimensionless'),
            coords={'dspacing': sc.arange('dspacing', 0, unit='angstrom')},
        ),
        title='I(d)',
        description='Focussed intensity as a function of d-spacing.',
    )
    focussed_data_dspacing_two_theta: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(
                dims=['dspacing', 'two_theta'], shape=[0, 0], unit='dimensionless'
            ),
            coords={
                'dspacing': sc.arange('dspacing', 0, unit='angstrom'),
                'two_theta': sc.arange('two_theta', 0, unit='rad'),
            },
        ),
        title='I(d, 2θ)',
        description='Focussed intensity as a function of d-spacing and two-theta.',
    )
    focussed_data_tof: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['tof'], shape=[0], unit='dimensionless'),
            coords={'tof': sc.arange('tof', 0, unit='us')},
        ),
        title='I(TOF)',
        description='Focussed intensity as a function of time-of-flight.',
    )


class PowderReductionWithVanadiumOutputs(PowderReductionOutputs):
    """Outputs for DREAM powder reduction workflow with vanadium normalization."""

    i_of_dspacing: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['dspacing'], shape=[0], unit='counts'),
            coords={'dspacing': sc.arange('dspacing', 0, unit='angstrom')},
        ),
        title='Normalized I(d)',
        description=(
            'Normalized intensity as a function of d-spacing (vanadium-corrected).'
        ),
    )
    i_of_dspacing_two_theta: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['dspacing', 'two_theta'], shape=[0, 0], unit='counts'),
            coords={
                'dspacing': sc.arange('dspacing', 0, unit='angstrom'),
                'two_theta': sc.arange('two_theta', 0, unit='rad'),
            },
        ),
        title='Normalized I(d, 2θ)',
        description=(
            'Normalized intensity as a function of d-spacing and two-theta '
            '(vanadium-corrected).'
        ),
    )
    i_of_tof: sc.DataArray = pydantic.Field(
        default_factory=lambda: sc.DataArray(
            sc.zeros(dims=['tof'], shape=[0], unit='counts'),
            coords={'tof': sc.arange('tof', 0, unit='us')},
        ),
        title='Normalized I(TOF)',
        description=(
            'Normalized intensity as a function of time-of-flight (vanadium-corrected).'
        ),
    )


# Register powder reduction workflow specs
# The SANS detector is included here because the instrument scientist confirmed
# that even though it is primarily a SANS detector, it may also be used for powder
# diffraction measurements.
_powder_detector_names = instrument.detector_names

powder_reduction_handle = instrument.register_spec(
    name='powder_reduction',
    version=1,
    title='Powder reduction',
    description='Powder reduction without vanadium normalization.',
    source_names=_powder_detector_names,
    aux_sources=dream_aux_sources,
    outputs=PowderReductionOutputs,
    params=PowderWorkflowParams,
)

#: The vanadium-normalized reduction is not offered for now. It reads a
#: hard-coded vanadium file, and it is unresolved whether a vanadium run has to
#: be measured at the sample's chopper settings, which decides the lookup table
#: that converts it. Spec and factory are kept so it can be re-enabled.
_VANADIUM_REDUCTION_ENABLED = False

powder_reduction_with_vanadium_handle = (
    instrument.register_spec(
        name='powder_reduction_with_vanadium',
        version=1,
        title='Powder reduction (with vanadium)',
        description='Powder reduction with vanadium normalization.',
        source_names=_powder_detector_names,
        aux_sources=dream_aux_sources,
        outputs=PowderReductionWithVanadiumOutputs,
        params=PowderWorkflowParams,
    )
    if _VANADIUM_REDUCTION_ENABLED
    else None
)
