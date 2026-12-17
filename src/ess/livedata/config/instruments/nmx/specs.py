# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
NMX instrument spec registration.
"""

import scipp as sc

from ess.livedata.config import (
    Instrument,
    filter_authorized_streams,
    instrument_registry,
    name_streams,
)
from ess.livedata.config.device_contract import DETECTOR_VIEW_DEVICES
from ess.livedata.config.workflow_spec import MONITORS
from ess.livedata.workflows.monitor_workflow_specs import (
    TOAOnlyMonitorDataParams,
    register_monitor_workflow_specs,
)

from .streams_parsed import PARSED_STREAMS

# Detector panel names
detector_names = [f'detector_panel_{i}' for i in range(4)]

#: Side length one panel is ingested at, a 2x2 binning of the readout. At full
#: resolution a panel publishes 26 MB per update and costs hundreds of
#: milliseconds to group, regardless of how many events arrived. Coarser
#: targets cost proportionally less, but the readout is only 0.4 mm per pixel
#: and this is the view the instrument judges its diffraction pattern from.
PANEL_IMAGE_RESOLUTION = 640
#: Side length of one panel's readout grid. Fixed, unlike the Timepix3 panels
#: of TBL and ODIN, so the ingest takes the layout from the ``detector_number``
#: declared in ``factories.py`` rather than inferring it from the event ids.
PANEL_RESOLUTION = 1280

# Create instrument with detectors and monitors
instrument = Instrument(
    name='nmx',
    detector_names=detector_names,
    monitors=['monitor1', 'monitor2'],
    streams=name_streams(filter_authorized_streams(PARSED_STREAMS)),
)

# Register instrument
instrument_registry.register(instrument)

# TOA-only: wavelength mode needs flight paths, and NMX has no geometry file.
register_monitor_workflow_specs(
    instrument, ['monitor1', 'monitor2'], params=TOAOnlyMonitorDataParams
)

# monitor2 is pixellated, 32x32. The event ids follow the readout's 2-D beam
# monitor numbering, 1 + x + 32 * y. The run files carry no detector_number or
# pixel offsets for it, so the orientation of the image is unconfirmed.
instrument.configure_pixellated_monitor(
    'monitor2',
    detector_number=sc.arange('detector_number', 1, 32 * 32 + 1, unit=None).fold(
        dim='detector_number', sizes={'y': 32, 'x': 32}
    ),
)
instrument.add_logical_view(
    name='monitor_image',
    title='Beam monitor: image',
    description='Event counts per pixel of the pixellated beam monitor.',
    source_names=['monitor2'],
    group=MONITORS,
    output_ndim=2,
    # The monitor_data service does not consume ROI requests.
    roi_support=False,
)

for _panel in detector_names:
    instrument.configure_detector_downsampling(
        _panel,
        resolution={'x': PANEL_IMAGE_RESOLUTION, 'y': PANEL_IMAGE_RESOLUTION},
    )

# Register detector view spec for the panel_xy view
instrument.add_logical_view(
    name='panel_xy',
    title='Detector counts',
    description=(
        f'{PANEL_IMAGE_RESOLUTION}x{PANEL_IMAGE_RESOLUTION} image per panel,'
        f' downsampled from the {PANEL_RESOLUTION}x{PANEL_RESOLUTION} readout'
        ' as the events are ingested.'
    ),
    source_names=detector_names,
    device_outputs=DETECTOR_VIEW_DEVICES,
)
