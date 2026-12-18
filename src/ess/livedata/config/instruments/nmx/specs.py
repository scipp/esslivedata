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
from ess.livedata.workflows.monitor_workflow_specs import (
    TOAOnlyMonitorDataParams,
    register_monitor_workflow_specs,
)

from .._ess import add_cbm_image_view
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

add_cbm_image_view(instrument, ['monitor2'])

for _panel in detector_names:
    instrument.configure_detector_downsampling(
        _panel,
        resolution={'x': PANEL_IMAGE_RESOLUTION, 'y': PANEL_IMAGE_RESOLUTION},
    )
    # Readout pixel size (CODA file x/y_pixel_size).
    instrument.configure_pixel_size(
        _panel, x=sc.scalar(0.4, unit='mm'), y=sc.scalar(0.4, unit='mm')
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
