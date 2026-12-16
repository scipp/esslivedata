# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
BEER logical detector view transform functions.

These transforms are registered with the instrument via instrument.add_logical_view()
in specs.py.
"""

import scipp as sc

#: Logical shape of one BEER detector bank, from ``detector_number`` in the
#: NeXus baseline: 12 panels stacked in depth at a 19 mm pitch, each 1000x1000 pixels
#: of 1 mm. The panel axis is the one the instrument team sums over to go from
#: per-panel to per-bank images. Pixel IDs count up fastest along
#: ``x_pixel_offset``, then ``y_pixel_offset``, then panel, as the ``axis``
#: attributes of the offsets in the file state. The file numbers ``y`` from the
#: top of the bank and ``x`` so that, seen from the sample, index 0 is on the
#: left; the views registered in ``specs.py`` reverse ``y`` to put the top up.
BANK_SIZES = {'panel': 12, 'y': 1000, 'x': 1000}

#: Grid each bank is ingested at: 4x4 blocks of the 1 mm pixels, i.e. 4 mm
#: pixels, with the panels kept separate. Event ids are remapped onto it in the
#: preprocessor (``configure_detector_downsampling`` in ``specs.py``), so the
#: views below receive a ``(panel, y, x)`` array of this size. Grouping the full
#: 12M-pixel bank instead costs most of a second per update regardless of the
#: event rate. The resolution bounds the bank view's screen -- and hence the
#: accumulated per-pixel time-of-arrival histogram behind it -- at a few
#: hundred thousand pixels, in the range of the largest existing detector view
#: (TBL's 512x512 Timepix3).
INGEST_RESOLUTION = {'y': 250, 'x': 250}

#: Further binning of the ingested grid for the per-panel view: 8 mm pixels,
#: 12 panels of 125x125.
PANEL_VIEW_FACTOR = 2


def get_panel_view(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Split ``PANEL_VIEW_FACTOR`` adjacent pixels per spatial direction off.

    They end up in the ``y_bin`` and ``x_bin`` dimensions. Summing those is left
    to ``reduction_dim`` so that ROI index mapping stays intact.
    """
    da = da.fold(dim='y', sizes={'y': -1, 'y_bin': PANEL_VIEW_FACTOR})
    return da.fold(dim='x', sizes={'x': -1, 'x_bin': PANEL_VIEW_FACTOR})
