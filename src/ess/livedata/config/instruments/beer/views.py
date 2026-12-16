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

#: Spatial downsampling factors. They bound each view's screen -- and hence the
#: accumulated per-pixel time-of-arrival histogram behind it -- at a few hundred
#: thousand pixels, in the range of the largest existing detector view (TBL's
#: 512x512 Timepix3). At full 1 mm resolution a single bank would be 12M screen
#: pixels, which is not viable for a live view.
_PANEL_VIEW_FACTOR = 8  # 12 panels of 125x125, i.e. 8 mm pixels
_BANK_VIEW_FACTOR = 4  # one 250x250 image, i.e. 4 mm pixels


def _fold_bank(da: sc.DataArray, *, factor: int) -> sc.DataArray:
    """Fold the flat pixel axis into panels, splitting off spatial binning dims.

    ``factor`` adjacent pixels in each spatial direction end up in the ``x_bin``
    and ``y_bin`` dimensions. Summing those is left to ``reduction_dim`` so that
    ROI index mapping stays intact.
    """
    da = da.fold(dim='detector_number', sizes=BANK_SIZES)
    da = da.fold(dim='y', sizes={'y': -1, 'y_bin': factor})
    return da.fold(dim='x', sizes={'x': -1, 'x_bin': factor})


def get_panel_view(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Fold a bank into its 12 panels, downsampled spatially."""
    return _fold_bank(da, factor=_PANEL_VIEW_FACTOR)


def get_bank_view(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Fold a bank for the panel-summed image, downsampled spatially."""
    return _fold_bank(da, factor=_BANK_VIEW_FACTOR)


def get_panel_counts_view(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Fold a bank into its 12 panels, with all pixels of a panel along ``pixel``.

    Summing ``pixel`` (via ``reduction_dim``) yields the total counts per panel.
    """
    return da.fold(
        dim='detector_number', sizes={'panel': BANK_SIZES['panel'], 'pixel': -1}
    )
