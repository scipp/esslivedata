# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Project per-pixel quantities through a registered logical detector view.

Orientation tests load pixel positions from an instrument's geometry file and
check which way each output dim runs physically. Going through the instrument's
registered view and the real :class:`LogicalProjector` covers the fold, the
reduction and the reversal together, as the detector view workflow applies them.
"""

import scipp as sc

from ess.livedata.config.instrument import instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.workflows.detector_view.projectors import LogicalProjector


def project_pixels(
    instrument: str, view: str, source_name: str, pixels: sc.DataArray
) -> sc.DataArray:
    """Mean of each coord of ``pixels`` per output pixel of a logical view.

    Parameters
    ----------
    instrument:
        Instrument name.
    view:
        Name the logical view is registered under.
    source_name:
        Detector bank the view is applied to.
    pixels:
        Shaped as the detector's pixels are grouped by the detector view workflow,
        e.g. 1-D over ``detector_number``, or the dims of the detector in the
        geometry file. Every coord other than ``detector_number`` must be a float
        coord with all of those dims, e.g. lab-frame ``x``, ``y`` and ``z``.

    Returns
    -------
    :
        Data array of the view's output shape: the number of pixels per output pixel,
        with the mean of each input coord over those pixels. ``detector_number`` is
        kept if the view does not reduce.
    """
    get_config(instrument)  # Registers the instrument
    registered = instrument_registry[instrument]
    config = registered.get_logical_view(view).view_config(
        pixel_area=registered.get_pixel_area
    )
    names = [name for name in pixels.coords if name != 'detector_number']
    events = sc.DataArray(
        sc.ones(sizes=pixels.sizes, unit='counts'),
        coords={name: pixels.coords[name] for name in names},
    ).flatten(to='event')
    binned = sc.DataArray(
        sc.bins(
            begin=sc.arange('event', events.sizes['event'], unit=None).fold(
                'event', sizes=pixels.sizes
            ),
            dim='event',
            data=events,
        ),
        coords={'detector_number': pixels.coords['detector_number']},
    )
    projector = LogicalProjector(
        transform=(
            None
            if config.transform is None
            else lambda da: config.transform(da, source_name)
        ),
        reduction_dim=config.reduction_dim,
        reverse_dims=config.reverse_dims(source_name),
    )
    projected = projector.project_events(binned)
    coords = {name: projected.bins.coords[name].bins.mean() for name in names}
    if 'detector_number' in projected.coords:
        coords['detector_number'] = projected.coords['detector_number']
    return sc.DataArray(projected.data.bins.size(), coords=coords)
