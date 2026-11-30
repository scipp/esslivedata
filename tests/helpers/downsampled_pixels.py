# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Pixel offsets of a detector ingested at reduced resolution.

A detector configured via ``Instrument.configure_detector_downsampling`` is grouped
on a coarse grid: the preprocessor maps the event id ``first_id + slow * side +
fast`` of the full-resolution panel to ``(slow // block) * resolution + fast //
block``. Orientation tests need the position of each coarse pixel, which is the
mean of the full-resolution pixels mapped onto it.
"""

import h5py
import numpy as np
import scipp as sc

from ess.livedata.config.instrument import instrument_registry
from ess.livedata.config.instruments import get_config
from ess.livedata.preprocessors.detector_data import get_nexus_geometry_filename


def downsampled_pixel_offsets(instrument: str, source_name: str) -> sc.DataArray:
    """Mean x and y pixel offset of each pixel of the coarse grid.

    Assumes the full-resolution panel in the geometry file streams at its full
    size, and that its transformation chain does not rotate, so the offsets
    point along the lab axes.

    Returns
    -------
    :
        Data array shaped like the coarse grid, with the grid as the
        ``detector_number`` coord and the mean offsets as ``x`` and ``y`` coords.
    """
    get_config(instrument)  # Registers the instrument
    registered = instrument_registry[instrument]
    # Resolves the grid against the geometry file, as the services do.
    registered.load_factories()
    downsampling = registered.get_downsampling(source_name)
    with h5py.File(get_nexus_geometry_filename(instrument)) as f:
        group = f[f'entry/instrument/{source_name}']
        detector_number = group['detector_number'][()]
        # Each offset is 1-D along the detector_number axis its ``axis`` attribute
        # names, counting from 1.
        offsets = {}
        for axis in 'xy':
            dataset = group[f'{axis}_pixel_offset']
            shape = [1] * detector_number.ndim
            shape[int(dataset.attrs['axis']) - 1] = -1
            offsets[axis] = np.broadcast_to(
                dataset[()].reshape(shape), detector_number.shape
            )
    side = detector_number.shape[0]
    resolution = downsampling.resolution
    block = side // resolution
    slow, fast = np.divmod(detector_number.ravel() - downsampling.first_id, side)
    coarse = (slow // block) * resolution + fast // block
    counts = np.bincount(coarse, minlength=resolution**2)
    grid = downsampling.grid
    coords = {
        axis: sc.array(
            dims=grid.dims,
            values=(
                np.bincount(coarse, weights=offset.ravel(), minlength=counts.size)
                / counts
            )[grid.values],
            unit='m',
        )
        for axis, offset in offsets.items()
    }
    return sc.DataArray(
        sc.ones(sizes=grid.sizes), coords={'detector_number': grid, **coords}
    )
