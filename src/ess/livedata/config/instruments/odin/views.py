# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
ODIN logical detector view transform functions.

These transforms are registered with the instrument via instrument.add_logical_view()
in specs.py.
"""

import scipp as sc

#: The downsampled grid inherits its dim names from ``detector_number`` in the
#: geometry artifact. Where the artifact loads as NXdetector, scippnexus names
#: the dims after the pixel offsets' ``axis`` attributes. Artifacts that do not
#: load as NXdetector, and the grid built without a geometry file, have
#: positional names.
_IMAGE_DIMS = {
    'x_pixel_offset': 'x',
    'y_pixel_offset': 'y',
    'dim_0': 'x',
    'dim_1': 'y',
}


def name_image_dims(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Name the detector image dimensions, without reshaping.

    The Timepix3 panel is ingested at reduced resolution via
    ``Instrument.configure_detector_downsampling``: event ids are remapped onto
    the coarser grid in the preprocessor, before pixel grouping, so the
    full-resolution grid is never materialized. The array already has the target
    shape here, so there is nothing left to fold or reduce.

    The downsampled grid has dims ``(y_pixel_offset, x_pixel_offset)``, or
    ``(dim_1, dim_0)`` depending on the geometry artifact (see ``_IMAGE_DIMS``),
    so the image is ``(y, x)``: ``y`` is NeXus y and runs up, ``x`` is NeXus x
    and runs right. NeXus x points left when looking downstream, so the panel is
    shown looking upstream, into the beam.

    The view is deliberately not reversed (no ``reverse`` in ``specs.py``) until
    the ODIN team confirms the orientation they want. Other instruments number
    pixels starting at (+x, +y), so a tool that draws pixel 0 at the top left
    shows them as seen from the sample. The ODIN geometry starts at (-x, -y)
    instead (pixel 1 at x = y = -7 mm, id increasing fastest along x), which in
    such a tool gives the view from the sample rotated by 180 degrees. Possible
    explanations are generic ``linspace(-w/2, w/2)`` placeholder offsets, a
    camera mounted rotated about the beam, or optics that flip the image; the
    geometry file cannot tell these apart.
    """
    return da.rename_dims(
        {old: new for old, new in _IMAGE_DIMS.items() if old in da.dims}
    )
