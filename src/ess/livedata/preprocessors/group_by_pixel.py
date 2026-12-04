# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

import scipp as sc

from ..core.preprocessor import Accumulator
from ..core.timestamp import Timestamp

# Importing the patch also applies it to essreduce, making grouping idempotent for
# pre-grouped data. See its module docstring for rationale.
from ._patch_group_event_data import group_event_data
from .to_nxevent_data import DetectorEvents, MonitorEvents, ToNXevent_data


class GroupByPixel[Events: (DetectorEvents, MonitorEvents)](
    Accumulator[Events, sc.DataArray]
):
    """Accumulator that groups events by detector pixel.

    Wraps a ``ToNXevent_data`` accumulator and applies ``group_event_data``
    in ``get()``, producing events binned by ``detector_number``. Scalar coords,
    such as the source pulse pattern, are kept.

    This allows pixel grouping to happen once in the preprocessor rather than
    independently in every downstream workflow that consumes the same source.

    The grouping order is shared by every workflow on the source, and those
    that read geometry (geometric projections, wavelength views, reductions)
    attach pixel positions by array position, in the geometry file's order.
    ``detector_number`` must therefore be in that order; the idempotent
    ``group_event_data`` patch raises otherwise. Views that want a different
    order reorder after grouping (see ``reverse`` in
    ``Instrument.add_logical_view``). Grouping by a permuted order would also
    cost more: about 2x for 0.5M pixels and 10x for 12M pixels.

    Parameters
    ----------
    inner:
        The underlying event accumulator.
    detector_number:
        Detector pixel numbers used for grouping.
    """

    def __init__(self, inner: ToNXevent_data, detector_number: sc.Variable) -> None:
        self._inner = inner
        # Always use flat 1D detector_number for grouping. The downstream
        # workflow's assemble_detector_data will fold to the correct
        # multi-dimensional shape using EmptyDetector's detector_number.
        self._detector_number = detector_number.flatten(to='detector_number')

    def add(self, timestamp: Timestamp, data: Events) -> bool:
        return self._inner.add(timestamp, data)

    def get(self) -> sc.DataArray:
        ungrouped = self._inner.get()
        # group_event_data re-bins, producing an independent copy.
        # Release the inner buffer immediately since ungrouped is consumed here.
        self._inner.release_buffers()
        return group_event_data(
            event_data=ungrouped,
            detector_number=self._detector_number,
        )

    def clear(self) -> None:
        self._inner.clear()
