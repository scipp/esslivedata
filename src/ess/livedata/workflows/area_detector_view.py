# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Area detector view for dense image data.

This module provides view classes for area detector data (ad00 schema).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import scipp as sc
from ess.reduce.live import raw

from ess.livedata.core.timestamp import Timestamp

from .workflow_factory import Workflow


def fold_image(da: sc.DataArray, source_name: str) -> sc.DataArray:
    """Fold a camera frame for downsampling to 512x512.

    Used with ``reduction_dim=['y_bin', 'x_bin']`` to merge each block of camera
    pixels into one output pixel. Frame sides must be multiples of 512. This is
    the only option for an area detector, which streams whole frames: there are
    no event ids to coarsen, so the full-resolution image must be built and then
    reduced. Event detectors should instead be ingested at reduced resolution
    (``Instrument.configure_detector_downsampling``), which is far cheaper.

    Frames are row-major, so the first (slow) dimension is ``y``.
    """
    da = da.rename_dims({'dim_0': 'y', 'dim_1': 'x'})
    da = da.fold(dim='y', sizes={'y': 512, 'y_bin': -1})
    return da.fold(dim='x', sizes={'x': 512, 'x_bin': -1})


class AreaDetectorView(Workflow):
    """
    Workflow for area detector image visualization.

    Accumulates image data and provides cumulative and delta (current) outputs.
    Frames are summed in double precision and published in single precision, which
    halves the message size and, unlike 32-bit integers, cannot wrap around in a
    long accumulation.
    Optionally applies a transform via LogicalView (e.g., for downsampling).

    Parameters
    ----------
    logical_view:
        LogicalView instance for transforming images. Use identity for no transform.
    """

    def __init__(self, logical_view: raw.LogicalView) -> None:
        self._logical_view = logical_view
        self._cumulative: sc.DataArray | None = None
        self._previous: sc.DataArray | None = None
        self._current_start_time: Timestamp | None = None
        self._current_end_time: Timestamp | None = None

    def accumulate(
        self, data: dict[str, Any], *, start_time: Timestamp, end_time: Timestamp
    ) -> None:
        """
        Add data to the accumulator.

        Parameters
        ----------
        data:
            Data to be added. Expected to contain exactly one area detector image.
        start_time:
            Start time of the data window in nanoseconds since epoch.
        end_time:
            End time of the data window in nanoseconds since epoch.
        """
        if len(data) != 1:
            raise ValueError("AreaDetectorView expects exactly one detector data item.")

        image = next(iter(data.values()))
        transformed = self._logical_view(image).astype('float64')
        if self._cumulative is None:
            self._cumulative = transformed
        else:
            try:
                self._cumulative += transformed
            except (RuntimeError, TypeError):
                # Incompatible image structure (e.g. shape or coordinate change
                # from an upstream reconfiguration). ``+=`` validates this in
                # fused C++ and raises rather than accumulate onto stale data.
                # Restart the accumulation and the delta baseline so the view
                # recovers instead of erroring on every subsequent batch.
                self._cumulative = transformed
                self._previous = None
                self._current_start_time = None

        # Track time range of data since last finalize.
        if self._current_start_time is None:
            self._current_start_time = start_time
        self._current_end_time = end_time

    def finalize(self) -> dict[str, sc.DataArray]:
        """
        Finalize accumulated data and return results.

        Returns
        -------
        :
            Dictionary with 'cumulative' (total so far) and 'current' (delta since
            last finalize) entries.
        """
        if self._current_start_time is None:
            raise RuntimeError(
                "finalize called without any detector data accumulated via accumulate"
            )

        cumulative = self._cumulative.copy()
        current = cumulative
        if self._previous is not None:
            current = current - self._previous
        self._previous = cumulative

        # 'current' covers only the window since the last finalize, so it carries
        # its own bounds instead of the job-level ones Job._add_time_coords would
        # otherwise stamp. 'cumulative' has no time coords and gets those.
        current = current.assign_coords(
            start_time=self._current_start_time.to_scipp(),
            time=self._current_end_time.to_scipp(),
        )
        self._current_start_time = None
        self._current_end_time = None

        return {
            'cumulative': cumulative.astype('float32'),
            'current': current.astype('float32'),
        }

    def clear(self) -> None:
        """Clear all accumulated state."""
        self._cumulative = None
        self._previous = None
        self._current_start_time = None
        self._current_end_time = None

    @staticmethod
    def view_factory(
        *,
        transform: Callable[[sc.DataArray, str], sc.DataArray] | None = None,
        reduction_dim: str | list[str] | None = None,
    ) -> Callable[[str], AreaDetectorView]:
        """
        Create a factory function for area detector views.

        Parameters
        ----------
        transform:
            Callable that transforms input data (e.g., fold or slice operations).
            Signature ``(da: DataArray, source_name: str) -> DataArray``, matching
            :meth:`Instrument.add_logical_view` so a single instrument transform
            can serve both registration paths. ``source_name`` is bound by the
            returned factory; ``LogicalView`` calls the result with the data alone.
            If None, identity transform is used.
        reduction_dim:
            Dimension(s) to sum over after applying transform. Enables downsampling.

        Returns
        -------
        :
            Factory function that takes source_name and returns an AreaDetectorView.
        """

        def factory(source_name: str) -> AreaDetectorView:
            bound = (
                (lambda da: da)
                if transform is None
                else partial(transform, source_name=source_name)
            )
            logical_view = raw.LogicalView(transform=bound, reduction_dim=reduction_dim)
            return AreaDetectorView(logical_view)

        return factory
