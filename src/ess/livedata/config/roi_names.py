# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
"""
ROI stream naming and configuration.

This module provides centralized naming conventions for ROI-related streams
and outputs, ensuring consistency between backend preprocessors and frontend components.
"""

from dataclasses import dataclass
from typing import Literal

from .models import PolygonROI, RectangleROI
from .workflow_spec import WorkflowId

ROIGeometryType = Literal["rectangle", "polygon"]

DETECTOR_PIXELS_COORD = "detector_pixels"
"""Coord on per-ROI detector-view outputs: number of detector pixels in each ROI.

Dims ``(roi,)``, float64. Dividing an ROI output by it gives counts per detector
pixel. Carried by views that do not carry :data:`DETECTOR_AREA_COORD`.
"""

DETECTOR_AREA_COORD = "detector_area"
"""Coord on per-ROI detector-view outputs: total area of the detector pixels in
each ROI.

Dims ``(roi,)``, float64, in mm². Dividing an ROI output by it gives counts per
unit area. Carried in place of :data:`DETECTOR_PIXELS_COORD` by logical views of
detectors with a configured pixel size
(:meth:`~ess.livedata.config.instrument.Instrument.configure_pixel_size`).
"""


def roi_stream_name(
    workflow_id: WorkflowId, source_name: str, readback_key: str
) -> str:
    """Wire name of the ROI request stream feeding one detector view.

    The name is the stable identity of the view the ROI applies to — the same
    ``(workflow_id, source_name)`` pair that keys its outputs
    (:class:`~ess.livedata.config.workflow_spec.DataKey`) — and deliberately
    carries no ``job_number``, so an ROI selection is a property of the view
    rather than of the job generation computing it (ADR 0003, amendment
    2026-08-31; consequences on
    :func:`~ess.livedata.workflows.detector_view.bind_roi_requests`).

    Both sides of the wire name streams through here: the backend binds it as
    a context input of the view's jobs (``bind_roi_requests``) and the
    dashboard addresses its publishes with it (``ROIPublisher.publish``).

    Parameters
    ----------
    workflow_id:
        The workflow the ROI applies to.
    source_name:
        The source within that workflow.
    readback_key:
        The geometry's stream key, see :attr:`ROIGeometry.readback_key`.

    Returns
    -------
    :
        The ROI request stream name.
    """
    return f"{workflow_id}/{source_name}/{readback_key}"


@dataclass(frozen=True)
class ROIGeometry:
    """
    Configuration for a specific ROI geometry type.

    Parameters
    ----------
    geometry_type:
        The type of ROI geometry (e.g., "rectangle", "polygon").
    num_rois:
        Number of ROIs of this geometry type.
    index_offset:
        Starting index for ROIs of this type in the global numbering scheme.
    """

    geometry_type: ROIGeometryType
    num_rois: int
    index_offset: int = 0

    @property
    def readback_key(self) -> str:
        """Readback stream key for this geometry."""
        return f"roi_{self.geometry_type}"

    @property
    def index_range(self) -> range:
        """Range of ROI indices for this geometry."""
        return range(self.index_offset, self.index_offset + self.num_rois)

    @property
    def roi_class(self) -> type[RectangleROI] | type[PolygonROI]:
        """ROI model class for this geometry type."""
        if self.geometry_type == "rectangle":
            return RectangleROI
        elif self.geometry_type == "polygon":
            return PolygonROI
        raise ValueError(f"Unknown geometry type: {self.geometry_type}")


class ROIStreamMapper:
    """
    Manages ROI stream naming across multiple geometry types.

    Supports multiple ROI geometry streams (rectangle, polygon, etc.)
    with index offsets for unified histogram numbering.

    Parameters
    ----------
    geometries:
        List of ROI geometry configurations.
    """

    def __init__(self, geometries: list[ROIGeometry]):
        self._geometries = geometries
        self._total_rois = sum(g.num_rois for g in geometries)

    @property
    def geometries(self) -> list[ROIGeometry]:
        """All configured ROI geometries."""
        return self._geometries

    @property
    def total_rois(self) -> int:
        """Total number of ROIs across all geometries."""
        return self._total_rois

    @property
    def readback_keys(self) -> list[str]:
        """All readback stream keys."""
        return [g.readback_key for g in self._geometries]

    def geometry_for_index(self, index: int) -> ROIGeometry | None:
        """
        Find which geometry owns a given ROI index.

        Parameters
        ----------
        index:
            ROI index to look up.

        Returns
        -------
        :
            The geometry that owns this index, or None if out of range.
        """
        for geom in self._geometries:
            if index in geom.index_range:
                return geom
        return None

    def geometry_for_type(self, geometry_type: ROIGeometryType) -> ROIGeometry | None:
        """
        Find geometry configuration by type.

        Parameters
        ----------
        geometry_type:
            The geometry type to look up ('rectangle' or 'polygon').

        Returns
        -------
        :
            The geometry configuration, or None if not found.
        """
        for geom in self._geometries:
            if geom.geometry_type == geometry_type:
                return geom
        return None


# Default ROI configuration - single source of truth
DEFAULT_ROI_GEOMETRIES = [
    ROIGeometry(geometry_type="rectangle", num_rois=4, index_offset=0),
    ROIGeometry(geometry_type="polygon", num_rois=4, index_offset=4),
]


def get_roi_mapper(instrument: str | None = None) -> ROIStreamMapper:
    """
    Get the ROI stream mapper configuration.

    This is the single source of truth for ROI configuration
    shared between backend preprocessors and frontend factories.

    Parameters
    ----------
    instrument:
        Instrument name. Currently unused, but provided for future
        instrument-specific configurations.

    Returns
    -------
    :
        Configured ROI stream mapper.
    """
    # For now, all instruments use the default configuration
    # Future: could load instrument-specific configuration
    return ROIStreamMapper(DEFAULT_ROI_GEOMETRIES)


def _get_default_geometry(geometry_type: ROIGeometryType) -> ROIGeometry:
    """Get the default geometry configuration for a type."""
    for geom in DEFAULT_ROI_GEOMETRIES:
        if geom.geometry_type == geometry_type:
            return geom
    raise ValueError(f"Unknown geometry type: {geometry_type}")


def get_default_index_offset(geometry_type: ROIGeometryType) -> int:
    """
    Get the default index offset for a geometry type.

    Parameters
    ----------
    geometry_type:
        The geometry type ('rectangle' or 'polygon').

    Returns
    -------
    :
        The default index offset for this geometry type.

    Raises
    ------
    ValueError:
        If the geometry type is not found in default configuration.
    """
    return _get_default_geometry(geometry_type).index_offset


def get_default_num_rois(geometry_type: ROIGeometryType) -> int:
    """
    Get the default number of ROIs for a geometry type.

    Parameters
    ----------
    geometry_type:
        The geometry type ('rectangle' or 'polygon').

    Returns
    -------
    :
        The default number of ROIs for this geometry type.

    Raises
    ------
    ValueError:
        If the geometry type is not found in default configuration.
    """
    return _get_default_geometry(geometry_type).num_rois
