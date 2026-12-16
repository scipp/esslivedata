# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from __future__ import annotations

import pathlib
import re

import scipp as sc

from ..config.instrument import Instrument
from ..config.source_pulses import SourcePulseTracker
from ..core.message import StreamId, StreamKind
from ..core.preprocessor import Accumulator, JobBasedPreprocessorFactoryBase
from .accumulators import Cumulative, LatestValueAccumulator
from .downsample_pixel_ids import DownsamplePixelIds
from .group_by_pixel import GroupByPixel
from .to_nxevent_data import ToNXevent_data
from .to_nxlog import nxlog_for_stream

_GEOMETRY_RELEASE_URL = (
    'https://github.com/scipp/esslivedata/releases/download/geometry-v0/'
)


def make_detector_event_preprocessor(
    instrument: Instrument,
    name: str,
    *,
    source_pulses: SourcePulseTracker | None = None,
    group_by_pixel: bool,
) -> Accumulator:
    """Build the preprocessor chain for one detector event stream.

    Shared by the detector-data and data-reduction services, which differ in
    what they do with the result but not in how the events reach it.

    Downsampling wraps the grouping rather than replacing it: the ids are
    remapped onto the coarse grid first, so grouping sees only that grid and
    the full-resolution one is never materialized.
    """
    events = ToNXevent_data(source_pulses)
    inner: Accumulator = (
        GroupByPixel(events, instrument.get_detector_number(name))
        if group_by_pixel
        else events
    )
    downsampling = instrument.get_downsampling(name)
    if downsampling is None:
        return inner
    return DownsamplePixelIds(inner, downsampling)


class DetectorPreprocessorFactory(JobBasedPreprocessorFactoryBase):
    """
    Factory for detector data preprocessors.

    Preprocessors are created based on the instrument name in the message key which
    should identify the detector name. Depending on the configured detector views a
    NeXus file with geometry information may be required to setup the view.

    Parameters
    ----------
    instrument:
        The instrument configuration.
    source_pulses:
        The service's source pulse pattern, which event data are rebinned to.
        Without it the source has a pulse on every 14 Hz tick.
    group_by_pixel:
        Whether to group detector events by pixel in the preprocessor.
    """

    def __init__(
        self,
        *,
        instrument: Instrument,
        source_pulses: SourcePulseTracker | None = None,
        group_by_pixel: bool = True,
    ) -> None:
        super().__init__(instrument=instrument)
        self._source_pulses = source_pulses
        self._group_by_pixel = group_by_pixel

    def make_preprocessor(self, key: StreamId) -> Accumulator | None:
        match key.kind:
            case StreamKind.DETECTOR_EVENTS:
                # Skip detectors that are not configured
                if key.name not in self._instrument.detector_names:
                    return None
                return make_detector_event_preprocessor(
                    self._instrument,
                    key.name,
                    source_pulses=self._source_pulses,
                    group_by_pixel=self._group_by_pixel,
                )
            case StreamKind.AREA_DETECTOR:
                return Cumulative(clear_on_get=True)
            case StreamKind.LIVEDATA_ROI | StreamKind.LIVEDATA_CONTEXT:
                return LatestValueAccumulator()
            case StreamKind.LOG | StreamKind.DEVICE:
                return nxlog_for_stream(
                    self._instrument.streams.get(key.name), name=key.name
                )
            case _:
                return None


# Note: Currently no need for a geometry file for NMX since the view is purely logical.
# DetectorPreprocessorFactory will fall back to use the detector_number configured in
# the detector view config.
# Note: There will be multiple files per instrument, valid for different date ranges.
# Files should thus not be replaced by making use of the pooch versioning mechanism.
_registry = {
    'geometry-dream-2025-01-01.nxs': 'md5:91aceb884943c76c0c21400ee74ad9b6',
    'geometry-dream-no-shape-2025-05-01.nxs': 'md5:4471e2490a3dd7f6e3ed4aa0a1e0b47d',
    'geometry-dream-no-shape-2026-06-09.nxs': 'md5:e6ce692b10488789d47a74c805309274',
    'geometry-dream-no-shape-2026-11-25.nxs': 'md5:c9cc45b41beefe1530055da4ade9d23b',
    'geometry-loki-2025-01-01.nxs': 'md5:8d0e103276934a20ba26bb525e53924a',
    'geometry-loki-2025-03-26.nxs': 'md5:279dc8cf7dae1fac030d724bc45a2572',
    'geometry-loki-2026-02-11.nxs': 'md5:0b40ba0ec640f1c497ec02b233f42ec6',
    'geometry-loki-2026-02-23.nxs': 'md5:5110801aa7c7d79a32cb73b9fb71f167',
    'geometry-loki-2026-03-11.nxs': 'md5:fc0dafdea9a3f66b3003a5d5b7e66698',
    'geometry-loki-2026-04-13.nxs': 'md5:5c4a6883cf34cee9836f543f4d70ae5c',
    'geometry-loki-2026-05-08.nxs': 'md5:4edc75ba015e7916dfc23e8d78f9cca6',
    'geometry-loki-2026-11-03.nxs': 'md5:951e4b1f24cfdaaef707ba54fd8bece2',
    'geometry-loki-2026-11-18.nxs': 'md5:5e3914c82a840cf678a6f695764999f9',
    'geometry-bifrost-2025-01-01.nxs': 'md5:ae3caa99dd56de9495b9321eea4e4fef',
    'geometry-bifrost-2026-06-08.nxs': 'md5:31d0aa10243e29a14aac0655454ff205',
    'geometry-bifrost-2026-11-03.nxs': 'md5:eede4aedfc675f3e2f10205280859fae',
    'geometry-bifrost-2026-11-18.nxs': 'md5:38faf57a6834fa59654360f8aaa637fa',
    'geometry-odin-2025-09-25.nxs': 'md5:5615a6203813b4ab84a191f7478ceb3c',
    'geometry-odin-2026-09-04.nxs': 'md5:741f310859d93dc38e1839517aebf639',
    'geometry-odin-2026-11-18.nxs': 'md5:d224ee9459aa5fa1a0d85ee75beffc58',
    'geometry-tbl-2025-12-03.nxs': 'md5:040a70659155eb386245755455ee3e62',
    'geometry-tbl-2026-07-01.nxs': 'md5:81535e5468a6907e47b97c4cb8e1fd3c',
    'geometry-tbl-2026-11-18.nxs': 'md5:255211f4bb64df4c0ba8ee2d00e3c8e0',
    'geometry-tbl-2026-12-02.nxs': 'md5:dd0c17db3ea792ed1b91e9c729827fb2',
    'geometry-estia-2025-12-16.nxs': 'md5:07d33010189a50ee46ee5f649f848ca5',
    'geometry-estia-2026-10-06.nxs': 'md5:8d4278b588fbc40bfa6425231a36af02',
    'geometry-estia-2026-11-18.nxs': 'md5:561c0ca070b6ed097bdbe7bf1878399d',
    'geometry-magic-2026-08-03.nxs': 'md5:d74c943d7b80c81916df2d23eb4d8045',
    'geometry-magic-no-shape-2026-11-25.nxs': 'md5:171d09237455791cd177ca99c99506ff',
}


def _get_data_dir() -> pathlib.Path | None:
    """Return the geometry data directory if LIVEDATA_DATA_DIR is set."""
    import os

    data_dir = os.environ.get('LIVEDATA_DATA_DIR')
    if data_dir is not None:
        return pathlib.Path(data_dir)
    return None


def _fetch_with_pooch(filename: str) -> pathlib.Path:
    """Fetch a geometry file using pooch, downloading if necessary."""
    import pooch

    p = pooch.create(
        path=pooch.os_cache('esslivedata'),
        retry_if_failed=3,
        base_url=_GEOMETRY_RELEASE_URL,
        version='0',
        registry=_registry,
    )
    return pathlib.Path(p.fetch(filename))


def _parse_filename_lut(instrument: str) -> sc.DataArray:
    """
    Returns a scipp DataArray with datetime index and filename values.
    """
    registry = [name for name in _registry if instrument in name]
    if not registry:
        raise ValueError(f'No geometry files found for instrument {instrument}')
    pattern = re.compile(r'(\d{4}-\d{2}-\d{2})')
    dates = [
        pattern.search(entry).group(1) for entry in registry if pattern.search(entry)
    ]
    datetimes = sc.datetimes(dims=['datetime'], values=[*dates, '9999-12-31'], unit='s')
    return sc.DataArray(
        sc.array(dims=['datetime'], values=registry), coords={'datetime': datetimes}
    )


def get_nexus_geometry_filename(
    instrument: str, date: sc.Variable | None = None
) -> pathlib.Path:
    """
    Get the path to a NeXus geometry file based on instrument and date.

    If LIVEDATA_DATA_DIR is set, the file is read directly from that directory.
    Otherwise, the file is fetched (and cached) using pooch.
    """
    dt = (date if date is not None else sc.datetime('now')).to(unit='s')
    try:
        filename = _parse_filename_lut(instrument)['datetime', dt].value
    except IndexError:
        raise ValueError(f'No geometry file found for given date {date}') from None
    data_dir = _get_data_dir()
    if data_dir is not None:
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Geometry file '{filename}' not found in LIVEDATA_DATA_DIR={data_dir}"
            )
        return path
    return _fetch_with_pooch(filename)
