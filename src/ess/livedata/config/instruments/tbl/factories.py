# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
TBL workflow workflow factory implementations.
"""

from ess.livedata.config import Instrument

from . import specs


def setup_factories(instrument: Instrument) -> None:
    """Initialize TBL-specific factories and workflows."""
    from ess.livedata.workflows.area_detector_view import AreaDetectorView, fold_image

    specs.orca_view_handle.attach_factory()(
        AreaDetectorView.view_factory(
            transform=fold_image, reduction_dim=['y_bin', 'x_bin']
        )
    )
