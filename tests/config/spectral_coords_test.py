# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from typing import Annotated, ClassVar

import pydantic
import pytest
import scipp as sc

from ess.livedata.config.spectral_coords import (
    SpectralAxis,
    spectral_output_name,
    with_wavelength_twins,
)
from ess.livedata.config.workflow_spec import (
    OutputView,
    Temporality,
    WindowOutput,
    WorkflowOutputsBase,
)


def _histogram() -> sc.DataArray:
    return sc.DataArray(sc.zeros(dims=['time_of_arrival'], shape=[0]))


class _Outputs(WorkflowOutputsBase):
    output_views: ClassVar[tuple[OutputView, ...]] = (
        OutputView(name='hist', title='Histogram', fields=('counts_in_toa_range',)),
        OutputView(name='rate', title='Rate', fields=('rate',)),
    )

    counts_in_toa_range: Annotated[WindowOutput, SpectralAxis.toa] = pydantic.Field(
        title='Counts', default_factory=_histogram
    )
    rate: WindowOutput = pydantic.Field(title='Rate', default_factory=_histogram)


class TestSpectralOutputName:
    def test_renames_a_spectral_field_along_wavelength(self) -> None:
        name = spectral_output_name(
            _Outputs, 'counts_in_toa_range', SpectralAxis.wavelength
        )
        assert name == 'counts_in_wavelength_range'

    def test_keeps_a_field_without_spectral_axis(self) -> None:
        assert spectral_output_name(_Outputs, 'rate', SpectralAxis.wavelength) == (
            'rate'
        )

    def test_keeps_every_name_along_toa(self) -> None:
        for name in _Outputs.model_fields:
            assert spectral_output_name(_Outputs, name, SpectralAxis.toa) == name


class TestWithWavelengthTwins:
    def test_adds_a_twin_of_spectral_fields_only(self) -> None:
        twinned = with_wavelength_twins(_Outputs)

        assert set(twinned.model_fields) == {
            'counts_in_toa_range',
            'counts_in_wavelength_range',
            'rate',
        }
        assert twinned.spectral_axis('counts_in_wavelength_range') == (
            SpectralAxis.wavelength
        )
        assert twinned.temporality('counts_in_wavelength_range') == Temporality.window

    def test_views_list_the_twin_after_its_field(self) -> None:
        views = {v.name: v.fields for v in with_wavelength_twins(_Outputs).output_views}

        assert views == {
            'hist': ('counts_in_toa_range', 'counts_in_wavelength_range'),
            'rate': ('rate',),
        }

    def test_generated_class_has_a_name_of_its_own(self) -> None:
        assert with_wavelength_twins(_Outputs).__name__ == '_OutputsWithWavelength'

    def test_outputs_without_views_raise(self) -> None:
        class NoViews(WorkflowOutputsBase):
            counts: Annotated[WindowOutput, SpectralAxis.toa] = pydantic.Field(
                default_factory=_histogram
            )

        with pytest.raises(ValueError, match='declares no output_views'):
            with_wavelength_twins(NoViews)
