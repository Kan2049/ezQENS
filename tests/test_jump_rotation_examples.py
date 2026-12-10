"""Public import and fit checks for the shipped synthetic examples."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.special import voigt_profile  # type: ignore[import-untyped]

from ezqens.batch import (
    MultiQBranchResult,
    MultiQExecutionStatus,
    MultiQFitOutcome,
    MultiQFitStatus,
)
from ezqens.derived import derive_qens
from ezqens.domain import QBins, ReducedDataFormat, SpectrumRole
from ezqens.fitting import (
    FitResult,
    LorentzianComponent,
    ParameterConfiguration,
    SpectralModelDefinition,
    fit_single_q,
)
from ezqens.io.importers import import_reduced_data
from ezqens.preprocessing import FittingSelection, detect_edge_padding
from ezqens.resolution import PreparedResolution
from ezqens.workflow import (
    add_project_dataset,
    apply_resolution,
    commit_fitting_selection,
    create_project,
    resolve_manual_fit_context,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def analytic_fractions(sites: int, q: float) -> tuple[float, ...]:
    qr = 2 * q
    j = float(np.sin(qr) / qr)
    if sites == 3:
        return (1 + 2 * j) / 3, 2 * (1 - j) / 3
    qr_diagonal = 2**0.5 * qr
    j_diagonal = float(np.sin(qr_diagonal) / qr_diagonal)
    return (
        (1 + 2 * j + j_diagonal) / 4,
        (1 - j_diagonal) / 2,
        (1 - 2 * j + j_diagonal) / 4,
    )


def example_problem(
    sites: int, root: Path = EXAMPLES
) -> tuple[PreparedResolution, FittingSelection]:
    project = create_project("Synthetic jump rotation")
    sample_data = import_reduced_data(
        root / f"c{sites}" / "sample.dat", role=SpectrumRole.SAMPLE
    )
    resolution_data = import_reduced_data(
        root / f"c{sites}" / "resolution.dat", role=SpectrumRole.RESOLUTION
    )
    for data in (sample_data, resolution_data):
        assert data.source_layout is ReducedDataFormat.DAVE_GROUP_BLOCKS
        assert data.energy_unit == "meV"
        assert data.intensity_unit == data.uncertainty_unit == "arbitrary units"
        assert not data.diagnostics
        assert len(data.spectra) == 20
        assert data.q_bins is not None
        np.testing.assert_array_equal(data.q_bins.q_values, np.arange(1, 21) / 5)
        for spectrum in data.spectra:
            np.testing.assert_array_equal(spectrum.energy, np.arange(-500, 501) / 50)
            assert np.all(np.isfinite(spectrum.uncertainty))
            assert np.all(spectrum.uncertainty >= 1.0)
    project, sample = add_project_dataset(project, sample_data)
    project, resolution = add_project_dataset(project, resolution_data)
    selection = FittingSelection.uniform(
        sample_data, detect_edge_padding(sample_data), lower_energy=-10, upper_energy=10
    )
    project = commit_fitting_selection(project, sample, selection)
    project = apply_resolution(project, sample, resolution)
    resolved = resolve_manual_fit_context(project, sample, 0)
    assert resolved.context is not None, resolved.diagnostics
    return resolved.context.prepared_resolution, selection


def example_fit(
    sites: int,
    prepared: PreparedResolution,
    selection: FittingSelection,
    group: int,
    *,
    fixed_widths: bool = False,
) -> FitResult:
    signal = float(np.sum(selection.dataset.spectra[group].intensity)) * 0.02
    width_seeds = (1.0, 2.0) if sites == 4 else (1.0,)
    model = SpectralModelDefinition(
        energy_shift=ParameterConfiguration(0.0, -0.1, 0.1),
        elastic_area=ParameterConfiguration(signal / 3, 0.0),
        lorentzians=tuple(
            LorentzianComponent(
                area=ParameterConfiguration(signal / 3, 0.0),
                fwhm=ParameterConfiguration(width, 1e-8, free=not fixed_widths),
            )
            for width in width_seeds
        ),
    )
    return fit_single_q(prepared, selection, group, model)


def example_eisf(fit: FitResult) -> tuple[float, float]:
    # Branch derivation needs original Q indices, even for one successful point.
    binding = fit.context_binding
    assert binding is not None
    q_bins = binding.selection.dataset.q_bins
    assert isinstance(q_bins, QBins)
    index = binding.group_index
    branch = MultiQBranchResult(
        anchor_group_index=index,
        status=MultiQExecutionStatus.COMPLETED,
        outcomes=tuple(
            MultiQFitOutcome(i, MultiQFitStatus.SUCCESS, fit_result=fit)
            if i == index
            else MultiQFitOutcome(i, MultiQFitStatus.EXCLUDED)
            for i in range(q_bins.group_count)
        ),
    )
    eisf = derive_qens(branch, q_bins).point(index).eisf
    assert (
        eisf is not None and eisf.value is not None and eisf.standard_error is not None
    )
    return eisf.value, eisf.standard_error


@pytest.mark.parametrize("sites", [3, 4])
def test_jump_rotation_example_import_associate_and_recover(sites: int) -> None:
    prepared, selection = example_problem(sites)
    for index in (9, 18):
        fit = example_fit(sites, prepared, selection, index)
        assert fit.diagnostics.optimizer_success
        for number in range(1, sites - 1):
            estimate = fit.parameter(f"lorentzian_{number}_fwhm")
            assert estimate.standard_error is not None
            assert abs(estimate.value - number) <= 2 * estimate.standard_error
        eisf, uncertainty = example_eisf(fit)
        q = (index + 1) / 5
        expected = analytic_fractions(sites, q)[0]
        assert abs(eisf - expected) <= 2 * uncertainty


@pytest.mark.parametrize("sites", [3, 4])
def test_jump_rotation_uncertainty_uses_expected_poisson_counts(sites: int) -> None:
    prepared, selection = example_problem(sites, EXAMPLES)
    sample_data = selection.dataset
    resolution_data = prepared.resolution_dataset
    energy = sample_data.spectra[0].energy
    gaussian_sigma = 0.1 / (8 * np.log(2)) ** 0.5
    gaussian = np.exp(-0.5 * (energy / gaussian_sigma) ** 2) / (
        gaussian_sigma * np.sqrt(2 * np.pi)
    )
    profiles = (
        gaussian,
        *(voigt_profile(energy, gaussian_sigma, w / 2) for w in (1, 2)),
    )
    assert sample_data.q_bins is not None
    for data, total_counts in (
        (sample_data, 375_000),
        (resolution_data, 3_750_000),
    ):
        for spectrum, q in zip(data.spectra, sample_data.q_bins.q_values, strict=True):
            profile = (
                np.sum(
                    [
                        f * p
                        for f, p in zip(
                            analytic_fractions(sites, q),
                            profiles[: sites - 1],
                            strict=True,
                        )
                    ],
                    axis=0,
                )
                if data.role is SpectrumRole.SAMPLE
                else gaussian
            )
            expected_counts = total_counts * profile / profile.sum()
            np.testing.assert_allclose(
                spectrum.uncertainty,
                np.sqrt(np.maximum(expected_counts, 1.0)),
                rtol=1e-13,
                atol=0,
            )
            assert np.any(
                spectrum.uncertainty != np.sqrt(np.maximum(spectrum.intensity, 1.0))
            )


@pytest.mark.parametrize("sites", [3, 4])
def test_expected_table_matches_analytic_barnes_weights(sites: int) -> None:
    with (EXAMPLES / f"c{sites}" / "expected.tsv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert len(rows) == 20
    for index, row in enumerate(rows, 1):
        q = index / 5
        assert float(row["Q (1/angstrom)"]) == q
        assert float(row["Q lower (1/angstrom)"]) == (2 * index - 1) / 10
        assert float(row["Q upper (1/angstrom)"]) == (2 * index + 1) / 10
        eisf, narrow, *broad = analytic_fractions(sites, q)
        assert float(row["EISF"]) == pytest.approx(eisf, abs=1e-15)
        assert float(row["L1 FWHM (meV)"]) == 1
        assert float(row["L1 weight"]) == pytest.approx(narrow, abs=1e-15)
        if sites == 4:
            assert float(row["L2 FWHM (meV)"]) == 2
            assert float(row["L2 weight"]) == pytest.approx(broad[0], abs=1e-15)
