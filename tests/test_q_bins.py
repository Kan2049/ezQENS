"""Behavior tests for dataset-level Q bins and DAVE parameters."""

import math
from pathlib import Path

import numpy as np
import pytest

from ezqens.domain import (
    ImportValidationError,
    QBins,
    ReducedDataset,
    Spectrum,
    SpectrumRole,
    fixed_width_q_bins,
    uniform_q_bins,
)
from ezqens.io import parse_dave_q_bins

FIXTURES = Path(__file__).parent / "fixtures" / "q_bins"


def test_dave_q_bins_accept_utf8_bom(tmp_path: Path) -> None:
    source = tmp_path / "QbinParameters"
    source.write_text("0\n1\n10\n0.1\n", encoding="utf-8-sig")
    assert parse_dave_q_bins(source).reported_group_count == 10


@pytest.mark.parametrize("invalid_encoding", [False, True])
def test_dave_q_bin_read_failures_are_structured(
    tmp_path: Path, invalid_encoding: bool
) -> None:
    source = tmp_path / "QbinParameters"
    if invalid_encoding:
        source.write_bytes(b"private input\xff")
    with pytest.raises(ImportValidationError) as raised:
        parse_dave_q_bins(source)
    diagnostic = raised.value.diagnostics[0]
    assert diagnostic.code == "source_read_failed"
    assert "private input" not in diagnostic.message


def make_dataset(group_count: int = 2) -> ReducedDataset:
    spectra = tuple(
        Spectrum(
            role=SpectrumRole.SAMPLE,
            group_index=index,
            group_label=f"group-{index}",
            energy=np.array([-1.0, 0.0, 1.0]),
            intensity=np.array([1.0, 2.0, 1.0]),
            uncertainty=np.array([0.1, 0.1, 0.1]),
            energy_unit="meV",
            intensity_unit="counts",
            uncertainty_unit="counts",
        )
        for index in range(group_count)
    )
    return ReducedDataset(role=SpectrumRole.SAMPLE, spectra=spectra)


def test_nonuniform_edges_are_accepted_and_midpoints_are_derived() -> None:
    q_bins = QBins.from_edges([0.2, 0.5, 1.1, 2.0])

    np.testing.assert_array_equal(q_bins.edges, [0.2, 0.5, 1.1, 2.0])
    np.testing.assert_allclose(q_bins.q_values, [0.35, 0.8, 1.55])
    assert q_bins.group_count == 3
    assert q_bins.unit == "Å^-1"


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ([0.2], "at least two"),
        ([0.2, np.nan], "finite"),
        ([0.2, np.inf], "finite"),
        ([0.2, 0.2, 0.5], "strictly increasing"),
        ([0.5, 0.2], "strictly increasing"),
    ],
)
def test_invalid_edges_fail_clearly(edges: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        QBins.from_edges(edges)


def test_direct_edge_and_representative_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="one more"):
        QBins(q_values=np.array([0.4, 0.8]), edges=np.array([0.2, 0.6]))


def test_uniform_edges_use_outer_boundaries_and_authoritative_group_count() -> None:
    q_bins = uniform_q_bins(
        lower_q_edge=0.4,
        upper_q_edge=2.5,
        group_count=14,
    )

    assert q_bins.edges is not None
    assert q_bins.edges.size == 15
    assert q_bins.edges[0] == 0.4
    assert q_bins.edges[-1] == 2.5
    np.testing.assert_allclose(np.diff(q_bins.edges), 0.15)
    assert q_bins.q_values[0] == pytest.approx(0.475)
    assert q_bins.q_values[0] != q_bins.edges[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower_q_edge": np.nan, "upper_q_edge": 2.0, "group_count": 2},
        {"lower_q_edge": 2.0, "upper_q_edge": 1.0, "group_count": 2},
        {"lower_q_edge": 0.0, "upper_q_edge": 1.0, "group_count": 0},
        {"lower_q_edge": 0.0, "upper_q_edge": 1.0, "group_count": 2.5},
    ],
)
def test_uniform_q_bin_definition_is_validated(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        uniform_q_bins(**kwargs)  # type: ignore[arg-type]


def test_fixed_width_bins_leave_incomplete_upper_remainder_uncovered() -> None:
    upper_limit = 1.0

    q_bins = fixed_width_q_bins(
        lower_q_edge=0.0,
        upper_q_limit=upper_limit,
        step=0.3,
    )

    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, [0.0, 0.3, 0.6, 0.9])
    assert q_bins.edges[-1] < upper_limit


def test_fixed_width_bins_keep_floating_point_exact_final_bin() -> None:
    q_bins = fixed_width_q_bins(
        lower_q_edge=0.0,
        upper_q_limit=1.0,
        step=0.1,
    )

    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, 0.1 * np.arange(11))
    assert q_bins.edges[-1] == pytest.approx(1.0)


def test_fixed_width_bins_keep_nonterminating_generated_exact_span() -> None:
    lower = 0.1
    step = 0.1
    upper_limit = lower + 3 * step

    q_bins = fixed_width_q_bins(
        lower_q_edge=lower,
        upper_q_limit=upper_limit,
        step=step,
    )

    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, lower + step * np.arange(4))
    assert q_bins.group_count == 3


def test_fixed_width_bins_support_nonzero_lower_edge() -> None:
    q_bins = fixed_width_q_bins(
        lower_q_edge=1.0,
        upper_q_limit=4.6,
        step=0.25,
    )

    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, 1.0 + 0.25 * np.arange(15))
    assert q_bins.edges[-1] == 4.5


def test_fixed_width_bins_reject_materially_nonuniform_float_grid() -> None:
    with pytest.raises(ValueError, match="uniform float64 Q-bin grid"):
        fixed_width_q_bins(
            lower_q_edge=1.0e16,
            upper_q_limit=1.0e16 + 12.0,
            step=3.0,
        )


def test_fixed_width_bins_accept_representable_large_coordinate_grid() -> None:
    lower = 1.0e16

    q_bins = fixed_width_q_bins(
        lower_q_edge=lower,
        upper_q_limit=lower + 16.0,
        step=4.0,
    )

    assert q_bins.edges is not None
    np.testing.assert_array_equal(q_bins.edges, lower + 4.0 * np.arange(5))
    np.testing.assert_array_equal(np.diff(q_bins.edges), np.full(4, 4.0))


def test_fixed_width_bins_reject_nonfinite_computed_span() -> None:
    with pytest.raises(ValueError, match="span must be finite"):
        fixed_width_q_bins(
            lower_q_edge=-1.0e308,
            upper_q_limit=1.0e308,
            step=1.0,
        )


def test_fixed_width_bins_reject_nonfinite_computed_quotient() -> None:
    smallest_positive = float(np.nextafter(0.0, 1.0))

    with pytest.raises(ValueError, match="count must be finite"):
        fixed_width_q_bins(
            lower_q_edge=0.0,
            upper_q_limit=1.0,
            step=smallest_positive,
        )


def test_fixed_width_bins_reject_unrepresentable_finite_count() -> None:
    with pytest.raises(ValueError, match="count is not representable"):
        fixed_width_q_bins(
            lower_q_edge=0.0,
            upper_q_limit=1.0e16,
            step=1.0,
        )


@pytest.mark.parametrize("step", [math.nan, math.inf, -math.inf, 0.0, -0.1, True])
def test_fixed_width_step_must_be_finite_and_positive(step: float) -> None:
    with pytest.raises(ValueError, match="step|finite numbers"):
        fixed_width_q_bins(
            lower_q_edge=0.0,
            upper_q_limit=1.0,
            step=step,
        )


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (math.nan, 1.0),
        (0.0, math.inf),
        (0.0, 0.0),
        (1.0, 0.0),
        (True, 1.0),
    ],
)
def test_fixed_width_limits_must_be_finite_and_ordered(
    lower: float,
    upper: float,
) -> None:
    with pytest.raises(ValueError, match="finite|less than"):
        fixed_width_q_bins(
            lower_q_edge=lower,
            upper_q_limit=upper,
            step=0.1,
        )


def test_fixed_width_range_must_contain_a_complete_bin() -> None:
    with pytest.raises(ValueError, match="one complete bin"):
        fixed_width_q_bins(
            lower_q_edge=0.0,
            upper_q_limit=0.2,
            step=0.3,
        )


def test_explicit_q_values_preserve_nonlinear_order_without_edges() -> None:
    supplied = [0.8, 0.3, 0.3, 1.7]

    q_bins = QBins.from_q_values(supplied)

    np.testing.assert_array_equal(q_bins.q_values, supplied)
    assert q_bins.edges is None


def test_one_representative_q_value_and_step_propose_two_centered_edges() -> None:
    q_bins = QBins.from_q_values_and_uniform_step([0.75], 0.2)

    np.testing.assert_array_equal(q_bins.q_values, [0.75])
    assert q_bins.group_count == 1
    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, [0.65, 0.85])
    assert q_bins.edges.size == q_bins.group_count + 1


def test_uniform_representative_values_and_step_preserve_supplied_values() -> None:
    supplied = np.array([0.45, 0.60, 0.75, 0.90], dtype=np.float64)

    q_bins = QBins.from_q_values_and_uniform_step(supplied, 0.15)

    np.testing.assert_array_equal(q_bins.q_values, supplied)
    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, [0.375, 0.525, 0.675, 0.825, 0.975])
    assert q_bins.edges.size == supplied.size + 1


def test_uniform_step_accepts_ordinary_floating_point_representation_noise() -> None:
    supplied = np.array([0.1, 0.2, 0.30000000000000004])

    q_bins = QBins.from_q_values_and_uniform_step(supplied, 0.1)

    np.testing.assert_array_equal(q_bins.q_values, supplied)
    assert q_bins.edges is not None
    np.testing.assert_allclose(q_bins.edges, [0.05, 0.15, 0.25, 0.35])


def test_uniform_step_accepts_long_decimal_grid_subtraction_roundoff() -> None:
    supplied = 0.1 + 0.1 * np.arange(30)

    q_bins = QBins.from_q_values_and_uniform_step(supplied, 0.1)

    np.testing.assert_array_equal(q_bins.q_values, supplied)
    assert q_bins.edges is not None
    assert q_bins.edges.size == supplied.size + 1
    assert np.all(np.diff(q_bins.edges) > 0.0)
    assert np.all(q_bins.edges[:-1] < q_bins.q_values)
    assert np.all(q_bins.q_values < q_bins.edges[1:])


def test_large_coordinate_nonuniform_spacings_are_rejected() -> None:
    supplied = [1.0e16, 1.0e16 + 8.0, 1.0e16 + 32.0]

    with pytest.raises(ValueError, match="precision is too coarse"):
        QBins.from_q_values_and_uniform_step(supplied, 16.0)


def test_coordinate_precision_too_coarse_to_verify_step_is_rejected() -> None:
    supplied = [1.0e16, 1.0e16 + 16.0, 1.0e16 + 32.0]

    with pytest.raises(ValueError, match="precision is too coarse"):
        QBins.from_q_values_and_uniform_step(supplied, 16.0)


def test_underflowed_half_step_cannot_create_centered_edges() -> None:
    smallest_positive = float(np.nextafter(0.0, 1.0))

    with pytest.raises(ValueError, match="half-width is not representable"):
        QBins.from_q_values_and_uniform_step([0.0], smallest_positive)


@pytest.mark.parametrize("step", [math.nan, math.inf, -math.inf, 0.0, -0.1, True])
def test_representative_q_uniform_step_must_be_finite_and_positive(
    step: float,
) -> None:
    with pytest.raises(ValueError, match="step"):
        QBins.from_q_values_and_uniform_step([0.5], step)


@pytest.mark.parametrize(
    ("values", "step"),
    [
        ([0.4, 0.6, 0.9], 0.2),
        ([0.4, 0.7, 0.9], 0.2),
        ([0.8, 0.6, 0.4], 0.2),
        ([0.4, 0.6, 0.8], 0.25),
    ],
)
def test_representative_q_values_are_not_repaired_or_reordered(
    values: list[float],
    step: float,
) -> None:
    original = list(values)

    with pytest.raises(ValueError, match="must match"):
        QBins.from_q_values_and_uniform_step(values, step)

    assert values == original


def test_known_edges_do_not_permanently_require_midpoint_representatives() -> None:
    q_bins = QBins(
        q_values=np.array([0.36, 0.92]),
        edges=np.array([0.2, 0.5, 1.2]),
    )

    np.testing.assert_array_equal(q_bins.q_values, [0.36, 0.92])


@pytest.mark.parametrize("values", [[], [0.2, np.nan], [0.2, np.inf]])
def test_explicit_q_values_must_be_nonempty_and_finite(values: list[float]) -> None:
    with pytest.raises(ValueError):
        QBins.from_q_values(values)


def test_q_assignment_is_dataset_level_and_count_checked() -> None:
    dataset = make_dataset(2)
    assigned = dataset.assign_q_bins(QBins.from_q_values([0.4, 0.9]))

    assert assigned.q_bins is not None
    np.testing.assert_array_equal(assigned.q_bins.q_values, [0.4, 0.9])
    assert dataset.q_bins is None
    assert all(not hasattr(spectrum, "q") for spectrum in assigned.spectra)
    assert all(not hasattr(spectrum, "q_value") for spectrum in assigned.spectra)
    with pytest.raises(ValueError, match="Q-bin count"):
        dataset.assign_q_bins(QBins.from_q_values([0.4]))


def test_q_bin_arrays_are_read_only() -> None:
    q_bins = QBins.from_edges([0.2, 0.4, 0.8])

    assert q_bins.edges is not None
    for array in (q_bins.edges, q_bins.q_values):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 99.0


def test_dave_step_reconstructs_complete_bins_with_unused_upper_remainder() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_valid.txt")

    assert result.q_bins.edges is not None
    assert result.q_bins.group_count == 14
    np.testing.assert_allclose(result.q_bins.edges, 1.0 + 0.25 * np.arange(15))
    np.testing.assert_allclose(
        result.q_bins.q_values,
        1.125 + 0.25 * np.arange(14),
    )
    assert result.q_bins.edges[-1] == 4.5
    assert result.lower_limit == 1.0
    assert result.upper_limit == 4.6
    assert result.step == 0.25
    assert result.reported_group_count == 14
    assert result.diagnostics == ()


def test_dave_exact_fit_retains_last_complete_bin() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_exact_fit.txt")

    assert result.q_bins.edges is not None
    np.testing.assert_allclose(result.q_bins.edges, 1.0 + 0.25 * np.arange(15))
    assert result.q_bins.group_count == 14
    assert result.q_bins.edges[-1] == result.upper_limit == 4.5
    assert result.diagnostics == ()


def test_dave_reported_count_mismatch_warns_and_uses_reconstructed_bins() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_count_mismatch.txt")

    assert result.q_bins.edges is not None
    assert result.q_bins.group_count == 14
    assert result.reported_group_count == 13
    assert result.q_bins.edges[-1] == 4.5
    assert [item.code for item in result.diagnostics] == [
        "dave_q_bins_group_count_mismatch"
    ]


def test_count_driven_uniform_bins_and_step_driven_dave_bins_remain_distinct() -> None:
    uniform = uniform_q_bins(
        lower_q_edge=1.0,
        upper_q_edge=4.6,
        group_count=14,
    )
    dave = parse_dave_q_bins(FIXTURES / "dave_valid.txt").q_bins

    assert uniform.edges is not None
    assert dave.edges is not None
    assert uniform.group_count == dave.group_count == 14
    assert uniform.edges[-1] == 4.6
    assert dave.edges[-1] == 4.5
    np.testing.assert_allclose(np.diff(uniform.edges), 3.6 / 14.0)
    np.testing.assert_allclose(np.diff(dave.edges), 0.25)


def test_dave_floating_point_exact_fit_keeps_final_bin() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_float_exact.txt")

    assert result.q_bins.edges is not None
    assert result.q_bins.group_count == 3
    np.testing.assert_allclose(result.q_bins.edges, [0.0, 0.1, 0.2, 0.3])
    assert result.q_bins.edges[-1] == pytest.approx(result.upper_limit)
    assert result.diagnostics == ()


def test_dave_incomplete_final_bin_is_excluded() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_incomplete.txt")

    assert result.q_bins.edges is not None
    assert result.q_bins.group_count == 3
    assert result.q_bins.edges[-1] == pytest.approx(0.3)
    assert result.q_bins.edges[-1] < result.upper_limit
    assert result.diagnostics == ()


def test_coordinate_scale_cannot_make_tolerance_admit_an_incomplete_bin() -> None:
    result = parse_dave_q_bins(FIXTURES / "dave_large_offset_incomplete.txt")

    assert result.q_bins.edges is not None
    assert result.q_bins.group_count == 14
    assert result.q_bins.edges[-1] == 1_000_000_000_000_014.0
    assert result.q_bins.edges[-1] < result.upper_limit
    assert result.diagnostics == ()


def test_dave_rejects_unrepresentable_fixed_width_grid(tmp_path: Path) -> None:
    source = tmp_path / "dave_unrepresentable_q_bins.txt"
    source.write_text(
        "10000000000000000\n10000000000000012\n4\n3\n",
        encoding="utf-8",
    )

    with pytest.raises(ImportValidationError) as caught:
        parse_dave_q_bins(source)

    diagnostic = caught.value.diagnostics[0]
    assert diagnostic.code == "dave_q_bins_no_complete_bins"
    assert "uniform float64 Q-bin grid" in diagnostic.message


@pytest.mark.parametrize(
    ("filename", "code"),
    [
        ("dave_malformed.txt", "dave_q_bins_value_not_numeric"),
        ("dave_nonfinite.txt", "dave_q_bins_value_not_finite"),
        ("dave_invalid_count.txt", "dave_q_bins_group_count_invalid"),
        ("dave_wrong_value_count.txt", "dave_q_bins_expected_four_values"),
        ("dave_reversed_edges.txt", "dave_q_bins_edge_order_invalid"),
        ("dave_invalid_step.txt", "dave_q_bins_step_invalid"),
    ],
)
def test_invalid_dave_parameters_fail_with_diagnostics(
    filename: str, code: str
) -> None:
    with pytest.raises(ImportValidationError) as caught:
        parse_dave_q_bins(FIXTURES / filename)

    assert caught.value.diagnostics[0].code == code
