"""Synthetic Mantid SaveDaveGrp import and detection contracts."""

from pathlib import Path

import numpy as np
import pytest

from ezqens.domain import (
    DiagnosticSeverity,
    ImportValidationError,
    ReducedDataFormat,
    SpectrumRole,
)
from ezqens.io.importers import detect_reduced_data_format, import_reduced_data
from ezqens.workflow import (
    DocumentDataset,
    ProjectDocument,
    add_project_dataset,
    create_project,
    open_project,
    save_project,
)

GRP = """# Number of Energy transfer values
5
# Number of q values
3
# Energy transfer (meV) values
-0.2
-0.1
5.55112e-17
0.1
0.2
# q (1/Angstroms) values
0.4
0.8
1.2
# Group 0
2 1.41421
3 1.73205
7 2.64575
3 1.73205
2 1.41421
# Group 1
3 1.73205
4 2
8 2.82843
4 2
3 1.73205
# Group 2
4 2
5 2.23607
9 3
5 2.23607
4 2
"""

FORMAT = "mantid_dave_grp"
ENERGY = [-0.2, -0.1, 5.55112e-17, 0.1, 0.2]


@pytest.mark.parametrize(
    ("contents", "expected_q"),
    [
        pytest.param("\ufeff" + GRP, [0.4, 0.8, 1.2], id="utf8-bom"),
        pytest.param(GRP.replace("\n#", "\n\n#"), [0.4, 0.8, 1.2], id="blank-sections"),
        pytest.param(
            GRP.replace("0.4\n0.8\n1.2", "0.8\n0.4\n0.8"),
            [0.8, 0.4, 0.8],
            id="duplicate-q",
        ),
    ],
)
def test_save_dave_grp_compatible_source_variants(
    tmp_path: Path, contents: str, expected_q: list[float]
) -> None:
    dataset = import_reduced_data(_file(tmp_path, contents), role=SpectrumRole.SAMPLE)
    assert dataset.source_layout is ReducedDataFormat.MANTID_DAVE_GRP
    assert not dataset.diagnostics
    assert dataset.q_bins is not None
    assert dataset.q_bins.edges is None
    np.testing.assert_array_equal(dataset.q_bins.q_values, expected_q)
    assert [spectrum.group_label for spectrum in dataset.spectra] == ["0", "1", "2"]


def _file(tmp_path: Path, contents: str = GRP) -> Path:
    source = tmp_path / "input.grp"
    source.write_bytes(contents.encode("utf-8"))
    return source


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("explicit_format", [None, FORMAT])
def test_save_dave_grp_import(
    tmp_path: Path, newline: str, explicit_format: str | None
) -> None:
    path = _file(tmp_path, GRP.replace("\n", newline))
    detection = detect_reduced_data_format(path, explicit_format)
    assert detection.proposed_format is ReducedDataFormat.MANTID_DAVE_GRP
    assert detection.detected_count == 3
    assert not detection.diagnostics
    dataset = import_reduced_data(
        path, role=SpectrumRole.SAMPLE, explicit_format=explicit_format
    )
    assert dataset.source_layout is ReducedDataFormat.MANTID_DAVE_GRP
    assert dataset.energy_unit == "meV"
    assert dataset.shared_energy_grid
    assert dataset.q_bins is not None
    assert dataset.q_bins.edges is None
    np.testing.assert_array_equal(dataset.q_bins.q_values, [0.4, 0.8, 1.2])
    assert not dataset.diagnostics
    assert [spectrum.group_label for spectrum in dataset.spectra] == ["0", "1", "2"]
    for spectrum in dataset.spectra:
        np.testing.assert_array_equal(spectrum.energy, ENERGY)
    np.testing.assert_array_equal(dataset.spectra[0].intensity, [2, 3, 7, 3, 2])
    np.testing.assert_array_equal(
        dataset.spectra[0].uncertainty, [1.41421, 1.73205, 2.64575, 1.73205, 1.41421]
    )
    assert dataset.source_columns[2].source_row_numbers == (28, 29, 30, 31, 32)


def test_save_dave_grp_preserves_unsorted_values_and_group_labels(
    tmp_path: Path,
) -> None:
    path = _file(
        tmp_path,
        GRP.replace("-0.2\n-0.1", "-0.1\n-0.2")
        .replace("0.4\n0.8", "0.8\n0.4")
        .replace("# Group 0", "# Group 17"),
    )
    dataset = import_reduced_data(path, role=SpectrumRole.RESOLUTION)
    assert dataset.spectra[0].group_label == "17"
    np.testing.assert_array_equal(dataset.spectra[0].energy, [-0.1, -0.2, *ENERGY[2:]])
    assert dataset.q_bins is not None
    np.testing.assert_array_equal(dataset.q_bins.q_values, [0.8, 0.4, 1.2])


def test_save_dave_grp_spectrum_axis_leaves_q_unassigned(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        GRP.replace("# Number of q values", "# Number of Y values").replace(
            "# q (1/Angstroms) values\n0.4\n0.8\n1.2", "# Y () values\n1\n2\n3"
        ),
    )
    dataset = import_reduced_data(path, role=SpectrumRole.SAMPLE)
    assert dataset.q_bins is None
    assert len(dataset.spectra) == 3
    (warning,) = dataset.diagnostics
    assert warning.code == "davegrp_q_axis_unsupported"
    assert warning.severity is DiagnosticSeverity.WARNING
    assert warning.row == 11


def test_save_dave_grp_windows_nan_group_values_are_warned(tmp_path: Path) -> None:
    path = _file(tmp_path, GRP.replace("2 1.41421", "-nan(ind) -nan(ind)", 1))
    dataset = import_reduced_data(path, role=SpectrumRole.SAMPLE)
    assert np.isnan(dataset.spectra[0].intensity[0])
    assert np.isnan(dataset.spectra[0].uncertainty[0])
    assert {item.code for item in dataset.diagnostics} == {
        "invalid_intensity_values",
        "invalid_uncertainty_values",
    }
    assert all(
        item.severity is DiagnosticSeverity.WARNING for item in dataset.diagnostics
    )


@pytest.mark.parametrize("token", ["NaN(InD)", "-NaN(SnAn)"])
def test_save_dave_grp_windows_nan_energy_is_warned(tmp_path: Path, token: str) -> None:
    path = _file(tmp_path, GRP.replace("5.55112e-17", token))
    dataset = import_reduced_data(path, role=SpectrumRole.SAMPLE)
    assert all(np.isnan(spectrum.energy[2]) for spectrum in dataset.spectra)
    assert len(dataset.diagnostics) == 3
    assert all(
        (item.code, item.severity)
        == ("invalid_energy_values", DiagnosticSeverity.WARNING)
        for item in dataset.diagnostics
    )


@pytest.mark.parametrize("nonfinite", ["nan", "inf", "-inf", "nan(snan)"])
def test_save_dave_grp_nonfinite_q_leaves_q_unassigned(
    tmp_path: Path, nonfinite: str
) -> None:
    path = _file(tmp_path, GRP.replace("0.4\n", f"{nonfinite}\n"))
    dataset = import_reduced_data(path, role=SpectrumRole.SAMPLE)
    assert dataset.q_bins is None
    (warning,) = dataset.diagnostics
    assert warning.code == "davegrp_q_value_invalid"
    assert warning.severity is DiagnosticSeverity.WARNING
    assert warning.row == 12


@pytest.mark.parametrize(
    ("old", "new", "row", "code"),
    [
        ("5\n#", "0\n#", 2, "davegrp_count_invalid"),
        ("3\n#", "private-value\n#", 4, "davegrp_count_invalid"),
        ("# Number of q values\n", "", 3, "davegrp_structure_invalid"),
        ("# Energy transfer (meV) values\n", "", 5, "davegrp_structure_invalid"),
        ("# q (1/Angstroms) values\n", "", 11, "davegrp_structure_invalid"),
        ("5\n#", "6\n#", 11, "davegrp_structure_invalid"),
        ("5\n#", "4\n#", 10, "davegrp_structure_invalid"),
        ("3\n#", "4\n#", 15, "davegrp_structure_invalid"),
        ("3\n#", "2\n#", 14, "davegrp_structure_invalid"),
        ("-0.1\n", "-0.1 0\n", 7, "davegrp_column_count_invalid"),
        ("0.8\n", "private-value\n", 13, "davegrp_number_invalid"),
        ("# Group 1", "# Group private-value", 21, "davegrp_structure_invalid"),
        ("# Group 1", "# Group 0", 21, "davegrp_structure_invalid"),
        ("7 2.64575\n", "", 20, "davegrp_structure_invalid"),
        ("# Group 1\n", "0 1\n# Group 1\n", 21, "davegrp_structure_invalid"),
        ("7 2.64575", "7", 18, "davegrp_column_count_invalid"),
        ("7 2.64575", "7 2.64575 0", 18, "davegrp_column_count_invalid"),
        ("7 2.64575", "private-value 2", 18, "davegrp_number_invalid"),
        ("7 2.64575", "nan(x 2", 18, "davegrp_number_invalid"),
        (GRP[GRP.index("# Group 2") :], "", 27, "davegrp_structure_invalid"),
        ("9 3\n5 2.23607\n4 2\n", "9 3\n", 31, "davegrp_structure_invalid"),
        (GRP, GRP + "# Group 3\n", 33, "davegrp_structure_invalid"),
    ],
)
def test_save_dave_grp_reports_structural_errors(
    tmp_path: Path, old: str, new: str, row: int, code: str
) -> None:
    path = _file(tmp_path, GRP.replace(old, new, 1))
    detection = detect_reduced_data_format(path)
    assert detection.proposed_format is ReducedDataFormat.MANTID_DAVE_GRP
    assert detection.has_errors
    with pytest.raises(ImportValidationError) as raised:
        import_reduced_data(path, role=SpectrumRole.SAMPLE)
    (error,) = raised.value.diagnostics
    assert (error.code, error.row, error.severity) == (
        code,
        row,
        DiagnosticSeverity.ERROR,
    )
    assert "private-value" not in str(raised.value)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (GRP.replace("(meV)", "(micro eV)"), "save with ToMicroEV disabled"),
        (GRP.replace("(meV)", "(eV)"), "requires an energy transfer axis in meV"),
        (
            GRP.replace("Energy transfer", "Wavelength"),
            "requires an energy transfer axis in meV",
        ),
    ],
)
def test_save_dave_grp_rejects_other_energy_axes(
    tmp_path: Path, contents: str, message: str
) -> None:
    with pytest.raises(ImportValidationError, match=message) as raised:
        import_reduced_data(_file(tmp_path, contents), role=SpectrumRole.SAMPLE)
    (error,) = raised.value.diagnostics
    assert (error.code, error.row) == ("davegrp_energy_axis_unsupported", 5)


def test_save_dave_grp_rejects_conflicting_caller_unit(tmp_path: Path) -> None:
    with pytest.raises(ImportValidationError) as raised:
        import_reduced_data(_file(tmp_path), role=SpectrumRole.SAMPLE, energy_unit="eV")
    (error,) = raised.value.diagnostics
    assert (error.code, error.row) == ("davegrp_energy_unit_caller_conflict", 5)


def test_formal_dave_is_not_save_dave_grp() -> None:
    path = Path(__file__).resolve().parents[1] / "examples" / "c3" / "sample.dat"
    detection = detect_reduced_data_format(path)
    assert detection.proposed_format is ReducedDataFormat.DAVE_GROUP_BLOCKS
    assert not detection.has_errors


def test_save_dave_grp_layout_survives_project_round_trip(tmp_path: Path) -> None:
    data = import_reduced_data(_file(tmp_path), role=SpectrumRole.SAMPLE)
    project, entry = add_project_dataset(create_project("Synthetic"), data)
    doc = ProjectDocument(
        "Synthetic",
        project,
        (DocumentDataset(entry.dataset_id, "Sample", 0, None, None),),
    )
    restored = open_project(save_project(tmp_path / "example.ezqens", doc))
    loaded = restored.project.datasets[0].dataset
    assert loaded.source_layout is ReducedDataFormat.MANTID_DAVE_GRP
    assert loaded.q_bins is not None and loaded.q_bins.edges is None
    np.testing.assert_array_equal(loaded.q_bins.q_values, [0.4, 0.8, 1.2])
    np.testing.assert_array_equal(loaded.spectra[0].energy, ENERGY)
