"""Synthetic v1 text-export integration and atomic-write regressions."""

import csv
import os
import stat
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from test_manual_workflow import configured_project, intent, make_dataset

import ezqens.workflow.project as project_module
from ezqens import __version__
from ezqens.batch import MultiQFitOutcome, MultiQFitStatus
from ezqens.domain import (
    DiagnosticSeverity,
    ImportDiagnostic,
    ReducedDataset,
    SourceMetadata,
    SpectrumRole,
)
from ezqens.fitting import (
    BackgroundModel,
    ManualFitDiagnosticCode,
    ManualFitReadinessDiagnostic,
)
from ezqens.preprocessing import FittingSelection, detect_edge_padding
from ezqens.resolution import PreparedResolution, prepare_measured_resolution
from ezqens.workflow import (
    FittingWorkspaceState,
    ManualLorentzianState,
    ManualModelState,
    WorkflowDiagnosticCode,
    add_project_dataset,
    apply_resolution,
    commit_fitting_selection,
    create_project,
    derive_result_in_context,
    export_data,
    export_parameters,
    fresh_analysis,
    open_manual_fit_draft,
    replace_current_q_result,
    replace_project_dataset,
    resolve_manual_fit_context,
    resolve_manual_fit_contexts,
    run_and_adopt_manual_fit,
    save_current_result_as,
    set_current_result,
    update_working_draft,
)
from ezqens.workflow.export import Cell, _write
from ezqens.workflow.results import QResult, _issue_unified_result


def _read(path: Path) -> tuple[str, list[str], list[dict[str, str]]]:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = raw.decode("utf-8").splitlines()
    index = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    reader = csv.DictReader(lines[index:], delimiter="\t", strict=True)
    assert reader.fieldnames is not None
    columns = list(reader.fieldnames)
    assert len(columns) == len(set(columns))
    return (
        "\n".join(lines[:index]),
        columns,
        list(reader),
    )


def _assert_numeric_shape(
    path: Path, header: str, columns: list[str], rows: list[dict[str, str]]
) -> None:
    numeric = np.loadtxt(path, delimiter="\t", skiprows=len(header.splitlines()) + 1)
    assert numeric.shape == (len(rows), len(columns))


def test_export_mixed_statuses_stored_curves_and_per_q_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qs = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25)
    project = create_project("Synthetic")
    data = replace(
        make_dataset(SpectrumRole.SAMPLE, qs, source_reference="/private/lab/in.txt"),
        source_metadata=SourceMetadata(
            "C:\\lab\\synthetic.txt",
            ("# Confidential raw header",),
            instrument=" Demo\x01Instrument ",
            temperature_kelvin=100,
            title='Synthetic "/ example/a path"\r\n#1',
        ),
        diagnostics=(
            ImportDiagnostic("demo_warning", DiagnosticSeverity.WARNING, "test"),
        ),
    ).assign_units(energy_unit="meV", intensity_unit="arb", uncertainty_unit="sigma")
    res_data = make_dataset(
        SpectrumRole.RESOLUTION,
        qs,
        energy_by_group=tuple(np.linspace(-0.6, 0.6, 119 + i) for i in range(len(qs))),
        source_reference="/private/lab/res.txt",
    )
    project, sample = add_project_dataset(project, data)
    project, res = add_project_dataset(project, res_data)
    project = apply_resolution(project, sample, res)
    selection = FittingSelection.uniform(
        data, detect_edge_padding(data), lower_energy=-0.45, upper_energy=0.45
    )
    project = commit_fitting_selection(project, sample, selection)
    wide = ManualLorentzianState(intent(0.1, free=False), intent(0.18, free=False))
    narrow = ManualLorentzianState(intent(0.05, free=False), intent(0.06, free=False))
    model = ManualModelState(
        energy_shift=intent(0.0, free=False),
        elastic_area=intent(0.015, free=False),
        lorentzians=(wide, narrow),
        background=BackgroundModel.CONSTANT,
        b0=intent(1.0, free=True),
    )
    draft = open_manual_fit_draft(project, sample)
    state = FittingWorkspaceState()
    for i in range(4):
        setup = model if i == 0 else replace(model, lorentzians=(narrow,))
        outcome = run_and_adopt_manual_fit(project, draft.with_model(i, setup), i)
        assert outcome.snapshot is not None and outcome.adopted_draft is not None
        draft = outcome.adopted_draft
        state = replace_current_q_result(state, outcome.snapshot, draft=draft)
    assert state.current_result is not None
    result = state.current_result
    fit = result.point(0).fit_result
    assert fit is not None and fit.fitted_model is not None
    assert fit.fitted_model.lorentzians[0].identity == narrow.identity
    failed = QResult(
        MultiQFitOutcome(
            4,
            MultiQFitStatus.FAILED,
            error_message='"Optimizer stopped"\t#1\n"/ example/a path"',
        )
    )
    blocked = QResult(
        MultiQFitOutcome(
            5,
            MultiQFitStatus.BLOCKED,
            diagnostics=(
                ManualFitReadinessDiagnostic(
                    ManualFitDiagnosticCode.INSUFFICIENT_RETAINED_POINTS,
                    DiagnosticSeverity.ERROR,
                    "Retain more points\x85before fitting",
                ),
            ),
        )
    )
    excluded = QResult(MultiQFitOutcome(6, MultiQFitStatus.EXCLUDED))
    snapshot = _issue_unified_result(
        replace(
            result,
            points=(*result.points[:4], failed, blocked, excluded, result.point(7)),
        )
    )
    draft = draft.with_model(2, replace(model, lorentzians=(narrow,), b0=intent(0.8)))
    state = set_current_result(state, snapshot, draft=draft)
    state = save_current_result_as(state, "Demo fit")
    state, _ = fresh_analysis(state, draft)
    entry = state.saved_results[0]
    assert state.active_item is state.untitled and state.current is None
    exclusion = np.full(data.spectra[3].energy.size, False)
    exclusion[50] = True
    selection = selection.with_group_manual_exclusion(3, exclusion)
    project = commit_fitting_selection(project, sample, selection)

    preparations = 0

    def counted_prepare(
        sample_data: ReducedDataset, resolution_data: ReducedDataset
    ) -> PreparedResolution:
        nonlocal preparations
        preparations += 1
        return prepare_measured_resolution(sample_data, resolution_data)

    monkeypatch.setattr(project_module, "prepare_measured_resolution", counted_prepare)
    sample_name = ' "Demo / example/a path"\t  #sample '
    resolution_name = "Demo\rResolution\x7f"
    data_path = export_data(
        project,
        sample,
        tmp_path / "data.tsv",
        dataset_name=sample_name,
        resolution_name=resolution_name,
        workspace=state,
        item=entry,
    )
    assert preparations == 1
    header, columns, rows = _read(data_path)
    assert f"#ezQENS version: {__version__}" in header
    timestamp = next(
        line for line in header.splitlines() if line.startswith("#Export time:")
    )
    assert datetime.fromisoformat(timestamp.split(": ", 1)[1]).utcoffset() is not None
    assert "#Result: Demo fit" in header
    assert "#Source file: synthetic.txt" in header
    assert '#Dataset:  "Demo / example/a path"   #sample ' in header.splitlines()
    assert "#Resolution: Demo Resolution " in header.splitlines()
    assert "#Resolution file: res.txt" in header
    assert "#Temperature (K): 100" in header
    assert "#Instrument:  Demo Instrument " in header.splitlines()
    assert '#Title: Synthetic "/ example/a path"  #1' in header.splitlines()
    assert "warnings=demo_warning" in header
    assert "Residual = model - data" in header
    assert "C:\\lab\\" not in header and "/private/lab/" not in header
    assert "Confidential raw header" not in header
    assert "#Number of Groups: 8" in header
    assert "Q01 dI (sigma)" in columns
    assert len(rows) == len(res_data.spectra[-1].energy)
    numeric = np.loadtxt(
        data_path, delimiter="\t", skiprows=len(header.splitlines()) + 1
    )
    assert numeric.shape == (len(rows), len(columns))
    np.testing.assert_array_equal(
        numeric[: data.spectra[0].energy.size, columns.index("Q01 E (meV)")],
        data.spectra[0].energy,
    )
    assert rows[-1]["Q01 E (meV)"] == "NaN"
    for i, spectrum in enumerate(data.spectra):
        key = f"Q{i + 1:02d}"
        measured = rows[: len(spectrum.energy)]
        for col, expected in (
            ("E (meV)", spectrum.energy),
            ("I (arb)", spectrum.intensity),
            ("dI (sigma)", spectrum.uncertainty),
            ("Used in fit", selection.retained_mask(i).astype(int)),
        ):
            np.testing.assert_array_equal(
                [float(row[f"{key} {col}"]) for row in measured], expected
            )
        original = res_data.spectra[i]
        for col, expected in (
            ("E res (meV)", original.energy),
            ("I res (arb)", original.intensity),
            ("dI res (arb)", original.uncertainty),
        ):
            np.testing.assert_array_equal(
                [float(row[f"{key} {col}"]) for row in rows[: len(expected)]], expected
            )
        if i >= 2:
            assert all(row[f"{key} Fit (arb)"] == "NaN" for row in rows)
    retained_rows = [rows[int(i)] for i in np.flatnonzero(selection.retained_mask(0))]
    for col, expected in (
        ("Fit (arb)", fit.evaluation.total),
        ("Elastic (arb)", fit.evaluation.elastic),
        ("L1 (arb)", fit.evaluation.component_curve(wide.identity)),
        ("L2 (arb)", fit.evaluation.component_curve(narrow.identity)),
        ("Background (arb)", fit.evaluation.background),
        ("Residual (arb)", fit.raw_residuals),
        ("Std residual", fit.standardized_residuals),
    ):
        np.testing.assert_array_equal(
            [float(row[f"Q01 {col}"]) for row in retained_rows], expected
        )
    assert rows[0]["Q01 Fit (arb)"] == "NaN"
    assert all(row["Q02 L2 (arb)"] == "NaN" for row in rows)

    parameters = export_parameters(
        project,
        sample,
        tmp_path / "parameters.tsv",
        dataset_name=sample_name,
        resolution_name=resolution_name,
        workspace=state,
        item=entry,
    )
    assert preparations == 2
    parameter_header, columns, rows = _read(parameters)
    assert (
        '#Dataset:  "Demo / example/a path"   #sample ' in parameter_header.splitlines()
    )
    assert "#Source file: synthetic.txt" in parameter_header
    assert "#Resolution file: res.txt" in parameter_header
    assert [row["Status"] for row in rows] == [
        "Success",
        "Success",
        "Needs fit",
        "Needs fit",
        "Failed",
        "Blocked",
        "Excluded",
        "Not fitted",
    ]
    assert rows[0]["L1 FWHM (meV)"] == repr(wide.fwhm.current_value)
    assert rows[0]["L1 FWHM error (meV)"] == "NaN"
    assert rows[1]["L2 FWHM (meV)"] == "NaN"
    assert "Parameters edited after fit" in rows[2]["Notes"]
    assert "Scientific inputs changed since fit" in rows[3]["Notes"]
    assert "stale_context" not in header
    assert "stale_context" not in parameter_header
    assert rows[4]["Notes"] == '"Optimizer stopped"  1 "/ example/a path"'
    assert rows[5]["Notes"] == "Retain more points before fitting"
    assert rows[6]["Notes"] == "Excluded from fit"
    assert '"""Optimizer stopped""  1 ""/ example/a path"""' in parameters.read_text(
        encoding="utf-8"
    )
    assert all(row["EISF"] == "NaN" for row in rows[2:])
    assert data.q_bins is not None
    derived = derive_result_in_context(
        snapshot,
        data.q_bins,
        tuple(
            resolve_manual_fit_context(project, sample, i).context
            for i in range(len(qs))
        ),
    )
    lor = derived.lorentzian_series(1)[0]
    eisf = derived.point(0).eisf
    assert lor is not None and eisf is not None and eisf.value is not None
    assert rows[0]["L1 tau (ps)"] == repr(lor.tau_ps)
    assert rows[0]["L1 tau error (ps)"] == "NaN"
    assert float(rows[0]["EISF"]) == eisf.value
    assert "L1 Area (arb·meV)" in columns
    assert state.current is None and state.saved_results[0] is entry

    with pytest.raises(ValueError, match="belong to the supplied workspace"):
        export_parameters(
            project,
            sample,
            parameters,
            dataset_name="Demo",
            item=entry,
            workspace=FittingWorkspaceState(),
        )
    project, other = add_project_dataset(project, data)
    with pytest.raises(ValueError, match="another Project or Sample"):
        export_data(
            project,
            other,
            data_path,
            dataset_name="Other",
            item=entry,
            workspace=state,
        )

    regrouped = make_dataset(SpectrumRole.SAMPLE, qs[:2])
    project, sample = replace_project_dataset(project, sample, regrouped)
    historical_path = export_parameters(
        project,
        sample,
        parameters,
        dataset_name="Regrouped",
        workspace=state,
        item=entry,
    )
    _, columns, rows = _read(historical_path)
    assert columns == [
        "Q index",
        "Q (1/Angstrom)",
        "Status",
        "EISF",
        "EISF error",
        "Notes",
    ]
    assert len(rows) == 2
    assert all(row["Status"] == "Needs fit" for row in rows)
    assert all(row["Notes"] == "Q topology changed" for row in rows)
    assert all(row["EISF"] == "NaN" for row in rows)
    historic_data, columns, rows = _read(
        export_data(
            project,
            sample,
            data_path,
            dataset_name="Regrouped",
            workspace=state,
            item=entry,
        )
    )
    assert historic_data.count("status=Needs fit") == 2
    assert "Q03 E (meV)" not in columns and "Q01 L1 (arb)" not in columns
    assert all(row["Q01 Fit (arb)"] == "NaN" for row in rows)


def test_resolution_warning_survives_parameter_edit_but_is_omitted_without_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, sample, resolution = configured_project(q_values=(0.5,))
    spectrum = resolution.dataset.spectra[0]
    uncertainty = spectrum.uncertainty.copy()
    uncertainty[uncertainty.size // 2] = 0.0
    project, _ = replace_project_dataset(
        project,
        resolution,
        replace(
            resolution.dataset, spectra=(replace(spectrum, uncertainty=uncertainty),)
        ),
    )
    model = ManualModelState(background=BackgroundModel.CONSTANT, b0=intent(1.0))
    draft = open_manual_fit_draft(project, sample).with_model(0, model)
    execution = run_and_adopt_manual_fit(project, draft, 0)
    assert execution.snapshot is not None and execution.adopted_draft is not None
    workspace = set_current_result(
        FittingWorkspaceState(), execution.snapshot, draft=execution.adopted_draft
    )
    edited = update_working_draft(
        workspace,
        execution.adopted_draft.with_model(0, replace(model, b0=intent(1.25))),
    )
    preparations = 0

    def counted_prepare(
        sample_data: ReducedDataset, resolution_data: ReducedDataset
    ) -> PreparedResolution:
        nonlocal preparations
        preparations += 1
        return prepare_measured_resolution(sample_data, resolution_data)

    monkeypatch.setattr(project_module, "prepare_measured_resolution", counted_prepare)
    warning = "invalid_resolution_uncertainty_retained"
    for state, status in ((workspace, "Success"), (edited, "Needs fit")):
        item = state.untitled
        assert item is not None
        before = preparations
        data_header, _, _ = _read(
            export_data(
                project,
                sample,
                tmp_path / "data.tsv",
                dataset_name="Synthetic",
                workspace=state,
                item=item,
            )
        )
        assert preparations == before + 1
        parameter_header, _, rows = _read(
            export_parameters(
                project,
                sample,
                tmp_path / "params.tsv",
                dataset_name="Synthetic",
                workspace=state,
                item=item,
            )
        )
        assert preparations == before + 2
        for header in (data_header, parameter_header):
            group = next(
                line for line in header.splitlines() if line.startswith("#Q01:")
            )
            assert f"status={status};" in group
            assert warning in group
            assert "stale_context" not in header
        if status == "Needs fit":
            assert rows[0]["Notes"] == "Parameters edited after fit"
            assert "eisf_undefined" not in parameter_header

    header, _, _ = _read(
        export_data(
            project, sample, tmp_path / "no-result.tsv", dataset_name="Synthetic"
        )
    )
    assert preparations == 4
    group = next(line for line in header.splitlines() if line.startswith("#Q01:"))
    assert "status=NaN;" in group
    assert warning not in group


def _subnormal_resolution(data: ReducedDataset) -> ReducedDataset:
    return replace(
        data,
        spectra=tuple(
            replace(spectrum, intensity=np.full_like(spectrum.intensity, 1.0e-310))
            for spectrum in data.spectra
        ),
    )


@pytest.mark.parametrize("resolution_state", ("unapplied", "applied", "subnormal"))
def test_sample_data_without_result_exports_only_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolution_state: str
) -> None:
    project, sample, resolution = configured_project(
        q_values=(0.5, 0.75), apply=resolution_state != "unapplied"
    )
    if resolution_state == "subnormal":
        project, _ = replace_project_dataset(
            project, resolution, _subnormal_resolution(resolution.dataset)
        )
    project, sample = replace_project_dataset(
        project,
        sample,
        replace(
            sample.dataset,
            diagnostics=(
                ImportDiagnostic(
                    "demo_import_warning", DiagnosticSeverity.WARNING, "Synthetic"
                ),
            ),
        ),
    )
    assert project.fitting_selections[0].selection.dataset is sample.dataset

    def unexpected_prepare(
        _sample: ReducedDataset, _resolution: ReducedDataset
    ) -> PreparedResolution:
        pytest.fail("measured-only export must not prepare the Resolution")

    monkeypatch.setattr(
        project_module, "prepare_measured_resolution", unexpected_prepare
    )
    header, columns, rows = _read(
        export_data(
            project,
            sample,
            tmp_path / "raw.tsv",
            dataset_name="Raw",
            resolution_name="Do not export this",
        )
    )
    assert {"#Result: NaN", "#Resolution: NaN", "#Resolution file: NaN"} <= set(
        header.splitlines()
    )
    assert "Do not export this" not in header
    assert (
        "#Columns: Measured data only; no fit result was exported; NaN = no value."
        in (header.splitlines())
    )
    assert columns == [
        f"Q{i:02d} {label}"
        for i in (1, 2)
        for label in ("E (meV)", "I (arb)", "dI (arb)")
    ]
    for i, spectrum in enumerate(sample.dataset.spectra, start=1):
        group = next(
            line for line in header.splitlines() if line.startswith(f"#Q{i:02d}:")
        )
        assert group.endswith(
            "status=NaN; reduced chi-square=NaN; warnings=demo_import_warning"
        )
        for label, expected in (
            ("E (meV)", spectrum.energy),
            ("I (arb)", spectrum.intensity),
            ("dI (arb)", spectrum.uncertainty),
        ):
            np.testing.assert_array_equal(
                [float(row[f"Q{i:02d} {label}"]) for row in rows], expected
            )


def test_resolution_data_export_only_measured_columns(tmp_path: Path) -> None:
    resolution = make_dataset(SpectrumRole.RESOLUTION, (0.5,))
    project, res = add_project_dataset(create_project("Raw"), resolution)
    header, columns, rows = _read(
        export_data(project, res, tmp_path / "kernel.tsv", dataset_name="Kernel")
    )
    assert "#Columns: Measured resolution on original grids; NaN = no value." in (
        header.splitlines()
    )
    assert columns == ["Q01 E (meV)", "Q01 I (arb)", "Q01 dI (arb)"]
    np.testing.assert_array_equal(
        [float(row["Q01 I (arb)"]) for row in rows], resolution.spectra[0].intensity
    )


def test_result_exports_survive_unpreparable_applied_resolution(tmp_path: Path) -> None:
    project, sample, resolution = configured_project(q_values=(0.5, 0.75))
    model = ManualModelState(background=BackgroundModel.CONSTANT, b0=intent(1.0))
    draft = open_manual_fit_draft(project, sample)
    workspace = FittingWorkspaceState()
    for i in range(2):
        outcome = run_and_adopt_manual_fit(project, draft.with_model(i, model), i)
        assert outcome.snapshot is not None and outcome.adopted_draft is not None
        draft = outcome.adopted_draft
        workspace = replace_current_q_result(workspace, outcome.snapshot, draft=draft)
    item = workspace.untitled
    assert item is not None
    project, _ = replace_project_dataset(
        project, resolution, _subnormal_resolution(resolution.dataset)
    )

    contexts = resolve_manual_fit_contexts(project, sample)
    assert len(contexts) == 2
    for i, row in enumerate(contexts):
        assert row.context is None
        diagnostic = row.diagnostics[0]
        assert diagnostic.group_index == i
        assert diagnostic.code is WorkflowDiagnosticCode.RESOLUTION_PREPARATION_FAILED
        assert diagnostic.resolution_diagnostics[0].code == (
            "resolution_normalization_factor_nonfinite"
        )
    data_header, columns, rows = _read(
        export_data(
            project,
            sample,
            tmp_path / "data.tsv",
            dataset_name="Synthetic",
            workspace=workspace,
            item=item,
        )
    )
    assert "Q02 Used in fit" in columns and "Q02 I res (arb)" in columns
    assert data_header.count("status=Needs fit; reduced chi-square=NaN;") == 2
    assert all(row["Q02 Fit (arb)"] == "NaN" for row in rows)
    assert float(rows[0]["Q02 I res (arb)"]) == 1.0e-310
    parameter_header, _, rows = _read(
        export_parameters(
            project,
            sample,
            tmp_path / "params.tsv",
            dataset_name="Synthetic",
            workspace=workspace,
            item=item,
        )
    )
    assert parameter_header.count("status=Needs fit; reduced chi-square=NaN;") == 2
    assert "stale_context" not in parameter_header
    assert [row["Status"] for row in rows] == ["Needs fit", "Needs fit"]
    assert all(
        "measured-resolution normalization factor is not finite" in row["Notes"]
        for row in rows
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX mode bits")
def test_export_permissions_follow_process_umask(tmp_path: Path) -> None:
    project, dataset = add_project_dataset(
        create_project("Permissions"), make_dataset(SpectrumRole.RESOLUTION, (0.5,))
    )
    previous = os.umask(0o027)
    try:
        path = export_data(
            project, dataset, tmp_path / "export.tsv", dataset_name="Permissions"
        )
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_failed_atomic_replace_leaves_existing_file_and_no_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, dataset = add_project_dataset(
        create_project("Atomic"), make_dataset(SpectrumRole.RESOLUTION, (0.5,))
    )
    path = tmp_path / "keep.tsv"
    path.write_text("existing data", encoding="utf-8")
    failure = PermissionError("replace failed")

    def reject(_self: Path, _target: Path) -> Path:
        raise failure

    monkeypatch.setattr(Path, "replace", reject)
    with pytest.raises(OSError, match="replace failed") as caught:
        export_data(project, dataset, path, dataset_name="Atomic")
    assert caught.value is failure
    assert path.read_text(encoding="utf-8") == "existing data"
    assert tuple(tmp_path.iterdir()) == (path,)


@pytest.mark.parametrize("stage", ("header", "rows"))
def test_failed_generation_preserves_destination_and_cleans_temporary_file(
    tmp_path: Path, stage: str
) -> None:
    path = tmp_path / "keep.tsv"
    path.write_text("existing data", encoding="utf-8")
    failure = ValueError("generation failed")

    def header() -> Iterator[str]:
        yield "#Dataset: Synthetic"
        if stage == "header":
            raise failure

    def rows() -> Iterator[tuple[Cell, ...]]:
        yield (1,)
        raise failure

    with pytest.raises(ValueError, match="generation failed") as caught:
        _write(path, header(), ("Value",), rows())
    assert caught.value is failure
    assert path.read_text(encoding="utf-8") == "existing data"
    assert tuple(tmp_path.iterdir()) == (path,)


@pytest.mark.parametrize(
    ("case", "components"),
    (
        ("no-background", ("Elastic (arb)", "L1 (arb)")),
        ("mixed", ("Elastic (arb)", "L1 (arb)", "Background (arb)")),
        ("needs-fit", ()),
    ),
)
def test_result_data_component_columns_follow_current_fit_presence(
    tmp_path: Path, case: str, components: tuple[str, ...]
) -> None:
    project, sample, _ = configured_project(q_values=(0.5, 0.75, 1.0))
    elastic = ManualModelState(
        energy_shift=intent(0.0),
        elastic_area=intent(0.03),
        lorentzians=(ManualLorentzianState(intent(0.1), intent(0.18)),),
    )
    background = ManualModelState(background=BackgroundModel.CONSTANT, b0=intent(1.0))
    draft = open_manual_fit_draft(project, sample)
    workspace = FittingWorkspaceState()
    fits = []
    for index, model in enumerate(
        (background if case == "mixed" else elastic, elastic)
    ):
        run = run_and_adopt_manual_fit(project, draft.with_model(index, model), index)
        assert run.snapshot is not None and run.adopted_draft is not None
        assert run.fit_result is not None
        fits.append(run.fit_result)
        draft = run.adopted_draft
        workspace = replace_current_q_result(workspace, run.snapshot, draft=draft)
    if case == "needs-fit":
        project = commit_fitting_selection(
            project,
            sample,
            FittingSelection.uniform(
                sample.dataset,
                detect_edge_padding(sample.dataset),
                lower_energy=-0.25,
                upper_energy=0.25,
            ),
        )
    item = workspace.untitled
    assert item is not None
    path = export_data(
        project,
        sample,
        tmp_path / "result.tsv",
        dataset_name="Synthetic",
        workspace=workspace,
        item=item,
    )
    header, columns, rows = _read(path)
    _assert_numeric_shape(path, header, columns, rows)
    if case == "needs-fit":
        assert header.count("status=Needs fit;") == 2
    per_q = (
        "E (meV)",
        "I (arb)",
        "dI (arb)",
        "Used in fit",
        "Fit (arb)",
        *components,
        "Residual (arb)",
        "Std residual",
        "E res (meV)",
        "I res (arb)",
        "dI res (arb)",
    )
    assert columns == [f"Q{i:02d} {name}" for i in (1, 2, 3) for name in per_q]
    for index in range(3):
        prefix = f"Q{index + 1:02d} "
        mask = project.fitting_selections[0].selection.retained_mask(index)
        curve_by_column = {}
        if case != "needs-fit" and index < len(fits):
            evaluation = fits[index].evaluation
            if case == "mixed" and index == 0:
                curve_by_column["Background (arb)"] = evaluation.background
            else:
                curve_by_column["Elastic (arb)"] = evaluation.elastic
                curve_by_column["L1 (arb)"] = evaluation.lorentzians[0]
        for name in components:
            expected = np.full(mask.shape, np.nan)
            if name in curve_by_column:
                expected[mask] = curve_by_column[name]
            np.testing.assert_array_equal(
                [float(row[prefix + name]) for row in rows], expected
            )
        if case == "needs-fit":
            assert all(
                row[prefix + name] == "NaN"
                for row in rows
                for name in ("Fit (arb)", "Residual (arb)", "Std residual")
            )


@pytest.mark.parametrize("unit", ("arb", "counts /s", "1/meV", ' x/#"s" '))
def test_untitled_background_fit_exports_without_absent_components(
    tmp_path: Path,
    unit: str,
) -> None:
    project, sample, _ = configured_project(q_values=(0.5,))
    if unit != "arb":
        data = sample.dataset.assign_units(
            energy_unit="meV", intensity_unit=unit, uncertainty_unit=unit
        )
        project, sample = replace_project_dataset(project, sample, data)
        project = commit_fitting_selection(
            project,
            sample,
            FittingSelection.uniform(
                data, detect_edge_padding(data), lower_energy=-0.5, upper_energy=0.5
            ),
        )
    draft = open_manual_fit_draft(project, sample).with_model(
        0, ManualModelState(background=BackgroundModel.CONSTANT, b0=intent(1.0))
    )
    execution = run_and_adopt_manual_fit(project, draft, 0)
    assert execution.snapshot is not None and execution.adopted_draft is not None
    workspace = set_current_result(
        FittingWorkspaceState(), execution.snapshot, draft=execution.adopted_draft
    )
    item = workspace.untitled
    assert item is not None
    data_path = export_data(
        project,
        sample,
        tmp_path / "data.tsv",
        dataset_name="Synthetic",
        workspace=workspace,
        item=item,
    )
    header, columns, rows = _read(data_path)
    _assert_numeric_shape(data_path, header, columns, rows)
    assert "#Result: Untitled" in header
    assert f"#Y Units: {unit}" in header.splitlines()
    table_unit = unit.replace("#", " ")
    assert f"Q01 I ({table_unit})" in columns
    assert f"Q01 L1 ({table_unit})" not in columns
    assert f"Q01 Elastic ({table_unit})" not in columns
    assert execution.fit_result is not None
    mask = project.fitting_selections[0].selection.retained_mask(0)
    expected = np.full(mask.shape, np.nan)
    expected[mask] = execution.fit_result.evaluation.background
    np.testing.assert_array_equal(
        [float(row[f"Q01 Background ({table_unit})"]) for row in rows], expected
    )
    assert "eisf_undefined" not in header
    header, columns, rows = _read(
        export_parameters(
            project,
            sample,
            tmp_path / "parameters.tsv",
            dataset_name="Synthetic",
            workspace=workspace,
            item=item,
        )
    )
    assert f"#Y Units: {unit}" in header.splitlines()
    assert "eisf_undefined" in header
    assert columns == [
        "Q index",
        "Q (1/Angstrom)",
        "Status",
        f"Background Offset ({table_unit})",
        f"Background Offset error ({table_unit})",
        "EISF",
        "EISF error",
        "Notes",
    ]
    assert rows[0]["Status"] == "Success"
    assert rows[0]["EISF"] == "NaN"
    assert "EISF" in rows[0]["Notes"]
