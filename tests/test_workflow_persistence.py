"""Synthetic Project v1 round trips, historical state, and strict open."""

from __future__ import annotations

import io
import json
from dataclasses import fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from test_batch import _single_q_auto_outcome, _workflow_problem
from test_batch import multi_q_problem as multi_q_problem
from test_manual_workflow import configured_project

import ezqens.workflow.project as project_core
from ezqens.batch import MultiQFitOutcome, MultiQFitStatus
from ezqens.domain import (
    DiagnosticSeverity,
    ImportDiagnostic,
    QBins,
    ReducedDataFormat,
    ReducedDataset,
    SourceMetadata,
    SpectrumRole,
)
from ezqens.domain.models import SourceColumnMetadata
from ezqens.fitting import (
    BackgroundModel,
    CandidateFitResult,
    FitResult,
    ManualFitDiagnosticCode,
    ManualFitReadinessDiagnostic,
    ManualParameterIntent,
    SpectralModelDefinition,
    StandardModelCandidate,
    fit_standard_candidate,
)
from ezqens.io.importers import import_reduced_data
from ezqens.preprocessing import BoundarySide, FittingSelection
from ezqens.resolution import (
    PreparedResolution,
    prepare_measured_resolution,
)
from ezqens.workflow import (
    PROJECT_SUFFIX,
    DocumentDataset,
    DocumentFitting,
    DocumentPreservedSource,
    DocumentQMethod,
    FittingWorkspaceState,
    ManualModelState,
    NumberingMark,
    ProjectDocument,
    ProjectFileError,
    ResultDisplayStatus,
    active_manual_draft,
    add_project_dataset,
    adopt_single_q_auto_fit_candidate,
    append_saved_result,
    capture_fitting_method,
    commit_fitting_selection,
    create_project,
    derive_result_in_context,
    export_data,
    export_parameters,
    fit_all_q_from_current_with_adoption,
    fresh_analysis,
    open_manual_fit_draft,
    open_project,
    rename_saved_result,
    replace_project_dataset,
    resolve_manual_fit_context,
    resolve_manual_fit_contexts,
    result_q_display_status,
    run_and_adopt_manual_fit,
    save_current_result_as,
    save_project,
    save_working_method,
    set_best_saved_result,
    set_current_result,
    set_working_method,
    swap_current_lorentzian_positions,
    update_working_draft,
)
from ezqens.workflow import _project_codec as codec
from ezqens.workflow.results import QResult, _issue_unified_result

type _Problem = tuple[
    PreparedResolution, FittingSelection, tuple[SpectralModelDefinition, ...], FitResult
]


@pytest.fixture(scope="module")
def populated_document(multi_q_problem: _Problem) -> ProjectDocument:
    # Use the app's actual committed Mask path. No widget or QApplication is used.
    from ezqens.gui.masking import MaskTaskDraft, create_auto_mask_state

    prepared, selection, _, _ = multi_q_problem
    data = selection.dataset
    uncertainty = data.spectra[0].uncertainty.copy()
    uncertainty[0] = np.nan
    padded = data.spectra[1].intensity.copy()
    padded[:5] = -1.0
    data = replace(
        data,
        spectra=(
            replace(data.spectra[0], uncertainty=uncertainty),
            replace(data.spectra[1], intensity=padded),
            *data.spectra[2:],
        ),
        source_reference="synthetic.txt",
        source_layout=ReducedDataFormat.DAVE_GROUP_BLOCKS,
        source_metadata=SourceMetadata("synthetic.txt", ("# Synthetic header",)),
        source_columns=tuple(
            SourceColumnMetadata(spectrum.group_label, "X", "Y", "E")
            for spectrum in data.spectra
        ),
        diagnostics=(ImportDiagnostic("demo", DiagnosticSeverity.INFO, "Synthetic"),),
    ).confirm_unrebinned_source()
    mask_draft = MaskTaskDraft(create_auto_mask_state(data))
    assert mask_draft.set_auto_boundary(
        1, side=BoundarySide.LEFT, energy=float(data.spectra[1].energy[1])
    )
    edge = np.zeros_like(mask_draft.selection.manual_exclusion_mask(0))
    edge[1] = True
    assert mask_draft.exclude_points(0, edge)
    mask = mask_draft.saved_state()
    assert mask.selection is not None
    selection = mask.selection
    assert np.any(selection.manual_auto_reinclusion_mask(1))
    prepared = replace(prepared, sample_dataset=data, sample_padding=mask.padding)
    project, sample, draft = _workflow_problem(prepared, selection)
    context = resolve_manual_fit_context(project, sample, 2).context
    assert context is not None
    manual = run_and_adopt_manual_fit(project, draft, 2)
    model = draft.setup(2).model
    assert model is not None
    assert manual.snapshot and manual.adopted_draft and manual.fit_result
    work = set_working_method(
        FittingWorkspaceState(), capture_fitting_method(model, context=context)
    )
    work = save_working_method(work, "Recipe")
    work = set_current_result(work, manual.snapshot, draft=manual.adopted_draft)
    work = save_current_result_as(work, "Manual")
    work = rename_saved_result(work, work.saved_results[0], "Renamed Manual")
    work = set_best_saved_result(work, work.saved_results[0])

    batch = fit_all_q_from_current_with_adoption(
        project,
        manual.adopted_draft,
        anchor_group_index=2,
        current_fit=manual.fit_result,
    )
    info = ManualFitReadinessDiagnostic(
        ManualFitDiagnosticCode.AMBIGUOUS_SEED_USED_TARGET_START,
        DiagnosticSeverity.INFO,
        "Synthetic shared-slot fallback",
        3,
    )
    error = ManualFitReadinessDiagnostic(
        ManualFitDiagnosticCode.INVALID_BOUNDS,
        DiagnosticSeverity.ERROR,
        "Synthetic blocked configuration",
        1,
    )
    points = batch.snapshot.result.points
    batch_snapshot = _issue_unified_result(
        replace(
            batch.snapshot.result,
            points=(
                QResult(
                    MultiQFitOutcome(
                        0, MultiQFitStatus.FAILED, error_message="Synthetic failure"
                    )
                ),
                QResult(
                    MultiQFitOutcome(1, MultiQFitStatus.BLOCKED, diagnostics=(error,))
                ),
                points[2],
                replace(
                    points[3], outcome=replace(points[3].outcome, diagnostics=(info,))
                ),
                QResult(MultiQFitOutcome(4, MultiQFitStatus.EXCLUDED)),
            ),
        )
    )
    work = append_saved_result(work, "Batch", batch_snapshot)
    work = set_current_result(work, batch.snapshot, draft=batch.adopted_draft)
    modified_draft = batch.adopted_draft.with_model(0, None)
    work = update_working_draft(work, modified_draft)
    work, _ = fresh_analysis(work, modified_draft)

    candidate = StandardModelCandidate(2, BackgroundModel.CONSTANT)
    evidence = CandidateFitResult(
        candidate,
        fit_standard_candidate(
            context.prepared_resolution, context.selection, 2, candidate
        ),
    )
    evaluation = _single_q_auto_outcome(context, (evidence,), most_recommended=evidence)
    auto = adopt_single_q_auto_fit_candidate(project, draft, evaluation, evidence)
    assert auto.adopted_draft is not None and auto.snapshot is not None
    work = set_current_result(work, auto.snapshot, draft=auto.adopted_draft)
    work, active = swap_current_lorentzian_positions(work, auto.adopted_draft, 2, 1, 2)
    assert work.current is not None
    work = append_saved_result(work, "Auto", work.current)
    assert data.q_bins is not None
    return ProjectDocument(
        "Displayed name",
        project,
        (
            DocumentDataset("resolution", "Resolution", 1, None, None),
            DocumentDataset("sample", "Sample", 0, "missing-synthetic.txt", mask),
        ),
        (DocumentQMethod("From sample", data.q_bins),),
        (DocumentFitting("sample", active, work),),
        (DocumentPreservedSource("sample", data),),
    )


def _small_document() -> ProjectDocument:
    project, sample, resolution = configured_project(q_values=(0.5, 0.75))
    model = ManualModelState(
        background=BackgroundModel.CONSTANT, b0=ManualParameterIntent(1.0)
    )
    draft = open_manual_fit_draft(project, sample).with_model(0, model)
    outcome = run_and_adopt_manual_fit(project, draft, 0)
    assert outcome.snapshot is not None and outcome.adopted_draft is not None
    state = set_working_method(FittingWorkspaceState(), capture_fitting_method(model))
    state = save_working_method(state, "Recipe")
    state = set_current_result(state, outcome.snapshot, draft=outcome.adopted_draft)
    state = save_current_result_as(state, "Synthetic Result")
    return ProjectDocument(
        "Synthetic Project",
        project,
        tuple(
            DocumentDataset(value.dataset_id, value.dataset_id, index, None, None)
            for index, value in enumerate((sample, resolution))
        ),
        fittings=(DocumentFitting(sample.dataset_id, outcome.adopted_draft, state),),
    )


def _contents(path: Path) -> dict[str, bytes]:
    with ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_contents(path: Path, contents: dict[str, bytes]) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for key, value in contents.items():
            archive.writestr(key, value)


def _assert_exact_round_trip(
    path: Path, original: ProjectDocument, restored: ProjectDocument
) -> None:
    before = _contents(path)
    after_path = save_project(path.with_name("reopened.ezqens"), restored)
    after = _contents(after_path)
    assert tuple(before) == tuple(after)
    assert tuple(before)[:2] == ("manifest.json", "document.json")
    for member in tuple(before)[2:]:
        # NPY bytes include signed zeros, nonfinite bit patterns, dtype and shape.
        assert before[member] == after[member]
    assert (
        before["document.json"].replace(
            original.project.project_id.encode(), restored.project.project_id.encode()
        )
        == after["document.json"]
    )


def _statuses(document: ProjectDocument) -> tuple[tuple[ResultDisplayStatus, ...], ...]:
    fitting = document.fittings[0]
    sample = document.project.datasets[0]
    contexts = resolve_manual_fit_contexts(document.project, sample)
    work = fitting.workspace
    views = [
        replace(work, active_item=item, untitled=None) for item in work.saved_results
    ]
    if work.untitled is not None:
        views.append(work)
    return tuple(
        tuple(
            result_q_display_status(
                view, active_manual_draft(view, fitting.draft), i, ctx.context
            )
            for i, ctx in enumerate(contexts)
        )
        for view in views
    )


def test_populated_project_round_trip(
    tmp_path: Path, populated_document: ProjectDocument
) -> None:
    original = populated_document
    path = save_project(tmp_path / "exact-name", original)
    assert path.name == "exact-name"
    restored = open_project(path)
    another = open_project(path)
    assert (
        len(
            {
                original.project.project_id,
                restored.project.project_id,
                another.project.project_id,
            }
        )
        == 3
    )
    assert (
        restored.project.datasets[0].dataset is not another.project.datasets[0].dataset
    )
    _assert_exact_round_trip(path, original, restored)
    assert _statuses(restored) == _statuses(original)
    assert restored.name != restored.project.name
    assert tuple(item.dataset_id for item in restored.datasets) == (
        "resolution",
        "sample",
    )
    sample = restored.project.datasets[0]
    assert restored.q_methods[0].q_bins is sample.dataset.q_bins
    assert restored.preserved_sources[0].dataset is sample.dataset
    assert restored.datasets[1].auto_mask is not None
    assert (
        restored.datasets[1].auto_mask.selection
        is restored.project.fitting_selections[0].selection
    )
    assert not sample.dataset.spectra[0].energy.flags.writeable
    assert np.isnan(sample.dataset.spectra[0].uncertainty[0])
    fitting = restored.fittings[0]
    work = fitting.workspace
    assert work.active_item is work.untitled and work.untitled is not None
    assert work.current is work.saved_results[2].snapshot
    assert work.working_method is work.saved_methods[0].method
    assert work.saved_results[0].name == "Renamed Manual" and work.saved_results[0].best
    assert work.saved_results[0].modified and work.saved_results[0].has_draft_edits
    assert work.current_result is not None
    point = work.current_result.point(2)
    assert point.working_state is fitting.draft.setup(2).model
    assert point.fit_result is not None and point.fit_result.context_binding is not None
    binding = point.fit_result.context_binding
    assert binding.selection.dataset is sample.dataset
    assert binding.prepared_resolution.sample_dataset is sample.dataset
    assert point.candidate == StandardModelCandidate(2, BackgroundModel.CONSTANT)
    assert point.numbering_marks == (NumberingMark.POSITION_SWAP,)
    assert (
        work.saved_results[1].result.point(3).outcome.diagnostics[0].severity
        is DiagnosticSeverity.INFO
    )
    assert MultiQFitStatus.NOT_RUN in {
        p.status for p in work.saved_results[0].result.points
    }
    quantities = []
    for doc, prefix in ((original, "before"), (restored, "after")):
        entry = doc.project.datasets[0]
        assert entry.dataset.q_bins is not None
        state = doc.fittings[0].workspace
        item = state.active_item
        assert item is not None and state.current is not None
        contexts = tuple(
            value.context for value in resolve_manual_fit_contexts(doc.project, entry)
        )
        derived = derive_result_in_context(
            state.current, entry.dataset.q_bins, contexts
        )
        quantities.append(
            tuple(
                (
                    point.lorentzians,
                    None
                    if point.eisf is None
                    else (
                        point.eisf.value,
                        point.eisf.standard_error,
                        point.eisf.uncertainty_status,
                    ),
                )
                for point in derived.points
            )
        )
        export_data(
            doc.project,
            entry,
            tmp_path / f"{prefix}-data",
            dataset_name="Sample",
            resolution_name="Resolution",
            workspace=state,
            item=item,
        )
        export_parameters(
            doc.project,
            entry,
            tmp_path / f"{prefix}-parameters",
            dataset_name="Sample",
            resolution_name="Resolution",
            workspace=state,
            item=item,
        )
    assert quantities[0] == quantities[1]

    def lines(path: Path) -> list[bytes]:
        return [
            line
            for line in path.read_bytes().splitlines()
            if not line.startswith(b"#Export time:")
        ]

    for kind in ("data", "parameters"):
        assert lines(tmp_path / f"before-{kind}") == lines(tmp_path / f"after-{kind}")


def test_stale_fit_can_become_current_again_after_open(tmp_path: Path) -> None:
    document = _small_document()
    sample = document.project.datasets[0]
    old_selection = document.project.fitting_selections[0].selection
    changed = old_selection.with_group_range(0, lower_energy=-0.3, upper_energy=0.3)
    stale = replace(
        document, project=commit_fitting_selection(document.project, sample, changed)
    )
    restored = open_project(save_project(tmp_path / "stale", stale))
    assert (
        _statuses(stale)
        == _statuses(restored)
        == (
            (
                ResultDisplayStatus.NEEDS_FIT,
                ResultDisplayStatus.NOT_FITTED,
            ),
        )
    )
    point = restored.fittings[0].workspace.saved_results[0].result.point(0)
    assert point.fit_result is not None and point.fit_result.context_binding is not None
    fixed = replace(
        restored,
        project=commit_fitting_selection(
            restored.project,
            restored.project.datasets[0],
            point.fit_result.context_binding.selection,
        ),
    )
    assert _statuses(fixed) == _statuses(document)


def test_app_version_does_not_gate_open_but_repreparation_is_per_q(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    populated_document: ProjectDocument,
) -> None:
    path = save_project(tmp_path / "version", populated_document)
    content = _contents(path)
    manifest = json.loads(content["manifest.json"])
    manifest["app_version"] = "900.0.0"
    content["manifest.json"] = json.dumps(manifest).encode()
    _write_contents(path, content)
    old_status = _statuses(populated_document)
    assert _statuses(open_project(path)) == old_status

    def prepare_changed(
        sample: ReducedDataset, resolution: ReducedDataset
    ) -> PreparedResolution:
        # A small numerical kernel difference still satisfies normalization
        # validation but is not the exact fit-time Resolution at Q2.
        prepared = prepare_measured_resolution(sample, resolution)
        items = list(prepared.spectra)
        items[2] = replace(
            items[2],
            normalization_factor=float(
                np.nextafter(items[2].normalization_factor, np.inf)
            ),
        )
        return replace(prepared, spectra=tuple(items))

    monkeypatch.setattr(project_core, "prepare_measured_resolution", prepare_changed)
    reopened = open_project(path)
    new_status = _statuses(reopened)
    assert any(row[2] is ResultDisplayStatus.FITTED_CURRENT for row in old_status)
    assert new_status == tuple(
        (*row[:2], ResultDisplayStatus.NEEDS_FIT, *row[3:]) for row in old_status
    )
    assert ResultDisplayStatus.FITTED_CURRENT in new_status[1][3:]


@pytest.mark.parametrize("role_retired", [False, True])
def test_retired_fittings_round_trip_and_editable_validation(
    tmp_path: Path,
    role_retired: bool,
) -> None:
    original = _small_document()
    session = original.fittings[0]
    workspace, draft = fresh_analysis(
        session.workspace, session.draft, discard_untitled=True
    )
    dataset = original.project.datasets[0]
    if role_retired:
        role = SpectrumRole.RESOLUTION
        replacement = replace(
            dataset.dataset,
            role=role,
            spectra=tuple(
                replace(spectrum, role=role) for spectrum in dataset.dataset.spectra
            ),
        )
    else:
        replacement = replace(
            dataset.dataset,
            spectra=dataset.dataset.spectra[:1],
            q_bins=QBins.from_q_values((0.5,)),
        )
    project, _ = replace_project_dataset(original.project, dataset, replacement)
    editable = replace(session, workspace=workspace, draft=draft)
    with pytest.raises(ValueError, match="Editable fitting requires a current Sample"):
        replace(original, project=project, fittings=(editable,))
    retired = replace(
        original, project=project, fittings=(replace(editable, editing_retired=True),)
    )
    path = save_project(tmp_path / "retired", retired)
    opened = open_project(path)
    _assert_exact_round_trip(path, retired, opened)
    archived = opened.fittings[0]
    assert archived.editing_retired and len(archived.draft.setups) == 2
    assert archived.workspace.current is None
    assert (
        archived.workspace.working_method is archived.workspace.saved_methods[0].method
    )
    entry = archived.workspace.saved_results[0]
    assert entry.result.sample_identity == (opened.project.project_id, "sample")
    assert entry.draft_states is not None
    assert entry.draft_states[0] is entry.result.point(0).working_state


@pytest.mark.parametrize(
    "fault",
    [
        "future-version",
        "unknown-version",
        "format",
        "missing",
        "extra",
        "object-array",
        "dtype",
        "type",
        "reference",
        "constructor",
        "truncated",
    ],
)
def test_rejects_malformed_project(tmp_path: Path, fault: str) -> None:
    path = save_project(tmp_path / "broken", _small_document())
    contents = _contents(path)
    manifest = json.loads(contents["manifest.json"])
    document = json.loads(contents["document.json"])
    if fault == "future-version":
        manifest["format_version"] = 2
    elif fault == "unknown-version":
        manifest["format_version"] = True
    elif fault == "format":
        manifest["format"] = "not-ezqens"
    elif fault == "missing":
        del contents["arrays/0.npy"]
    elif fault == "extra":
        contents["extra"] = b"unexpected"
    elif fault in ("object-array", "dtype"):
        buffer = io.BytesIO()
        np.save(
            buffer,
            np.array([None], dtype=object)
            if fault == "object-array"
            else np.array([1], dtype=np.float32),
            allow_pickle=True,
        )
        contents["arrays/0.npy"] = buffer.getvalue()
    elif fault == "type":
        document["objects"][0]["type"] = "Unknown"
    elif fault == "reference":
        document["root"]["ref"] = 99999
    elif fault == "constructor":
        document["objects"][0]["fields"]["name"] = ""
    contents["manifest.json"] = json.dumps(manifest).encode()
    contents["document.json"] = json.dumps(document).encode()
    _write_contents(path, contents)
    if fault == "truncated":
        path.write_bytes(path.read_bytes()[:30])
    with pytest.raises(ProjectFileError) as failure:
        open_project(path)
    assert failure.value.__cause__ is not None
    if fault in ("future-version", "unknown-version"):
        assert "newer or unknown ezQENS file format" in str(failure.value)


@pytest.mark.parametrize(
    ("changes", "missing", "message"),
    [
        ({}, "app_version", "Invalid fields for Project manifest"),
        ({"extra": None}, None, "Invalid fields for Project manifest"),
        ({"format": 1}, None, "This file is not an ezQENS project"),
        ({"format_version": True}, None, "newer or unknown ezQENS file format"),
        ({"format_version": "1"}, None, "newer or unknown ezQENS file format"),
        ({"format_version": 1.0}, None, "newer or unknown ezQENS file format"),
        (
            {"format_version": 2, "extra": None},
            None,
            "newer or unknown ezQENS file format",
        ),
        ({"app_version": ""}, None, "app_version must be a non-empty string"),
        ({"app_version": 1}, None, "app_version must be a non-empty string"),
        ({"saved_at": 1}, None, "saved_at must be a timezone-aware"),
        (
            {"saved_at": "2026-12-01T10:00:00"},
            None,
            "saved_at must be a timezone-aware",
        ),
        ({"saved_at": "bad date"}, None, "saved_at must be a timezone-aware"),
    ],
)
def test_manifest_validation(
    tmp_path: Path, changes: dict[str, object], missing: str | None, message: str
) -> None:
    path = save_project(tmp_path / "manifest.ezqens", _small_document())
    contents = _contents(path)
    manifest = json.loads(contents["manifest.json"])
    manifest.update(changes)
    if missing is not None:
        del manifest[missing]
    contents["manifest.json"] = json.dumps(manifest).encode()
    _write_contents(path, contents)
    with pytest.raises(ProjectFileError, match=message):
        open_project(path)


_FIELD_CASES = [
    ("SavedFittingMethod", "name", 23),
    ("DocumentDataset", "source_order", True),
    ("DocumentDataset", "source_order", 1.0),
    ("FitStatistics", "chi_square", True),
    ("FitStatistics", "chi_square", "1.0"),
    ("DocumentFitting", "editing_retired", 0),
    ("Spectrum", "role", {"enum": "DiagnosticSeverity", "value": "info"}),
    ("SavedFittingMethod", "method", "wrong-record"),
    ("SavedFittingMethod", "method", None),
    ("FitProvenance", "model_energy_bounds", {"tuple": [1.0]}),
    ("FittingMethod", "parameters", {"tuple": [1]}),
    ("FittingSelection", "manual_exclusion_masks", "float-array"),
]


@pytest.mark.parametrize(("record", "field", "encoded"), _FIELD_CASES)
def test_field_type_rejected_before_construction(
    tmp_path: Path,
    record: str,
    field: str,
    encoded: object,
) -> None:
    path = save_project(tmp_path / "field.ezqens", _small_document())
    contents = _contents(path)
    document = json.loads(contents["document.json"])
    rows = document["objects"]
    attrs = next(row["fields"] for row in rows if row.get("type") == record)
    if encoded == "wrong-record":
        encoded = {
            "ref": next(
                i for i, row in enumerate(rows) if row.get("type") == "ManualFitDraft"
            )
        }
    elif encoded == "float-array":
        energy_ref = next(
            row["fields"]["energy"] for row in rows if row.get("type") == "Spectrum"
        )
        encoded = {"tuple": [energy_ref]}
    if isinstance(encoded, dict) and "tuple" in encoded:
        attrs[field] = {"ref": len(rows)}
        rows.append(encoded)
    else:
        attrs[field] = encoded
    contents["document.json"] = json.dumps(document).encode()
    _write_contents(path, contents)
    with pytest.raises(
        ProjectFileError, match=rf"Invalid value for Project field {record}\.{field}"
    ):
        open_project(path)


def test_integer_in_float_field_opens_and_resaves_as_integer(tmp_path: Path) -> None:
    path = save_project(tmp_path / "numeric.ezqens", _small_document())
    contents = _contents(path)
    table = json.loads(contents["document.json"])
    stats = next(
        row["fields"] for row in table["objects"] if row.get("type") == "FitStatistics"
    )
    stats["chi_square"] = 3
    contents["document.json"] = json.dumps(table).encode()
    _write_contents(path, contents)
    reopened = open_project(path)
    fit = reopened.fittings[0].workspace.saved_results[0].result.point(0).fit_result
    assert fit is not None
    assert type(fit.statistics.chi_square) is int and fit.statistics.chi_square == 3
    again = open_project(save_project(path, reopened))
    fit = again.fittings[0].workspace.saved_results[0].result.point(0).fit_result
    assert fit is not None and type(fit.statistics.chi_square) is int


def test_bad_live_field_cannot_replace_existing_file(tmp_path: Path) -> None:
    document = _small_document()
    path = save_project(tmp_path / "existing.ezqens", document)
    original = path.read_bytes()
    fitting = document.fittings[0]
    invalid_method = replace(fitting.workspace.saved_methods[0], name=cast(str, 23))
    workspace = replace(fitting.workspace, saved_methods=(invalid_method,))
    invalid = replace(document, fittings=(replace(fitting, workspace=workspace),))
    with pytest.raises(
        ValueError, match=r"Invalid value for Project field SavedFittingMethod\.name"
    ):
        save_project(path, invalid)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_all_allowlisted_fields_compile() -> None:
    records = tuple(codec._RECORDS.values())
    for cls in records:
        # Compilation recurses into containers and rejects unlisted records/enums.
        assert codec._field_checks(cls.__name__).keys() == {
            field.name for field in fields(cls) if field.init
        }
        assert all(cls is other or not issubclass(cls, other) for other in records)


@pytest.mark.parametrize("hint", [list[int], frozenset[str], int | str, np.ndarray])
def test_unsupported_field_hint_cannot_compile(hint: object) -> None:
    with pytest.raises(TypeError, match="Unsupported Project field hint"):
        codec._compile_check(hint)


def test_frozenset_field_rejects_non_integer_members(
    tmp_path: Path,
    populated_document: ProjectDocument,
) -> None:
    path = save_project(tmp_path / "set.ezqens", populated_document)
    contents = _contents(path)
    table = json.loads(contents["document.json"])
    mask = next(
        row["fields"] for row in table["objects"] if row.get("type") == "AutoMaskState"
    )
    table["objects"][mask["manual_boundary_groups"]["ref"]]["frozenset"] = [True]
    contents["document.json"] = json.dumps(table).encode()
    _write_contents(path, contents)
    with pytest.raises(
        ProjectFileError,
        match=r"Invalid value for Project field AutoMaskState\.manual_boundary_groups",
    ):
        open_project(path)


def test_array_nodes_preserve_aliases_without_merging_equal_arrays() -> None:
    array = np.array([1.0, np.nan])
    encoder = codec._Encoder()
    root = encoder.value((array, array.copy(), array))
    assert len(encoder.arrays) == 1
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        with archive.open("arrays/0.npy", "w") as member:
            np.save(member, encoder.arrays[0], allow_pickle=False)
    with ZipFile(buffer) as archive:
        restored = codec._Decoder(encoder.rows, archive).value(root)
    assert isinstance(restored, tuple)
    first, second, alias = restored
    assert first is alias and first is not second
    assert not first.flags.writeable and not second.flags.writeable
    np.testing.assert_array_equal(first, second)


def test_fixed_clock_produces_identical_zip_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = datetime(2026, 12, 1, 13, tzinfo=UTC)
    monkeypatch.setattr(codec, "_now", lambda: clock)
    document = _small_document()
    first = save_project(tmp_path / "first.ezqens", document)
    second = save_project(tmp_path / "second.ezqens", document)
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert all(
            item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist()
        )
        assert all(item.compress_type == ZIP_DEFLATED for item in archive.infolist())
        assert (
            json.loads(archive.read("manifest.json"))["saved_at"] == clock.isoformat()
        )


@pytest.mark.parametrize(
    "filename",
    [
        "dave_rich_metadata.dat",
        "mantid_xye_blocks.txt",
        "single_valid.csv",
        "wide_multiple_pairs.txt",
    ],
)
def test_imported_dataset_opens_under_strict_types(
    tmp_path: Path, filename: str
) -> None:
    source = Path(__file__).parent / "fixtures" / "reduced_data" / filename
    data = import_reduced_data(source, role=SpectrumRole.SAMPLE)
    project, entry = add_project_dataset(create_project("Imported"), data)
    document = ProjectDocument(
        "Imported",
        project,
        (DocumentDataset(entry.dataset_id, filename, 0, str(source), None),),
    )
    saved = save_project(tmp_path / "imported.ezqens", document)
    _assert_exact_round_trip(saved, document, open_project(saved))


def test_atomic_save_failure_keeps_existing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _small_document()
    path = save_project(tmp_path / "existing.ezqens", document)
    original = path.read_bytes()

    def fail(_temporary: Path, _destination: Path | str) -> Path:
        raise OSError("Synthetic replace failure")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="Synthetic replace failure"):
        save_project(path, replace(document, name="Replacement"))
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_golden_v1_project(tmp_path: Path) -> None:
    assert PROJECT_SUFFIX == ".ezqens"
    path = Path(__file__).parent / "fixtures" / "project_v1.ezqens"
    original = open_project(path)
    assert original.name == "Synthetic Project"
    assert len(original.datasets) == 2 and len(original.fittings) == 1
    workspace = original.fittings[0].workspace
    assert workspace.active_item is workspace.saved_results[0]
    assert _statuses(original) == (
        (ResultDisplayStatus.FITTED_CURRENT, ResultDisplayStatus.NOT_FITTED),
    )
    copy = save_project(tmp_path / "golden.ezqens", original)
    _assert_exact_round_trip(copy, original, open_project(copy))
