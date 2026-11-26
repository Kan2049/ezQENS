"""Native-widget export routing over real workflow Results and temporary files."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QTreeWidgetItem, QWidget
from test_gui_slice3_manual_fit import _resolution, _sample, _set_runnable_background
from test_gui_unified_result import _respond

import ezqens.gui.dialogs as dialogs
from ezqens.gui import MainWindow, create_application
from ezqens.gui.dialogs import DialogChoice
from ezqens.gui.export_gui import (
    ExportDialog,
    ExportFile,
    ExportTarget,
    choose_destinations,
)
from ezqens.gui.main_window import ManualFitSession
from ezqens.gui.workspace import (
    DATASET_ID_ROLE,
    ITEM_KIND_ROLE,
    SAVED_RESULT_ENTRY_ROLE,
    DatasetState,
    ProjectState,
)
from ezqens.workflow import (
    MultiQConstraintTransferPolicy,
    SavedFitResult,
    export_data,
    run_single_q_auto_fit,
    save_current_result_as,
    set_best_saved_result,
)


@dataclass
class Case:
    window: MainWindow
    project: ProjectState
    sample: DatasetState
    resolution: DatasetState
    settings: QSettings

    @property
    def session(self) -> ManualFitSession:
        return self.window._manual_sessions[
            (self.project, self.sample.workflow_dataset_id)
        ]

    def fit(self, group: int = 0) -> None:
        self.window.show_manual_fit(self.project, self.sample)
        self.window.dataset_view.set_current_group(group)
        _set_runnable_background(self.window)
        self.window._run_manual_fit()
        result = self.session.result_workspace.current_result
        assert result is not None and result.point(group).fit_result is not None

    def save_as(self, name: str) -> SavedFitResult:
        self.session.result_workspace = save_current_result_as(
            self.session.result_workspace, name
        )
        self.window.workspace.refresh_dataset_analysis(self.project)
        return self.session.result_workspace.saved_results[-1]

    def row(self, item: DatasetState | SavedFitResult) -> QTreeWidgetItem:
        return next(
            row
            for row in self.window.workspace.tree.findItems(
                "", Qt.MatchFlag.MatchContains | Qt.MatchFlag.MatchRecursive
            )
            if (
                row.data(0, ITEM_KIND_ROLE) == "dataset"
                and row.data(0, DATASET_ID_ROLE) == item.workflow_dataset_id
                if isinstance(item, DatasetState)
                else row.data(0, SAVED_RESULT_ENTRY_ROLE) is item
            )
        )

    def menu(self, item: DatasetState | SavedFitResult) -> QMenu:
        menu = self.window.workspace._create_context_menu(self.row(item))
        assert menu is not None
        return menu

    def click(
        self,
        item: DatasetState | SavedFitResult,
        modifier: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> None:
        tree = self.window.workspace.tree
        row = self.row(item)
        tree.scrollToItem(row)
        QApplication.processEvents()
        QTest.mouseClick(
            tree.viewport(),
            Qt.MouseButton.LeftButton,
            modifier,
            tree.visualItemRect(row).center(),
        )


@pytest.fixture
def case(tmp_path: Path, qt_slot_errors: list[BaseException]) -> Iterator[Case]:
    app = create_application(["gui-export-tests"])
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    window = MainWindow(export_settings=settings)
    project = window.workspace.new_project()
    sample = window.workspace.add_dataset(
        project,
        replace(_sample(), source_reference="Sample"),
        source_path=tmp_path / "input" / "source.dat",
    )
    resolution = window.workspace.add_dataset(
        project, replace(_resolution(sample.dataset), source_reference="Kernel: A")
    )
    assert window.open_dataset(project, sample)
    assert window.apply_resolution_for_sample(project, sample, resolution)
    window.show()
    app.processEvents()
    yield Case(window, project, sample, resolution, settings)
    window.close()
    app.processEvents()
    assert not qt_slot_errors


def _action(menu: QMenu, name: str) -> QAction:
    return next(action for action in menu.actions() if action.text() == name)


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    """Capture workflow prompts, leaving native selection under each test's control."""

    captured: list[tuple[str, str, str]] = []

    def choose(
        _parent: QWidget | None,
        title: str,
        message: str,
        choices: tuple[DialogChoice, ...],
        *,
        cancel_value: str,
    ) -> str:
        default = next(choice for choice in choices if choice.default)
        captured.append((title, message, default.text))
        return default.value

    monkeypatch.setattr(dialogs, "choose_dialog", choose)
    return captured


def _save_dialog(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def choose(
        _parent: QWidget, _title: str, default: str, filter_: str
    ) -> tuple[str, str]:
        calls.append((default, filter_))
        return str(path), filter_

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    return calls


def _inspect_export(
    window: MainWindow, inspect: Callable[[ExportDialog], None]
) -> None:
    def check() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, ExportDialog)
        try:
            inspect(dialog)
        finally:
            dialog.reject()

    QTimer.singleShot(0, check)
    QTest.mouseClick(window.workspace.export_button, Qt.MouseButton.LeftButton)


def test_export_visibility_and_untitled_fallback(case: Case) -> None:
    window = case.window
    view_button = window.workspace.export_button
    window.show_manual_fit(case.project, case.sample)
    _set_runnable_background(window)
    assert not _action(case.menu(case.sample), "Export Parameters…").isEnabled()
    assert view_button.isHidden() and not window.export_action.isEnabled()
    case.fit()
    assert view_button.isVisible() and window.export_action.isEnabled()
    assert _action(case.menu(case.sample), "Export Parameters…").isEnabled()

    def inspect(dialog: ExportDialog) -> None:
        targets = dialog.selected_targets
        assert (
            len(targets) == 1
            and targets[0].item is case.session.result_workspace.untitled
        )
        row = next(row for target, row in dialog.rows if target is targets[0])
        assert row.text(0) == "Untitled *" and row.font(0).italic()
        assert dialog.file_count_label.text() == "2 files"

    _inspect_export(window, inspect)
    entry = case.save_as("Fit")
    assert view_button.isVisible() and window.export_action.isEnabled()
    _respond(("Delete Result", "Delete Result"))
    _action(case.menu(entry), "Delete Result").trigger()
    assert view_button.isHidden() and not window.export_action.isEnabled()


def test_dialog_mirrors_workspace_and_counts_checked_leaves(case: Case) -> None:
    window = case.window
    case.fit()
    case.save_as("First")
    case.save_as("Second")
    session = case.session
    session.result_workspace = set_best_saved_result(
        session.result_workspace, session.result_workspace.saved_results[0]
    )
    case.fit(1)  # Modify Second.
    first, second = session.result_workspace.saved_results
    q_bins = case.sample.dataset.q_bins
    assert q_bins is not None
    window.workspace.save_q_method(case.project, q_bins, name="Hidden Method")
    window.workspace.new_project()
    case.click(first, Qt.KeyboardModifier.ControlModifier)
    case.click(second, Qt.KeyboardModifier.ShiftModifier)
    checked = Qt.CheckState.Checked
    unchecked = Qt.CheckState.Unchecked
    partial = Qt.CheckState.PartiallyChecked

    def inspect(dialog: ExportDialog) -> None:
        assert dialog.tree.topLevelItemCount() == 1
        root = dialog.tree.topLevelItem(0)
        assert root is not None and root.text(0) == case.project.name
        assert root.childCount() == 2
        resolution, sample = root.child(0), root.child(1)
        assert resolution is not None and resolution.text(1) == "Resolution"
        assert sample is not None and sample.text(1) == "Sample"
        assert sample.childCount() == 2  # A fitted saved entry is not an Untitled.
        a, b = sample.child(0), sample.child(1)
        assert a is not None and b is not None
        for entry, row in ((first, a), (second, b)):
            assert (row.text(0), row.text(1)) == (
                case.row(entry).text(0),
                case.row(entry).text(1),
            )
        assert a.text(0) == "★ First" and b.text(0) == "Second *"
        assert sample.checkState(0) == checked
        assert root.checkState(0) == partial
        assert dialog.file_count_label.text() == "4 files"
        root.setCheckState(0, checked)
        assert all(row.checkState(0) == checked for _, row in dialog.rows)
        assert dialog.file_count_label.text() == "5 files"
        a.setCheckState(0, unchecked)
        assert root.checkState(0) == sample.checkState(0) == partial
        assert b.checkState(0) == resolution.checkState(0) == checked
        sample.setCheckState(0, checked)
        assert a.checkState(0) == b.checkState(0) == checked
        dialog.data_checkbox.setChecked(False)
        assert dialog.file_count_label.text() == "2 files"
        dialog.parameters_checkbox.setChecked(False)
        assert dialog.file_count_label.text() == "0 files"
        assert not dialog.export_button.isEnabled()
        dialog.data_checkbox.setChecked(True)
        assert dialog.file_count_label.text() == "3 files"

    _inspect_export(window, inspect)


def _body(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text().splitlines()
        if not line.startswith("#Export time:")
    ]


def test_file_menu_exports_both_types_for_exactly_the_selected_results(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    first, second, active = (case.save_as(name) for name in ("A", "B", "C"))
    case.click(first, Qt.KeyboardModifier.ControlModifier)
    case.click(second, Qt.KeyboardModifier.ShiftModifier)
    remember = tmp_path / "remembered"
    remember.mkdir()
    (tmp_path / "input").mkdir()
    case.settings.setValue("export/last_directory", str(remember))
    calls: list[str] = []

    def folder(_parent: QWidget, _title: str, default: str) -> str:
        calls.append(default)
        return str(tmp_path)

    def accept() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, ExportDialog)
        try:
            assert dialog.file_count_label.text() == "4 files"
            QTest.mouseClick(dialog.export_button, Qt.MouseButton.LeftButton)
        finally:
            if dialog.isVisible():
                dialog.reject()

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", folder)
    QTimer.singleShot(0, accept)
    case.window.export_action.trigger()
    assert calls == [str(remember)]
    assert case.session.result_workspace.active_item is active
    assert {path.name for path in tmp_path.glob("*.dat")} == {
        "Sample_A_fit.dat",
        "Sample_A_parameters.dat",
        "Sample_B_fit.dat",
        "Sample_B_parameters.dat",
    }


def test_exact_non_open_result_and_single_default(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    case.save_as('A/\\:*?"<>|\t. ')
    case.fit(1)
    active = case.save_as("B")
    first = case.session.result_workspace.saved_results[0]
    window = case.window
    path = tmp_path / "asked"
    (tmp_path / "input").mkdir()
    calls = _save_dialog(monkeypatch, path)
    _action(case.menu(first), "Export Data…").trigger()
    actual = path.with_suffix(".dat")
    assert calls == [
        (
            str(tmp_path / "input" / f"Sample_A{'_' * 10}_fit.dat"),
            "Tab-separated data (*.dat)",
        )
    ]
    workflow = window._workflow_project_for(case.project)
    dataset = window._workflow_dataset(workflow, case.sample)
    state = case.session.result_workspace
    assert state.active_item is active
    for entry in (first, active):
        direct = export_data(
            workflow,
            dataset,
            tmp_path / f"direct-{id(entry)}.dat",
            dataset_name=case.sample.name,
            resolution_name=case.resolution.name,
            workspace=state,
            item=entry,
        )
        assert (_body(actual) == _body(direct)) is (entry is first)
    assert case.settings.value("export/last_directory") == str(tmp_path)


@pytest.mark.parametrize("batch", (False, True))
@pytest.mark.parametrize(
    ("has_source_directory", "inaccessible"),
    ((False, False), (True, False), (True, True)),
)
def test_unavailable_remembered_export_directory_falls_back(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch: bool,
    has_source_directory: bool,
    inaccessible: bool,
) -> None:
    remembered = tmp_path / "remembered"
    remembered.mkdir()
    case.settings.setValue("export/last_directory", str(remembered))
    if inaccessible:
        is_dir = Path.is_dir

        def check_directory(path: Path) -> bool:
            if path == remembered:
                raise PermissionError("parent directory is inaccessible")
            return is_dir(path)

        monkeypatch.setattr(Path, "is_dir", check_directory)
    else:
        remembered.rmdir()
    source = case.sample.source_path
    assert source is not None
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    if has_source_directory:
        source.parent.mkdir()
    expected = source.parent if has_source_directory else home

    defaults: list[str] = []

    def folder(_parent: QWidget, _title: str, default: str) -> str:
        defaults.append(default)
        return ""

    def save(
        parent: QWidget, title: str, default: str, filter_: str
    ) -> tuple[str, str]:
        return folder(parent, title, default), filter_

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", folder)
    files: tuple[ExportFile, ...] = (
        ExportFile(ExportTarget(case.project, case.sample), False),
    )
    if batch:
        files += (ExportFile(ExportTarget(case.project, case.resolution), False),)
    assert choose_destinations(case.window, files, case.settings) is None
    assert defaults == [str(expected if batch else expected / "Sample_data.dat")]


@pytest.mark.parametrize("choice", ("save", "cancel", "cancel-name"))
def test_unsaved_batch_save_or_cancel_atomically(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    window = case.window
    case.fit()
    case.save_as("Existing")
    case.fit(1)
    window._fresh_workspace_dataset(case.project, case.sample)
    case.fit()
    before = case.session.result_workspace
    assert before.saved_results[0].modified_copy is not None
    assert before.untitled is not None and before.untitled.has_result
    chosen: list[str] = []

    def folder(_parent: QWidget, _title: str, path: str) -> str:
        chosen.append(path)
        return str(tmp_path)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", folder)
    steps: list[tuple[str, str | tuple[str, ...]]] = [
        ("Unsaved Results", "Cancel" if choice == "cancel" else "Save and Export")
    ]
    if choice != "cancel":
        steps.append(
            (
                "Save Results As",
                ("Named",) if choice == "save" else "Cancel",
            )
        )
    messages = _respond(*steps)
    _action(case.menu(case.sample), "Export Data…").trigger()
    assert any(
        "Sample · Existing *" in message and "Sample · Untitled" in message
        for message in messages
    )
    if choice != "save":
        assert case.session.result_workspace is before and not chosen
        assert not tuple(tmp_path.glob("*.dat"))
    else:
        state = case.session.result_workspace
        assert state.untitled is None and state.active_item is state.saved_results[-1]
        assert state.saved_results[0].modified_copy is None
        assert state.saved_results[0].result.fitted_count == 2
        assert state.saved_results[1].name == "Named"
        assert {p.name for p in tmp_path.glob("*.dat")} == {
            "Sample_Existing_fit.dat",
            "Sample_Named_fit.dat",
        }


@pytest.mark.parametrize("batch", (False, True))
@pytest.mark.parametrize("with_resolution", (False, True))
@pytest.mark.parametrize("proceed", (False, True))
def test_measured_notice_and_resolution_export(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch: bool,
    with_resolution: bool,
    proceed: bool,
) -> None:
    window = case.window
    raw = window.workspace.add_dataset(
        case.project, replace(_sample(), source_reference="Raw")
    )
    if with_resolution:
        assert window.apply_resolution_for_sample(case.project, raw, case.resolution)
    default = tmp_path / "single.dat"
    calls = _save_dialog(monkeypatch, default)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    messages = _respond(
        ("Export Measured Data Only", "Continue" if proceed else "Cancel")
    )
    if batch:
        window._export_workspace_rows(case.project, (raw, case.sample), (), False)
        assert any("These Samples" in message for message in messages)
    else:
        _action(case.menu(raw), "Export Data…").trigger()
        assert any("Raw has no fit Result" in message for message in messages)
    assert any("no Resolution applied" in message for message in messages) is (
        not with_resolution
    )
    if proceed:
        assert {path.name for path in tmp_path.glob("*.dat")} == (
            {"Raw_data.dat", "Sample_data.dat"} if batch else {default.name}
        )
    else:
        assert not tuple(tmp_path.glob("*.dat"))
    assert bool(calls) is (proceed and not batch)
    menu = case.menu(case.resolution)
    assert _action(menu, "Export Data…").isEnabled()
    assert not any(action.text() == "Export Parameters…" for action in menu.actions())


def test_viewer_exports_open_result_and_disables_without_one(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    window.show_parameter_viewer()
    view = window.parameter_viewer
    assert view is not None and not view.export_parameters_button.isEnabled()
    case.fit()
    case.save_as("Active")
    assert view.export_parameters_button.isEnabled()
    calls = _save_dialog(monkeypatch, tmp_path / "view.dat")
    view.export_parameters_button.click()
    assert Path(calls[0][0]).name == "Sample_Active_parameters.dat"
    assert "#Result: Active" in (tmp_path / "view.dat").read_text()
    window._fresh_workspace_dataset(case.project, case.sample)
    assert not view.export_parameters_button.isEnabled()


@pytest.mark.parametrize("mode", ("cancel", "replace", "permission"))
def test_batch_casefold_names_and_overwrite(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    case.fit()
    for name in ("Fit", "Fit", "FIT"):
        case.save_as(name)
    window = case.window
    existing = tmp_path / "Sample_Fit_fit.dat"
    existing.write_bytes(b"original")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    if mode == "permission":
        write = window._write_export

        def fail_one(file: ExportFile, path: Path) -> None:
            if path == existing:
                raise PermissionError("file locked")
            write(file, path)

        monkeypatch.setattr(window, "_write_export", fail_one)
    steps: list[tuple[str, str]] = [
        ("Replace Export Files", "Cancel" if mode == "cancel" else "Replace")
    ]
    if mode == "permission":
        steps.append(("Export Failed", "OK"))
    messages = _respond(*steps)
    _action(case.menu(case.sample), "Export Data…").trigger()
    assert any(existing.name in message for message in messages)
    assert (existing.read_bytes() == b"original") is (mode != "replace")
    assert {path.name for path in tmp_path.glob("*.dat")} == (
        {existing.name}
        if mode == "cancel"
        else {existing.name, "Sample_Fit_fit_2.dat", "Sample_FIT_fit_3.dat"}
    )
    if mode == "permission":
        assert any(
            "1 of 3 files were not written" in message
            and "file locked" in message
            and "Excel or Origin" in message
            for message in messages
        )


def test_batch_deduplicates_canonically_equivalent_filenames(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    names = ("Caf\u00e9", "Cafe\u0301", "CAF\u00c9")
    for name in names:
        case.save_as(name)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    destinations: list[Path] = []
    write = case.window._write_export

    def record(file: ExportFile, path: Path) -> None:
        destinations.append(path)
        write(file, path)

    monkeypatch.setattr(case.window, "_write_export", record)
    _action(case.menu(case.sample), "Export Data…").trigger()
    assert [path.name for path in destinations] == [
        f"Sample_{names[0]}_fit.dat",
        f"Sample_{names[1]}_fit_2.dat",
        f"Sample_{names[2]}_fit_3.dat",
    ]
    assert len(list(tmp_path.glob("*.dat"))) == len(names)
    for path, name in zip(destinations, names, strict=True):
        assert f"#Result: {name}" in path.read_text()


def test_suffix_appended_cannot_bypass_overwrite_confirmation(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prompts: list[tuple[str, str, str]],
) -> None:
    path = tmp_path / "typed.dat"
    path.write_bytes(b"original")
    _save_dialog(monkeypatch, path.with_suffix(""))
    _action(case.menu(case.resolution), "Export Data…").trigger()
    assert [title for title, _, _ in prompts] == ["Replace Export Files"]
    assert path.read_bytes() != b"original"


def test_dataset_multiselection_does_not_open_or_remove(case: Case) -> None:
    window = case.window
    case.fit()
    entry = case.save_as("Fit")
    third = window.workspace.add_dataset(case.project, _sample())
    other = window.workspace.new_project()
    outside = window.workspace.add_dataset(other, _sample())
    case.click(case.sample)
    case.click(case.resolution, Qt.KeyboardModifier.MetaModifier)
    tree = window.workspace.tree
    assert set(tree.selectedItems()) == {
        case.row(case.resolution),
        case.row(case.sample),
    }
    assert window._open_dataset is case.sample
    menu = case.menu(case.resolution)
    assert [action.text() for action in menu.actions()] == [
        "Export Data…",
        "Export Parameters…",
    ]
    assert _action(menu, "Export Parameters…").isEnabled()
    tree.setFocus()
    QTest.keyClick(tree, Qt.Key.Key_Delete)
    assert len(case.project.datasets) == 3
    case.click(case.sample)
    case.click(third, Qt.KeyboardModifier.ShiftModifier)
    assert set(tree.selectedItems()) == {case.row(case.sample), case.row(third)}
    case.click(outside, Qt.KeyboardModifier.ControlModifier)
    assert tree.selectedItems() == [case.row(outside)]
    assert window._open_dataset is case.sample
    case.click(entry, Qt.KeyboardModifier.ControlModifier)
    assert tree.selectedItems() == [case.row(entry)]
    case.click(third)
    assert tree.selectedItems() == [case.row(third)]
    assert window._open_dataset is third
    assert _action(case.menu(third), "Remove from Project").isEnabled()


def test_export_gate_for_mask_manual_worker_and_autofit(case: Case) -> None:
    window = case.window
    case.fit()
    window.show_parameter_viewer()
    view = window.parameter_viewer
    assert view is not None

    def assert_enabled(enabled: bool) -> None:
        assert window.export_action.isEnabled() is enabled
        assert window.workspace.export_button.isEnabled() is enabled
        assert view.export_parameters_button.isEnabled() is enabled
        menu = case.menu(case.sample)
        assert _action(menu, "Export Data…").isEnabled() is enabled
        assert _action(menu, "Export Parameters…").isEnabled() is enabled

    assert_enabled(True)
    window.enter_mask_task()
    assert_enabled(False)
    assert window.close_mask_task("discard")
    assert_enabled(True)
    session = case.session
    fit = session.fit_result
    model = session.draft.setup(0).model
    assert fit is not None and model is not None
    window._start_fit_all_q(session, fit, MultiQConstraintTransferPolicy(model))
    assert_enabled(False)
    deadline = time.monotonic() + 15
    while window._fit_all_q_thread is not None and time.monotonic() < deadline:
        QTest.qWait(5)
    assert window._fit_all_q_thread is None
    assert_enabled(True)
    workflow = window._workflow_project_for(case.project)
    outcome = run_single_q_auto_fit(workflow, session.draft, 0)
    auto_fit = window._create_auto_fit_dialog(
        case.project, case.sample, workflow, session.draft, outcome
    )
    assert auto_fit.run_selected_across_q()
    assert_enabled(False)
    deadline = time.monotonic() + 15
    while auto_fit.is_running and time.monotonic() < deadline:
        QTest.qWait(5)
    assert not auto_fit.is_running
    assert_enabled(True)
    auto_fit.close()
