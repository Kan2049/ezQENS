"""Desktop Project document commands over the public persistence API."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE
from types import MethodType
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMenu
from shiboken6 import isValid
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_round_b_correction import _start_manual
from test_gui_slice3_auto_fit import AutoFitGuiProblem
from test_gui_slice3_auto_fit import application as application
from test_gui_slice3_auto_fit import auto_fit_gui_problem as auto_fit_gui_problem
from test_gui_slice3_manual_fit import _sample

import ezqens.gui.main_window as gui
from ezqens.domain import QBins, SpectrumRole
from ezqens.gui import MainWindow, create_application
from ezqens.gui.dialogs import DialogChoice
from ezqens.gui.workspace import ProjectState
from ezqens.preprocessing import BoundarySide
from ezqens.workflow import ResultDisplayStatus, open_project

_REAL_QUIT = MainWindow._resolve_quit
_GOLDEN = Path(__file__).parent / "fixtures" / "project_v1.ezqens"


def _create_symlink(link: Path, target: str | Path) -> None:
    try:
        link.symlink_to(target)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows denied symlink creation (WinError 1314)")
        raise


@pytest.fixture
def window(tmp_path: Path) -> MainWindow:
    create_application(["test-project-files"])
    return MainWindow(
        export_settings=QSettings(
            str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
        )
    )


def _save(
    window: MainWindow, project: ProjectState, path: Path, patch: pytest.MonkeyPatch
) -> None:
    with patch.context() as context:
        context.setattr(window, "_choose_project_destination", lambda _project: path)
        assert window.save_project(project)


def _assert_modified(window: MainWindow, project: ProjectState, expected: bool) -> None:
    row = window.workspace.tree.topLevelItem(window.workspace.projects.index(project))
    assert row is not None
    assert row.text(0) == project.name
    assert row.text(1) == ("Edited" if expected else "")
    assert window._project_is_modified(project) is expected
    assert window.isWindowModified() is any(
        window._project_is_modified(item) for item in window.workspace.projects
    )


def _dirty_mask(window: MainWindow) -> None:
    window.enter_mask_task()
    assert window._mask_draft is not None
    assert window._mask_draft.set_auto_boundary(0, side=BoundarySide.LEFT, energy=-1.0)
    window._refresh_mask_preview()
    assert window._mask_draft.is_dirty


def test_file_menu_and_save_panel(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    menu = window.menuBar().actions()[0].menu()
    assert isinstance(menu, QMenu)
    assert [action.text() for action in menu.actions()] == [
        "New Project",
        "Open Project…",
        "Open Recent",
        "",
        "Close Project",
        "Save Project",
        "Save Project As…",
        "",
        "Import Data…",
        "Export…",
        "",
        "Exit" if sys.platform == "win32" else "Quit ezQENS",
    ]
    for action, key in (
        (window.open_project_action, QKeySequence.StandardKey.Open),
        (window.save_project_action, QKeySequence.StandardKey.Save),
    ):
        assert action.shortcut() == QKeySequence(key)
    assert not window.save_project_action.isEnabled()
    assert not window.save_project_as_action.isEnabled()
    assert not window.close_project_action.isEnabled()
    assert not window.open_recent_menu.isEnabled()

    project = window.workspace.new_project()
    _assert_modified(window, project, False)
    window.workspace.rename_project(project, "Synthetic")
    window._export_settings.setValue("project/lastFolder", str(tmp_path))
    actual_exec = QFileDialog.exec
    dialogs: list[QFileDialog] = []
    observed: list[tuple[str, Path, str, bool, QFileDialog.AcceptMode]] = []
    cancel = True

    def execute(dialog: QFileDialog) -> int:
        dialogs.append(dialog)
        observed.append(
            (
                Path(dialog.selectedFiles()[0]).name,
                Path(dialog.directory().absolutePath()),
                dialog.defaultSuffix(),
                dialog.testOption(QFileDialog.Option.DontUseNativeDialog),
                dialog.acceptMode(),
            )
        )
        assert dialog.nameFilters() == ["ezQENS Project (*.ezqens)"]
        # Offscreen test still exercises Qt's own filename/suffix handling.
        dialog.selectFile("chosen")
        QTimer.singleShot(0, dialog.reject if cancel else dialog.accept)
        return actual_exec(dialog)

    monkeypatch.setattr(QFileDialog, "exec", execute)
    assert window.save_project_action.isEnabled()
    window.save_project_action.trigger()
    _assert_modified(window, project, True)
    cancel = False
    window.save_project_action.trigger()
    assert (tmp_path / "chosen.ezqens").is_file()
    assert project.name == "Synthetic"
    _assert_modified(window, project, False)
    assert (
        observed
        == [
            (
                "Synthetic.ezqens",
                tmp_path.resolve(),
                "ezqens",
                False,
                QFileDialog.AcceptMode.AcceptSave,
            )
        ]
        * 2
    )
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert all(not isValid(dialog) for dialog in dialogs)


def test_open_round_trip_keeps_committed_document_and_core_status(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, project = case.window, case.project
    window.workspace.rename_project(project, "Display Project")
    window.workspace.rename_dataset(project, case.resolution, "New Resolution name")
    case.fit()
    case.save_as("First saved")
    window._fresh_workspace_dataset(project, case.sample)
    case.fit(0)
    case.fit(1)

    # Retain this session with an Untitled Current and committed Mask override.
    window.dataset_view.set_current_group(0)
    _dirty_mask(window)
    assert window.save_mask_task()
    assert window.close_mask_task()
    sample = window._open_dataset
    assert sample is not None
    assert case.session.display_status(0) is ResultDisplayStatus.NEEDS_FIT
    assert case.session.display_status(1) is ResultDisplayStatus.FITTED_CURRENT
    assert sample.dataset.q_bins is not None
    window.workspace.save_q_method(project, sample.dataset.q_bins, name="Stored Q")

    retired_row = window.workspace.add_dataset(project, _sample())
    assert window.open_dataset(project, retired_row)
    resolution = project.datasets[0]
    assert window.apply_resolution_for_sample(project, retired_row, resolution)
    window.show_manual_fit(project, retired_row)
    from test_gui_slice3_manual_fit import _set_runnable_background

    _set_runnable_background(window)
    window._run_manual_fit()
    retired_session = window._active_manual_session
    assert retired_session is not None
    from ezqens.workflow import save_current_result_as

    retired_session.result_workspace = save_current_result_as(
        retired_session.result_workspace, "Retained"
    )
    assert window.change_dataset_role(project, retired_row, SpectrumRole.RESOLUTION)
    assert not retired_session.draft_available
    window._preserved_q_sources[project, sample.workflow_dataset_id] = (
        case.sample.dataset
    )
    prior_rows = [
        (d.workflow_dataset_id, d.name, d.source_order, d.source_path)
        for d in project.datasets
    ]
    path = tmp_path / "roundtrip.ezqens"
    _save(window, project, path, monkeypatch)
    assert window.remove_project(project)
    assert path.is_file()
    restored = window.open_project(path)
    assert restored is not None and restored.name == project.name
    workflow = window._workflow_projects[restored]
    assert workflow.name != restored.name
    assert window._workflow_project_for(restored) is workflow
    assert [
        (d.workflow_dataset_id, d.name, d.source_order, d.source_path)
        for d in restored.datasets
    ] == prior_rows
    assert restored.q_methods[0].name == "Stored Q"
    assert window.workspace.current_project is restored and window._open_dataset is None
    restored_sample = next(
        d
        for d in restored.datasets
        if d.workflow_dataset_id == sample.workflow_dataset_id
    )
    assert restored_sample.auto_mask is not None and sample.auto_mask is not None
    assert (
        restored_sample.auto_mask.boundary_coordinates
        == sample.auto_mask.boundary_coordinates
    )
    assert (restored, sample.workflow_dataset_id) in window._preserved_q_sources
    session = window._manual_sessions[restored, sample.workflow_dataset_id]
    assert not session.execution_by_group and session.group_index == 0
    assert session.result_workspace.untitled is not None
    assert session.result_workspace.saved_results[0].name == "First saved"
    assert window.open_dataset(restored, restored_sample)
    assert (
        window.dataset_view.current_group_index == 0
        and window.dataset_view.y_scale == "linear"
    )
    assert session.display_status(0) is ResultDisplayStatus.NEEDS_FIT
    assert session.display_status(1) is ResultDisplayStatus.FITTED_CURRENT
    archived = window._manual_sessions[restored, retired_row.workflow_dataset_id]
    assert not archived.draft_available
    assert archived.result_workspace.saved_results[0].name == "Retained"
    retired_dataset = next(
        d
        for d in restored.datasets
        if d.workflow_dataset_id == retired_row.workflow_dataset_id
    )
    assert window.open_dataset(restored, retired_dataset)
    assert (
        window._active_manual_session is None
        and not window.manual_fit_action.isEnabled()
    )
    _assert_modified(window, restored, False)


def test_golden_duplicate_paths_names_and_tooltips(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_path = tmp_path / "first.ezqens"
    first_path.write_bytes(_GOLDEN.read_bytes())
    second_path = tmp_path / "second.ezqens"
    second_path.write_bytes(first_path.read_bytes())
    first = window.open_project(first_path)
    assert first is not None
    second = window.open_project(second_path)
    assert second is not None and second is not first
    assert second.name == first.name
    alias = tmp_path / "alias.ezqens"
    _create_symlink(alias, first_path)
    assert (
        window.open_project(alias) is first
        and window.workspace.current_project is first
    )
    assert window.workspace.projects == (first, second)
    assert window._open_dataset is None
    for index, (project, path) in enumerate(
        ((first, first_path), (second, second_path))
    ):
        _assert_modified(window, project, False)
        row = window.workspace.tree.topLevelItem(index)
        assert row is not None and row.toolTip(0) == str(path.resolve())
    errors: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, _title, message: errors.append(message),
    )
    monkeypatch.setattr(
        window, "_choose_project_destination", lambda _project: second_path
    )
    assert not window.save_project(save_as=True)
    assert errors and second.name in errors[-1]
    assert second_path.read_bytes() == _GOLDEN.read_bytes()


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows paths")
def test_windows_recent_workspace_and_open_error_use_native_paths(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "Beam & Time"
    folder.mkdir()
    path = folder / "散射.ezqens"
    path.write_bytes(_GOLDEN.read_bytes())
    assert window.open_project(path) is not None
    row = window.workspace.tree.topLevelItem(0)
    assert row is not None and row.toolTip(0) == str(path)

    raw = path.as_posix()
    window._export_settings.setValue("project/recent", [raw])
    window._refresh_recent_projects()
    action = window.open_recent_menu.actions()[0]
    assert action.text() == str(path).replace("&", "&&")
    assert action.toolTip() == str(path)
    recent = window.empty_recent_list.item(0)
    assert recent.text() == recent.toolTip() == str(path)
    assert window._recent_projects() == [raw]

    messages: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _parent, _title, message: messages.append(message),
    )
    missing = folder / "missing.ezqens"
    assert window.open_project(missing) is None
    assert len(messages) == 1 and str(missing) in messages[0]


@pytest.mark.parametrize("kind", ["corrupt", "newer"])
def test_open_error_keeps_workspace(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    project = window.workspace.new_project()
    path = tmp_path / "broken.ezqens"
    if kind == "newer":
        with ZipFile(_GOLDEN) as source, ZipFile(path, "w") as archive:
            for name in source.namelist():
                content = source.read(name)
                if name == "manifest.json":
                    manifest = json.loads(content)
                    manifest["format_version"] = 2
                    content = json.dumps(manifest).encode()
                archive.writestr(name, content)
    else:
        path.write_text("invalid project", encoding="utf-8")
    errors: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, _title, message: errors.append(message),
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    window.open_project_action.trigger()
    assert errors and "Could not open ezQENS project" in errors[-1]
    assert window.workspace.projects == (project,)
    assert window.workspace.current_project is project
    assert window._recent_projects() == []


def test_recent_order_limit_clear_and_missing(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = window.workspace.new_project()
    paths = [(tmp_path / f"recent-{n}.ezqens").resolve() for n in range(11)]
    for path in paths:
        monkeypatch.setattr(
            window, "_choose_project_destination", lambda _project, path=path: path
        )
        assert window.save_project(project, save_as=True)
    assert window._recent_projects() == list(map(str, paths[:0:-1]))
    assert window.save_project(project)
    assert window._recent_projects()[0] == str(paths[-1])
    paths[-2].unlink()
    messages: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, _title, message: messages.append(message),
    )
    window.open_recent_menu.actions()[1].trigger()
    assert messages and str(paths[-2]) not in window._recent_projects()
    assert window.open_project(paths[1]) is not None
    assert window._recent_projects()[0] == str(paths[1])
    window.open_recent_menu.actions()[-1].trigger()
    assert not window.open_recent_menu.isEnabled()
    assert window._recent_projects() == []


def test_save_failure_keeps_file_and_dirty_indicator(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = window.workspace.new_project()
    path = tmp_path / "keep.ezqens"
    _save(window, project, path, monkeypatch)
    original = path.read_bytes()
    window.workspace.rename_project(project, "Edited")
    messages: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, _title, message: messages.append(message),
    )
    # Deny only the core's temporary-file write in the destination folder.
    import os

    real_open = os.open

    def denied(
        name: str | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        candidate = Path(name)
        if candidate.parent == tmp_path.resolve() and candidate.name.startswith(
            ".ezqens-project-"
        ):
            raise PermissionError("Project folder is not writable")
        return real_open(name, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as context:
        context.setattr(os, "open", denied)
        assert not window.save_project()
    assert messages and path.read_bytes() == original
    _assert_modified(window, project, True)


@pytest.mark.parametrize("choice", ["both", "project", "cancel"])
def test_save_dirty_mask_choices(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    window = case.window
    _dirty_mask(window)
    prior = case.sample.auto_mask
    assert prior is not None
    path = tmp_path / "mask.ezqens"
    monkeypatch.setattr(window, "_choose_project_destination", lambda _project: path)
    prompts: list[str] = []

    def choose(
        _parent: object,
        title: str,
        _message: str,
        options: tuple[DialogChoice, ...],
        *,
        cancel_value: str,
    ) -> str:
        prompts.append(title)
        assert next(option.value for option in options if option.default) == "both"
        return choice

    monkeypatch.setattr(gui, "choose_dialog", choose)
    assert window.save_project() is (choice != "cancel")
    assert prompts == ["Unapplied Mask Changes"]
    assert window._mask_draft is not None
    assert window._mask_draft.is_dirty is (choice != "both")
    if choice == "cancel":
        assert not path.exists()
    else:
        restored = open_project(path)
        mask = next(
            row.auto_mask
            for row in restored.datasets
            if row.dataset_id == case.sample.workflow_dataset_id
        )
        assert mask is not None
        assert (mask.boundary_coordinates != prior.boundary_coordinates) is (
            choice == "both"
        )
        _assert_modified(window, case.project, False)


@pytest.mark.parametrize("quit_window", [False, True])
def test_mask_prompt_precedes_project_prompt(
    case: Case, monkeypatch: pytest.MonkeyPatch, quit_window: bool
) -> None:
    window = case.window
    _dirty_mask(window)
    calls: list[str] = []

    def choose(_parent: object, title: str, *_args: object, **_kwargs: object) -> str:
        calls.append(title)
        return "discard" if title == "Save Mask Changes" else "cancel"

    monkeypatch.setattr(gui, "choose_dialog", choose)
    if quit_window:
        with monkeypatch.context() as context:
            context.setattr(window, "_resolve_quit", MethodType(_REAL_QUIT, window))
            assert not window.close()
    else:
        assert not window.remove_project(case.project)
    assert calls == [
        "Save Mask Changes",
        f"Do you want to save the changes to “{case.project.name}”?",
    ]
    assert case.project in window.workspace.projects and window._mask_draft is None


def test_quit_prompts_in_sidebar_order_and_keeps_prior_saves(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = window.workspace.new_project(), window.workspace.new_project()
    window.workspace.rename_project(first, "First")
    window.workspace.rename_project(second, "Second")
    window.show()
    first_path = tmp_path / "first.ezqens"
    calls: list[str] = []

    def choose(_parent: object, title: str, *_args: object, **_kwargs: object) -> str:
        calls.append(title)
        return "save"

    monkeypatch.setattr(gui, "choose_dialog", choose)
    monkeypatch.setattr(
        window,
        "_choose_project_destination",
        lambda project: first_path if project is first else None,
    )
    with monkeypatch.context() as context:
        context.setattr(window, "_resolve_quit", MethodType(_REAL_QUIT, window))
        assert not window.close() and window.isVisible()
        assert calls == [
            f"Do you want to save the changes to “{name}”?"
            for name in ("First", "Second")
        ]
        assert first_path.exists()
        _assert_modified(window, first, False)
        _assert_modified(window, second, True)
        _save(window, second, tmp_path / "second.ezqens", context)
        calls.clear()
        assert window.close()
        assert not calls


def test_close_clean_project_preserves_source_and_document(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    source_path = case.sample.source_path
    assert source_path is not None
    source_path.parent.mkdir()
    source_path.write_text("synthetic original", encoding="utf-8")
    path = tmp_path / "saved.ezqens"
    _save(window, case.project, path, monkeypatch)
    original = path.read_bytes()
    monkeypatch.setattr(
        gui, "choose_dialog", lambda *_args, **_kwargs: pytest.fail("unexpected prompt")
    )
    window.close_project_action.trigger()
    assert not window.workspace.projects
    assert not window.close_project_action.isEnabled()
    assert (
        source_path.read_text(encoding="utf-8") == "synthetic original"
        and path.read_bytes() == original
    )


def test_save_during_live_run_and_landing(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    run = _start_manual(case, monkeypatch)
    try:
        # The target Project owns the running fit; another Project remains closable.
        assert not window.close_project_action.isEnabled()
        row = window.workspace.tree.topLevelItem(0)
        menu = window.workspace._create_context_menu(row)
        assert menu is not None
        try:
            assert not next(
                action for action in menu.actions() if action.text() == "Close Project"
            ).isEnabled()
        finally:
            menu.deleteLater()
        assert not window.remove_project(case.project)
        other = window.workspace.new_project()
        assert window.close_project_action.isEnabled()
        assert window.remove_project(other)
        assert window.save_project_action.isEnabled()
        path = tmp_path / "live.ezqens"
        _save(window, case.project, path, monkeypatch)
        loaded = open_project(path)
        current = loaded.fittings[0].workspace.current_result
        assert current is not None and current.fitted_count == 1
        _assert_modified(window, case.project, False)
    finally:
        run.finish()
    _assert_modified(window, case.project, True)
    assert window.close_project_action.isEnabled()


@pytest.mark.parametrize(
    "action",
    [
        "import",
        "remove",
        "rename dataset",
        "reorder",
        "rename project",
        "mask",
        "save Q method",
        "remove Q method",
        "assign Q",
        "resolution",
        "manual fit",
        "save result",
        "rename result",
        "delete result",
    ],
)
def test_document_actions_mark_modified(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    window, project, sample = case.window, case.project, case.sample
    monkeypatch.setattr(gui, "confirm_dialog", lambda *_args, **_kwargs: True)
    case.fit()
    saved = case.save_as("Existing")
    q_bins = sample.dataset.q_bins
    assert q_bins is not None
    target = window.workspace.add_dataset(project, case.resolution.dataset)
    method = window.workspace.save_q_method(project, q_bins, name="Stored Q")
    if action == "save result":
        window._run_manual_fit()
        assert case.session.result_workspace.saved_results[0].modified_copy is not None
    _save(window, project, tmp_path / "checkpoint.ezqens", monkeypatch)
    _assert_modified(window, project, False)
    if action == "import":
        window.workspace.add_dataset(project, _sample())
    elif action == "remove":
        assert window.remove_dataset(project, target, confirmed=True)
    elif action == "rename dataset":
        window.workspace.rename_dataset(project, sample, "Edited name")
    elif action == "reorder":
        # Changing a role reorders rows within the existing resolution-first policy.
        assert project.datasets[-1] is sample
        assert window.change_dataset_role(project, sample, SpectrumRole.RESOLUTION)
        assert project.datasets[0].workflow_dataset_id == sample.workflow_dataset_id
    elif action == "rename project":
        window.workspace.rename_project(project, "Edited Project")
    elif action == "mask":
        _dirty_mask(window)
        assert window.save_mask_task()
    elif action == "save Q method":
        window.workspace.save_q_method(project, q_bins)
    elif action == "remove Q method":
        assert window.remove_q_method(project, method, confirmed=True)
    elif action == "assign Q":
        assert window._apply_q_bins(QBins.from_q_values((0.3, 0.8)), ())
    elif action == "resolution":
        assert window.apply_resolution_for_sample(
            project, sample, target, replace_confirmed=True
        )
    elif action == "manual fit":
        window._run_manual_fit()
    elif action == "save result":
        window._save_manual_result()
    elif action == "rename result":
        monkeypatch.setattr(
            QInputDialog, "getText", lambda *_args, **_kwargs: ("Renamed", True)
        )
        window._rename_saved_result(project, sample, saved)
    elif action == "delete result":
        window._delete_saved_result(project, sample, saved)
    _assert_modified(window, project, True)
    if action == "mask":
        assert window.close_mask_task()


@pytest.mark.parametrize(
    "action",
    [
        "group",
        "spectrum scale",
        "heatmap scale",
        "zoom/reset",
        "expand/collapse",
        "mask draft",
        "AutoFit preview",
        "overlay hide",
        "Inspector",
    ],
)
def test_view_and_runtime_actions_leave_document_clean(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    window, project = case.window, case.project
    case.fit()
    view = window.dataset_view
    _save(window, project, tmp_path / "view.ezqens", monkeypatch)
    if action == "group":
        view.set_current_group(1)
    elif action == "spectrum scale":
        view.set_y_scale("symlog")
    elif action == "heatmap scale":
        view.set_heatmap_scale("log")
    elif action == "zoom/reset":
        axes = view.spectrum_axes
        assert axes is not None
        axes.set_xlim(-0.2, 0.2)
        view.reset_view()
    elif action == "expand/collapse":
        row = window.workspace.tree.topLevelItem(0)
        assert row is not None
        row.setExpanded(False)
        row.setExpanded(True)
        window.manual_fit_editor.set_expanded(False)
    elif action == "mask draft":
        _dirty_mask(window)
        _assert_modified(window, project, False)
        assert window.close_mask_task("discard")
    elif action == "AutoFit preview":
        from ezqens.gui.auto_fit import AutoFitCandidateDialog

        seen = []

        def dismiss(dialog: AutoFitCandidateDialog) -> int:
            seen.append(dialog)
            _assert_modified(window, project, False)
            return int(dialog.DialogCode.Rejected)

        monkeypatch.setattr(AutoFitCandidateDialog, "exec", dismiss)
        window.show_auto_fit()
        assert seen
    elif action == "overlay hide":
        case.session.execution_state().overlay_hidden = True
        window._refresh_manual_fit()
    elif action == "Inspector":
        window.set_inspector_visible(True)
    _assert_modified(window, project, False)


@pytest.mark.parametrize("action", ["apply", "save"])
def test_autofit_adoption_marks_document_modified(
    auto_fit_gui_problem: AutoFitGuiProblem,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    from ezqens.gui.auto_fit import ResultNamesDialog
    from ezqens.workflow import continue_selected_auto_fit_candidates

    window, project, dataset, workflow, session, outcome, successful = (
        auto_fit_gui_problem
    )
    monkeypatch.setattr(
        window,
        "_export_settings",
        QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
    )

    def unexpected_error(_owner: object, title: str, message: str) -> None:
        pytest.fail(f"{title}: {message}")

    monkeypatch.setattr(gui, "show_message_dialog", unexpected_error)
    _save(window, project, tmp_path / "before.ezqens", monkeypatch)
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    try:
        _assert_modified(window, project, False)
        if action == "save":
            monkeypatch.setattr(
                ResultNamesDialog,
                "exec",
                lambda _dialog: int(ResultNamesDialog.DialogCode.Accepted),
            )
            items = continue_selected_auto_fit_candidates(
                workflow,
                session.draft,
                outcome,
                (successful[0].candidate,),
            ).branches
            window._finalize_auto_fit(
                dialog, session.owner, session.draft, action, items
            )
        else:
            window._finalize_auto_fit(
                dialog, session.owner, session.draft, action, (successful[0],)
            )
        _assert_modified(window, project, True)
    finally:
        dialog.deleteLater()


def _add_background(case: Case) -> None:
    from ezqens.workflow import ManualComponentKind

    window = case.window
    window._begin_manual_component_interaction(ManualComponentKind.BACKGROUND)
    window._complete_manual_component_interaction(
        ManualComponentKind.BACKGROUND,
        {
            "first_energy": -1.0,
            "first_height": 0.1,
            "second_energy": 1.0,
            "second_height": 0.2,
        },
    )
    assert case.session.draft.setup(0).model is not None


def test_opening_manual_editor_is_clean_until_component_added(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, project = case.window, case.project
    _save(window, project, tmp_path / "clean.ezqens", monkeypatch)
    window.show_manual_fit()
    original = case.session
    _assert_modified(window, project, False)
    window.close_manual_fit()
    window.show_manual_fit()
    assert case.session is original
    _assert_modified(window, project, False)
    _add_background(case)
    _assert_modified(window, project, True)


@pytest.mark.parametrize("edited", [False, True], ids=["pristine", "edited"])
def test_project_file_includes_only_edited_new_session(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    window, project = case.window, case.project
    path = tmp_path / "session.ezqens"
    _save(window, project, path, monkeypatch)
    window.show_manual_fit()
    if edited:
        _add_background(case)
    assert window.save_project()
    assert window.remove_project(project)
    reopened = window.open_project(path)
    assert reopened is not None
    owner = (reopened, case.sample.workflow_dataset_id)
    assert (owner in window._manual_sessions) is edited
    if edited:
        assert window._manual_sessions[owner].draft.setup(0).model is not None
    _assert_modified(window, reopened, False)


def test_quit_with_only_pristine_session_is_prompt_free(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    _save(window, case.project, tmp_path / "quit.ezqens", monkeypatch)
    window.show_manual_fit()
    prompts: list[str] = []

    def choose(_parent: object, title: str, *_args: object, **_kwargs: object) -> str:
        prompts.append(title)
        return "cancel"

    monkeypatch.setattr(gui, "choose_dialog", choose)
    with monkeypatch.context() as context:
        context.setattr(window, "_resolve_quit", MethodType(_REAL_QUIT, window))
        assert window.close()
    assert not prompts


def test_opened_empty_session_remains_document_content(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from ezqens.workflow import DocumentFitting, save_project

    window, project = case.window, case.project
    path = tmp_path / "empty-session.ezqens"
    _save(window, project, path, monkeypatch)
    window.show_manual_fit()
    document = window._project_contents(project).document()
    row = DocumentFitting(
        case.sample.workflow_dataset_id,
        case.session.draft,
        case.session.result_workspace,
    )
    save_project(path, replace(document, fittings=(row,)))
    monkeypatch.setattr(gui, "choose_dialog", lambda *_args, **_kwargs: "discard")
    assert window.remove_project(project)
    reopened = window.open_project(path)
    assert reopened is not None
    _assert_modified(window, reopened, False)
    assert window.save_project()
    records = open_project(path).fittings
    assert len(records) == 1 and records[0].dataset_id == row.dataset_id
    assert records[0].workspace.current_result is None


def _project_alias(path: Path, kind: str) -> Path:
    if kind == "case variant":
        alias = path.with_name(path.name.swapcase())
        if not alias.exists():
            pytest.skip("Temporary filesystem is case-sensitive")
        assert alias.samefile(path)
        return alias
    alias = path.with_name(f"{kind}.ezqens")
    if kind == "hard link":
        alias.hardlink_to(path)
    else:
        assert kind == "symlink"
        _create_symlink(alias, path)
    return alias


@pytest.mark.parametrize("kind", ["case variant", "hard link", "symlink"])
def test_open_alias_selects_existing_project_and_keeps_recent_spellings(
    window: MainWindow, tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "Original.ezqens"
    path.write_bytes(_GOLDEN.read_bytes())
    alias = _project_alias(path, kind)
    first = window.open_project(alias)
    assert first is not None
    window.workspace.new_project()  # Select a different Project before reopening.
    assert window.open_project(path) is first
    assert window.workspace.current_project is first
    assert len(window.workspace.projects) == 2
    assert window._recent_projects() == [str(path), str(alias)]
    assert window.open_project(alias) is first
    assert window._recent_projects() == [str(alias), str(path)]
    row = window.workspace.tree.topLevelItem(0)
    assert row is not None and row.toolTip(0) == str(alias.absolute())


@pytest.mark.parametrize("kind", ["case variant", "hard link", "symlink"])
def test_save_as_refuses_alias_of_another_open_project(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    path = tmp_path / "Original.ezqens"
    content = _GOLDEN.read_bytes()
    path.write_bytes(content)
    alias = _project_alias(path, kind)
    opened = window.open_project(path)
    assert opened is not None
    source = window.workspace.new_project()
    messages: list[str] = []
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, _title, message: messages.append(message),
    )
    monkeypatch.setattr(window, "_choose_project_destination", lambda _project: alias)
    assert not window.save_project(source, save_as=True)
    assert messages and opened.name in messages[-1]
    assert path.read_bytes() == alias.read_bytes() == content
    assert alias.samefile(path)


@contextmanager
def _unreadable_folder(folder: Path) -> Iterator[None]:
    mode = S_IMODE(folder.stat().st_mode)
    folder.chmod(0)
    try:
        # Some environments run the suite with permission checks bypassed.
        try:
            next(folder.iterdir(), None)
        except PermissionError:
            pass
        else:
            pytest.skip("This process can read directories with chmod 000")
        yield
    finally:
        folder.chmod(mode)


def test_quit_saves_both_projects_with_unreadable_recent(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "inaccessible"
    folder.mkdir()
    recent = folder / "recent.ezqens"
    recent.write_bytes(_GOLDEN.read_bytes())

    projects = (window.workspace.new_project(), window.workspace.new_project())
    paths = (tmp_path / "first.ezqens", tmp_path / "second.ezqens")
    for project, path, title in zip(projects, paths, ("First", "Second"), strict=True):
        _save(window, project, path, monkeypatch)
        window.workspace.rename_project(project, title)
    window._export_settings.setValue("project/recent", [str(recent)])
    window.show()

    prompts: list[str] = []
    errors: list[str] = []

    def choose(_parent: object, title: str, *_args: object, **_kwargs: object) -> str:
        prompts.append(title)
        return "save"

    monkeypatch.setattr(gui, "choose_dialog", choose)
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda *_args: errors.append(str(_args[-1]))
    )
    monkeypatch.setattr(window, "_resolve_quit", MethodType(_REAL_QUIT, window))
    with _unreadable_folder(folder):
        assert window.close()
    assert not window.isVisible()
    assert prompts == [
        f"Do you want to save the changes to “{project.name}”?" for project in projects
    ]
    assert not errors
    assert [open_project(path).name for path in paths] == ["First", "Second"]
    for project in projects:
        _assert_modified(window, project, False)


@pytest.mark.parametrize("kind", ["unreadable", "symlink loop"])
def test_plain_save_ignores_bad_recent(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    project = window.workspace.new_project()
    path = tmp_path / "clean.ezqens"
    _save(window, project, path, monkeypatch)
    window.workspace.rename_project(project, "Updated")
    folder = tmp_path / "recent"
    folder.mkdir()
    bad = folder / "broken.ezqens"
    if kind == "symlink loop":
        _create_symlink(bad, bad.name)
    else:
        bad.write_bytes(_GOLDEN.read_bytes())
    # Duplicate only the exact path being saved. The bad entry stays opaque.
    window._export_settings.setValue("project/recent", [str(bad), str(path)])
    errors: list[str] = []
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda *_args: errors.append(str(_args[-1]))
    )
    if kind == "unreadable":
        with _unreadable_folder(folder):
            assert window.save_project()
    else:
        assert window.save_project()
    _assert_modified(window, project, False)
    assert window._recent_projects() == [str(path), str(bad)]
    assert open_project(path).name == "Updated"
    assert not errors


@pytest.mark.parametrize("action", ["open", "save as"])
def test_other_document_operations_work_with_unreadable_open_project(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    folder = tmp_path / "inaccessible"
    folder.mkdir()
    protected = folder / "open.ezqens"
    protected.write_bytes(_GOLDEN.read_bytes())
    first = window.open_project(protected)
    assert first is not None
    other = tmp_path / "other.ezqens"
    errors: list[str] = []
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda *_args: errors.append(str(_args[-1]))
    )
    if action == "open":
        other.write_bytes(_GOLDEN.read_bytes())
        with _unreadable_folder(folder):
            project = window.open_project(other)
        assert project is not None and project is not first
    else:
        project = window.workspace.new_project()
        monkeypatch.setattr(
            window, "_choose_project_destination", lambda _project: other
        )
        with _unreadable_folder(folder):
            assert window.save_project(project, save_as=True)
        assert open_project(other).name == project.name
    assert not errors
    assert window.workspace.projects == (first, project)
    _assert_modified(window, project, False)
    assert protected.read_bytes() == _GOLDEN.read_bytes()


def test_failed_save_during_quit_keeps_window_open(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = window.workspace.new_project(), window.workspace.new_project()
    first_path, second_path = tmp_path / "first.ezqens", tmp_path / "second.ezqens"
    for project, path in ((first, first_path), (second, second_path)):
        _save(window, project, path, monkeypatch)
        window.workspace.rename_project(project, f"Edited {project.name}")
    original = second_path.read_bytes()
    window.show()
    prompts: list[str] = []
    messages: list[tuple[str, str]] = []

    def choose(_parent: object, title: str, *_args: object, **_kwargs: object) -> str:
        prompts.append(title)
        return "save"

    def fail_save(path: Path, _document: object) -> Path:
        assert path == first_path
        raise PermissionError("Test destination is unwritable")

    monkeypatch.setattr(gui, "choose_dialog", choose)
    monkeypatch.setattr(gui, "save_project", fail_save)
    monkeypatch.setattr(
        gui,
        "show_message_dialog",
        lambda _owner, title, msg: messages.append((title, msg)),
    )
    monkeypatch.setattr(window, "_resolve_quit", MethodType(_REAL_QUIT, window))
    assert not window.close()
    assert window.isVisible() and window.workspace.projects == (first, second)
    assert prompts == [f"Do you want to save the changes to “{first.name}”?"]
    assert messages == [("Save Project Failed", "Test destination is unwritable")]
    assert second_path.read_bytes() == original
    _assert_modified(window, first, True)
    _assert_modified(window, second, True)


@pytest.mark.parametrize("action", ["open", "save"])
def test_recent_preferences_failure_cannot_undo_success(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    path = tmp_path / "document.ezqens"
    if action == "open":
        path.write_bytes(_GOLDEN.read_bytes())
    else:
        project = window.workspace.new_project()
        _save(window, project, path, monkeypatch)
        window.workspace.rename_project(project, "Edited")
    observed: list[tuple[bool, str]] = []
    errors: list[str] = []

    def fail_preferences(_key: str, _value: object) -> None:
        row = window.workspace.tree.topLevelItem(0)
        assert row is not None
        observed.append((window.isWindowModified(), row.toolTip(0)))
        raise RuntimeError("Recent preferences unavailable")

    monkeypatch.setattr(window._export_settings, "setValue", fail_preferences)
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda *_args: errors.append(str(_args[-1]))
    )
    if action == "open":
        opened = window.open_project(path)
        assert opened is not None
        project = opened
    else:
        assert window.save_project()
        assert open_project(path).name == "Edited"
    assert observed == [(False, str(path))]
    assert not errors
    _assert_modified(window, project, False)
