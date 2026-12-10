"""Regression coverage for document, Manual Fit and canvas audit findings."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_gui_canvas_gestures import _move, _paint, _position, _press, _release
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_figure_polish import _boundary_editor
from test_gui_project_files import _dirty_mask, _save
from test_gui_slice2 import _padding_dataset
from test_gui_slice3_auto_fit import _autofit_sample
from test_gui_slice3_manual_fit import _set_runnable_background
from test_gui_ui_round_3c import _apply_resolution, _open_autofit, _prepare_model
from test_gui_ui_round_3c import spectrum_case as spectrum_case
from test_gui_unified_result import _REAL_QUIT

from ezqens.fitting import BACKGROUND_COMPONENT, ParameterFamily
from ezqens.gui import main_window as gui
from ezqens.gui.dialogs import DialogChoice
from ezqens.workflow import (
    ManualComponentKind,
    ManualFitDraft,
    ManualFitExecutionOutcome,
    WorkflowProject,
    remove_manual_component,
    run_and_adopt_manual_fit,
)


@pytest.mark.parametrize("groups", [2, 3])
def test_q_drafts_belong_to_their_dataset(case: Case, groups: int) -> None:
    window = case.window
    editor = window.dataset_view.q_editor
    a = case.sample
    b = window.workspace.add_dataset(case.project, _autofit_sample(groups))
    window.show_q_editor()
    editor.set_q_center_slot(0, "0.91")
    editor.values_edit.setPlainText("0.91\n0.96\n")
    draft_text = editor.values_edit.toPlainText()
    assert window.open_dataset(case.project, b)
    assert editor.dataset is b.dataset
    b_bins = b.dataset.q_bins
    assert b_bins is not None
    assert window.dataset_view._editable_q_center_values(b.dataset) == tuple(
        b_bins.q_values
    )
    editor.set_q_center_slot(0, "0.35")
    assert window.open_dataset(case.project, a)
    assert editor.values_edit.toPlainText() == draft_text
    assert editor.has_unapplied_changes and editor.apply()
    applied = window.dataset_view.dataset
    assert applied is not None and applied.q_bins is not None
    assert applied.q_bins.q_values[0] == pytest.approx(0.91)
    assert b_bins.q_values[0] == pytest.approx(0.4)
    assert window.open_dataset(case.project, b)
    assert editor.has_unapplied_changes and editor.q_center_slots()[0] == 0.35


@pytest.mark.parametrize("choice", ["apply", "discard", "cancel"])
def test_closing_q_editor_resolves_its_own_draft(
    case: Case, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    window = case.window
    window.show_q_editor()
    editor = window.dataset_view.q_editor
    editor.set_q_center_slot(0, "0.21")
    offered: list[list[str]] = []

    def choose(
        _parent: object,
        _title: str,
        _message: str,
        choices: tuple[DialogChoice, ...],
        **_kwargs: object,
    ) -> str:
        offered.append([item.text for item in choices])
        return choice

    monkeypatch.setattr(gui, "choose_dialog", choose)
    editor.close_button.click()
    assert offered == [["Apply", "Discard", "Cancel"]]
    assert editor.isHidden() is (choice != "cancel")
    shown = window.dataset_view.dataset
    assert shown is not None and shown.q_bins is not None
    q_bins = shown.q_bins
    original = case.sample.dataset.q_bins
    assert original is not None
    assert q_bins.q_values[0] == (0.21 if choice == "apply" else original.q_values[0])


@pytest.mark.parametrize("action", ["close", "quit"])
def test_q_discard_prompt_precedes_project_save(
    case: Case, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    window = case.window
    window.show_q_editor()
    editor = window.dataset_view.q_editor
    editor.set_q_center_slot(0, "0.21")
    other = window.workspace.add_dataset(case.project, _autofit_sample())
    assert window.open_dataset(case.project, other)
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    assert draft.exclude_points(0, other.dataset.spectra[0].energy > 0.499)
    window._refresh_mask_preview()
    calls: list[str] = []

    def choose(
        _parent: object, title: str, _message: str, _choices: object, **_kwargs: object
    ) -> str:
        calls.append(title)
        return "discard"

    def confirm(
        _parent: object,
        _title: str,
        _message: str,
        *,
        accept_text: str,
        **_kwargs: object,
    ) -> bool:
        calls.append(accept_text)
        return True

    def save_prompt(_project: object) -> bool:
        calls.append("Project")
        return False

    monkeypatch.setattr(gui, "choose_dialog", choose)
    monkeypatch.setattr(gui, "confirm_dialog", confirm)
    monkeypatch.setattr(window, "_maybe_save_project", save_prompt)
    close = (
        window.remove_project
        if action == "close"
        else lambda _project: _REAL_QUIT(window)
    )
    assert not close(case.project)
    assert calls == [
        "Save Mask Changes",
        "Discard unapplied Q edits and continue",
        "Project",
    ]


def _type_parameter(case: Case) -> None:
    window = case.window
    reference = _set_runnable_background(window)
    field = window.manual_fit_editor.parameter_controls[reference].current
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "0.73")
    assert field.user_edited


@pytest.mark.parametrize(
    "action",
    [
        "group",
        "typed-group",
        "heatmap",
        "scrub",
        "fit",
        "fit-all-q",
        "autofit",
        "mask",
        "dataset",
        "project",
        "save",
        "save-as",
        "add",
        "remove",
        "close",
        "quit",
    ],
)
def test_pending_parameter_commits_before_context_action(
    case: Case, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    window = case.window
    view = window.dataset_view
    window.show_manual_fit(case.project, case.sample)
    if action in {"save", "save-as", "fit-all-q"}:
        case.fit()
    if action == "save":
        case.save_as("Existing")
    session = case.session
    other = (
        window.workspace.add_dataset(case.project, _autofit_sample())
        if action == "dataset"
        else None
    )
    other_project = window.workspace.new_project() if action == "project" else None
    if other_project is not None:
        window.workspace.select_project(case.project)
    _type_parameter(case)
    if action == "group":
        view.next_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        QTest.mouseClick(view.next_button, Qt.MouseButton.LeftButton)
        assert view.current_group_index == 1
        assert session.draft.setup(1).model is None
    elif action == "typed-group":
        view.group_spinbox.selectAll()
        QTest.keyClicks(view.group_spinbox, "2")
        QTest.keyClick(view.group_spinbox, Qt.Key.Key_Return)
        assert view.current_group_index == 1
    elif action in {"scrub", "heatmap"}:
        canvas = view.overview_canvas
        _paint(canvas)
        axes = view.overview_axes if view.overview_visible else view.navigator_axes
        assert axes is not None
        start = _position(canvas, axes, 0.1, 0.5)
        end = _position(canvas, axes, 0.9, 0.5)
        _press(canvas, start if action == "scrub" else end)
        if action == "scrub":
            _move(canvas, end)
        _release(canvas, end)
        assert view.current_group_index == 1
    elif action == "fit":
        observed: list[float] = []

        def inspect_inputs(
            workflow: WorkflowProject, draft: ManualFitDraft, group: int
        ) -> ManualFitExecutionOutcome:
            model = draft.setup(group).model
            assert model is not None and model.b0 is not None
            observed.append(model.b0.current_value)
            return run_and_adopt_manual_fit(workflow, draft, group)

        monkeypatch.setattr(gui, "run_and_adopt_manual_fit", inspect_inputs)
        button = window.manual_fit_editor.run_button
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        # Activate as on macOS, where the button click leaves focus in the field.
        button.click()
        assert observed == [0.73]
        return
    elif action == "mask":
        window.enter_mask_task()
    elif action == "dataset":
        assert other is not None and window.open_dataset(case.project, other)
    elif action == "project":
        assert other_project is not None
        window.workspace.select_project(other_project)
    elif action in {"save", "save-as"}:
        if action == "save-as":
            monkeypatch.setattr(
                window, "_prompt_result_name", lambda _session: ("New", True)
            )
            window._save_manual_result_as()
        else:
            window._save_manual_result()
        saved = session.result_workspace.saved_results[-1].draft_states
        assert saved is not None
        saved_model = saved[0]
        assert saved_model is not None and saved_model.b0 is not None
        assert saved_model.b0.current_value == 0.73
    elif action == "add":
        window._begin_manual_component_interaction(ManualComponentKind.ELASTIC)
    elif action == "remove":
        with patch.object(
            gui, "remove_manual_component", wraps=remove_manual_component
        ) as remove:
            window._remove_manual_component(BACKGROUND_COMPONENT)
        draft = remove.call_args.args[0]
        assert draft.setup(0).model.b0.current_value == 0.73
        return
    elif action == "fit-all-q":
        monkeypatch.setattr(window, "_fit_all_q_available", lambda _session: False)
        window._show_fit_all_q()
    elif action == "autofit":
        with (
            patch.object(
                gui, "run_single_q_auto_fit", side_effect=RuntimeError("checked")
            ),
            pytest.raises(RuntimeError, match="checked"),
        ):
            window.show_auto_fit()
    elif action == "close":
        monkeypatch.setattr(window, "_maybe_save_project", lambda _project: False)
        assert not window.remove_project(case.project)
    elif action == "quit":
        monkeypatch.setattr(window, "_maybe_save_project", lambda _project: False)
        assert not _REAL_QUIT(window)
    model = session.draft.setup(0).model
    assert model is not None and model.b0 is not None
    assert model.b0.current_value == 0.73


def test_browsing_saved_and_fresh_results_does_not_modify_project(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    first = case.save_as("First")
    second = case.save_as("Second")
    window = case.window
    path = tmp_path / "Browse.ezqens"
    _save(window, case.project, path, monkeypatch)
    window._open_saved_result(case.project, case.sample, first)
    assert not window._project_is_modified(case.project)
    window._fresh_workspace_dataset(case.project, case.sample)
    assert not window._project_is_modified(case.project)
    window._open_saved_result(case.project, case.sample, second)
    assert not window._project_is_modified(case.project)
    _set_runnable_background(window)
    assert window._project_is_modified(case.project)
    edited = case.session.result_workspace.associated_saved_result
    assert edited is not None
    window._revert_saved_result(case.project, case.sample, edited)
    assert not window._project_is_modified(case.project)
    assert window.remove_project(case.project)
    reopened = window.open_project(path)
    assert reopened is not None and not window._project_is_modified(reopened)


def test_parameter_edits_update_inspector_and_workspace_saved_status(
    case: Case,
) -> None:
    case.fit()
    case.save_as("Saved")
    case.window._refresh_manual_fit()
    assert case.window.manual_fit_editor.result_state_label.text() == "Saved"
    _set_runnable_background(case.window)
    entry = case.session.result_workspace.associated_saved_result
    assert entry is not None
    assert case.row(entry).text(0).endswith(" *")
    assert case.window.manual_fit_editor.result_state_label.text() == "Unsaved changes"


def test_cancel_quit_during_fit_all_q_leaves_run_alone(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    stop = Event()
    monkeypatch.setattr(
        window, "_fit_all_q_thread", SimpleNamespace(isRunning=lambda: True)
    )
    monkeypatch.setattr(window, "_fit_all_q_cancel_event", stop)
    monkeypatch.setattr(window, "_active_fit_all_q_generation", 42)
    offered: list[str] = []

    def cancel(
        _parent: object, _title: str, message: str, _choices: object, **_kwargs: object
    ) -> str:
        offered.append(message)
        return "cancel"

    monkeypatch.setattr(gui, "choose_dialog", cancel)
    event = QCloseEvent()
    window.closeEvent(event)
    assert offered == ["Stop Fit to All Q and quit?"]
    assert not event.isAccepted() and not stop.is_set()
    assert window._active_fit_all_q_generation == 42


def test_reverting_inactive_result_preserves_active_execution_state(case: Case) -> None:
    case.fit()
    original = case.save_as("Original")
    other = case.save_as("Other")
    window = case.window
    window._open_saved_result(case.project, case.sample, original)
    _set_runnable_background(window)
    modified, _ = case.session.result_workspace.saved_results
    assert modified.modified_copy is not None
    window._open_saved_result(case.project, case.sample, other)
    execution = case.session.execution_state(0)
    window._revert_saved_result(case.project, case.sample, modified)
    assert case.session.execution_by_group[0] is execution


def test_run_fit_waits_for_unsaved_mask_edits(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    window = case.window
    _dirty_mask(window)
    button = window.manual_fit_editor.run_button
    assert not button.isEnabled() and "Mask edits" in button.toolTip()
    with patch.object(gui, "run_and_adopt_manual_fit") as fit:
        window._run_manual_fit()
        fit.assert_not_called()
    assert window.close_mask_task("discard")
    assert button.isEnabled()


def test_fit_all_q_disables_workspace_revert_and_delete(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    other = case.save_as("Original")
    case.save_as("Other")
    _set_runnable_background(case.window)
    entry = case.session.result_workspace.associated_saved_result
    assert entry is not None
    monkeypatch.setattr(case.window, "_active_fit_all_q_generation", 1)
    menu = case.menu(entry)
    assert {item.text(): item.isEnabled() for item in menu.actions()}[
        "Revert to Saved"
    ] is False
    assert {item.text(): item.isEnabled() for item in menu.actions()}[
        "Delete Result"
    ] is False
    case.row(other).setSelected(True)
    multiple = case.menu(entry)
    (delete,) = [
        item for item in multiple.actions() if item.text() == "Delete 2 Results"
    ]
    assert not delete.isEnabled()


@pytest.mark.parametrize("kind", list(ManualComponentKind))
def test_escape_cancels_waiting_component_tool_outside_canvas(
    case: Case, kind: ManualComponentKind
) -> None:
    window = case.window
    window.activateWindow()
    window.show_manual_fit(case.project, case.sample)
    window._begin_manual_component_interaction(kind)
    target = window.dataset_view.group_spinbox
    target.setFocus()
    QApplication.processEvents()
    assert window._pending_manual_interaction is not None
    QTest.keyClick(target, Qt.Key.Key_Escape)
    assert window._pending_manual_interaction is None


@pytest.mark.parametrize("autofit", [False, True])
def test_zoom_threshold_uses_logical_pixels(
    spectrum_case: Case, monkeypatch: pytest.MonkeyPatch, autofit: bool
) -> None:
    window = spectrum_case.window
    dialog = None
    if autofit:
        _apply_resolution(spectrum_case)
        dialog = _open_autofit(spectrum_case)
        dialog.show()
        canvas, axes = dialog.preview_canvas, dialog.spectrum_axes
    else:
        canvas, axes = window.dataset_view.canvas, window.dataset_view.spectrum_axes
    try:
        assert axes is not None
        monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 2.0)
        canvas._update_pixel_ratio()
        QApplication.processEvents()
        _paint(canvas)
        before = axes.get_xlim(), axes.get_ylim()
        start = _position(canvas, axes, 0.5, 0.5)
        _press(canvas, start)
        _move(canvas, start + QPointF(3, 3))
        _release(canvas, start + QPointF(3, 3))
        current = (
            dialog.spectrum_axes
            if dialog is not None
            else window.dataset_view.spectrum_axes
        )
        assert current is not None
        assert (current.get_xlim(), current.get_ylim()) == before
    finally:
        if dialog is not None:
            dialog.reject()
            dialog.deleteLater()


def test_disabling_automask_moves_handles_to_retained_edges(case: Case) -> None:
    window = case.window
    row = window.workspace.add_dataset(case.project, _padding_dataset())
    assert window.open_dataset(case.project, row)
    window.enter_mask_task()
    view = window.dataset_view
    assert view._boundary_handle_positions["left"] == 5
    window._disable_auto_mask()
    assert view._boundary_handle_positions == {"left": 0.0, "right": 6.0}
    assert view.selection is not None
    assert np.all(view.selection.retained_mask(0))
    view.mask_boundary_value_requested.emit(0, "left", "-1")
    assert np.all(view.selection.retained_mask(0))


def test_boundary_return_keeps_focus_in_editor(case: Case) -> None:
    window = case.window
    window.activateWindow()
    window.enter_mask_task()
    editor = _boundary_editor(case, "left")
    editor.setText("-1")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QApplication.processEvents()
    assert window.dataset_view._boundary_handle_positions["left"] == -1
    assert window.dataset_view._boundary_value_editor is editor and editor.hasFocus()


def test_requirements_document_q_drafts_and_quit_order() -> None:
    doc = Path(__file__).parents[1] / "docs" / "product_requirements.md"
    text = " ".join(doc.read_text(encoding="utf-8").split())
    assert "one unapplied draft per dataset" in text
    assert (
        "Run Fit, Fit to All Q, and AutoFit are unavailable "
        "while the Mask task has unsaved edits" in text
    )
    assert text.index("Quit first asks whether to stop") < text.index(
        "Discard unapplied Q edits"
    )


@pytest.mark.parametrize("name", ["fixed", "bounds_enabled"])
def test_parameter_toggle_commits_text_on_another_row(
    spectrum_case: Case, name: str
) -> None:
    case = spectrum_case
    _apply_resolution(case)
    _prepare_model(case)
    editor = case.window.manual_fit_editor
    offset = next(
        ref for ref in editor.parameter_controls if ref.family is ParameterFamily.OFFSET
    )
    area = next(
        ref for ref in editor.parameter_controls if ref.family is ParameterFamily.AREA
    )
    field = editor.parameter_controls[offset].current
    button = getattr(editor.parameter_controls[area], name)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    checked = not button.isChecked()
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "0.73")
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    model = case.session.draft.setup(0).model
    assert model is not None and model.b0 is not None
    assert model.b0.current_value == 0.73
    assert getattr(editor.parameter_controls[area], name).isChecked() == checked


@pytest.mark.parametrize("panel", ["navigator", "heatmap", "spectrum"])
def test_escape_cancels_drag_before_waiting_add_mode(case: Case, panel: str) -> None:
    window = case.window
    view = window.dataset_view
    window.activateWindow()
    window.show_manual_fit(case.project, case.sample)
    view.set_overview_visible(panel == "heatmap")
    window._begin_manual_component_interaction(ManualComponentKind.ELASTIC)
    pending = window._pending_manual_interaction
    assert pending is not None
    if panel == "spectrum":
        canvas, axes = view.canvas, view.spectrum_axes
    else:
        canvas = view.overview_canvas
        axes = view.overview_axes if panel == "heatmap" else view.navigator_axes
    assert axes is not None
    canvas.setFocus()
    QApplication.processEvents()
    _paint(canvas)
    group = view.current_group_index
    start, end = (_position(canvas, axes, x, 0.5) for x in (0.12, 0.85))
    _press(canvas, start)
    _move(canvas, end)
    assert canvas.gesture.active
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    assert not canvas.gesture.active
    _release(canvas, end)
    assert view.current_group_index == group
    assert window._pending_manual_interaction is pending
    assert view._manual_component_kind is ManualComponentKind.ELASTIC
    assert view._manual_interaction_start is None
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    assert window._pending_manual_interaction is None


@pytest.mark.parametrize("resolve", ["save", "undo", "discard"])
def test_autofit_waits_for_unsaved_mask_edits(case: Case, resolve: str) -> None:
    window = case.window
    assert window.auto_fit_button.isEnabled() and window.auto_fit_action.isEnabled()
    _dirty_mask(window)
    with patch.object(
        gui, "run_single_q_auto_fit", side_effect=AssertionError("started")
    ):
        window.show_auto_fit()
    for control in (window.auto_fit_button, window.auto_fit_action):
        assert (
            not control.isEnabled()
            and "Save or discard Mask edits" in control.toolTip()
        )
    if resolve == "save":
        window.mask_save_button.click()
    elif resolve == "undo":
        window.mask_undo_button.click()
    else:
        assert window.close_mask_task("discard")
    assert window.auto_fit_button.isEnabled() and window.auto_fit_action.isEnabled()
