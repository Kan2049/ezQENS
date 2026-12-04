"""Deterministic regressions for presentation-only queue delivery."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from types import MethodType
from typing import cast

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QThread
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_auto_fit import AutoFitGuiProblem, _candidate_branch, _select_only
from test_gui_slice3_auto_fit import application as application
from test_gui_slice3_auto_fit import auto_fit_gui_problem as auto_fit_gui_problem
from test_gui_slice3_manual_fit import _sample

import ezqens.gui.auto_fit as auto_module
import ezqens.gui.main_window as main_module
import ezqens.gui.manual_fit_all_q as worker_module
from ezqens.batch import MultiQExecutionStatus, MultiQFitOutcome, MultiQFitStatus
from ezqens.gui.auto_fit import ResultNamesDialog
from ezqens.gui.dialogs import choose_dialog
from ezqens.preprocessing import FittingRange
from ezqens.workflow import (
    BoundaryCoordinates,
    ManualMultiQFitExecutionOutcome,
    MultiQConstraintTransferPolicy,
    SelectedAutoFitMultiQResult,
    fit_all_q_from_current_with_adoption,
    open_project,
)

# Capture before the legacy autouse fixture suppresses quit prompts.
_REAL_QUIT = main_module.MainWindow._resolve_quit


@dataclass
class ManualRun:
    release: Event
    thread: QThread
    results: list[ManualMultiQFitExecutionOutcome]

    def finish(self) -> None:
        loop = QEventLoop()
        self.thread.finished.connect(loop.quit)
        self.release.set()
        loop.exec()
        QCoreApplication.sendPostedEvents()
        assert len(self.results) == 1


def _modal(owner: QDialog | main_module.MainWindow) -> QInputDialog:
    dialog = QInputDialog(owner)
    dialog.open()
    assert QApplication.activeModalWidget() is dialog
    return dialog


def _start_manual(
    case: Case, monkeypatch: pytest.MonkeyPatch, *, progress: Event | None = None
) -> ManualRun:
    case.fit()
    release = Event()
    results: list[ManualMultiQFitExecutionOutcome] = []
    original = fit_all_q_from_current_with_adoption

    def execute(*args: object, **kwargs: object) -> ManualMultiQFitExecutionOutcome:
        if progress is None:
            release.wait()
        else:
            callback = kwargs["progress_callback"]
            assert callable(callback)

            def publish(outcome: MultiQFitOutcome) -> None:
                callback(outcome)
                if outcome.group_index == 0:
                    progress.set()
                    release.wait()

            kwargs["progress_callback"] = publish
        result = original(*args, **kwargs)  # type: ignore[arg-type]
        results.append(result)
        return result

    monkeypatch.setattr(worker_module, "fit_all_q_from_current_with_adoption", execute)
    current = case.session.result_workspace.current_result
    assert current is not None
    anchor = current.point(0).fit_result
    model = case.session.draft.setup(0).model
    assert anchor is not None and model is not None
    case.window._start_fit_all_q(
        case.session, anchor, MultiQConstraintTransferPolicy(model)
    )
    thread = case.window._fit_all_q_thread
    assert thread is not None
    return ManualRun(release, thread, results)


def _assert_delivered(case: Case, run: ManualRun) -> None:
    result = case.session.result_workspace.current_result
    assert result is run.results[0].snapshot.result
    assert case.session.draft is run.results[0].adopted_draft
    assert all(result.outcome(i).status is MultiQFitStatus.SUCCESS for i in range(2))


@pytest.mark.parametrize("modal", [False, True])
def test_unrelated_import_preserves_real_worker_completion(
    case: Case, monkeypatch: pytest.MonkeyPatch, modal: bool
) -> None:
    run = _start_manual(case, monkeypatch)
    dialog = _modal(case.window) if modal else None
    if modal:
        run.finish()
    case.window.workspace.add_dataset(
        case.project, replace(_sample(), source_reference="Unrelated")
    )
    if not modal:
        run.finish()
    if dialog is not None:
        dialog.reject()
        dialog.deleteLater()
        case.window._fit_all_q_events._replay()
    _assert_delivered(case, run)


@pytest.mark.parametrize("changed", ["sample", "selection", "resolution"])
def test_own_input_change_rejects_real_worker_completion(
    case: Case, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    run = _start_manual(case, monkeypatch)
    before = case.session.result_workspace.current_result
    dialog = _modal(case.window)
    run.finish()
    if changed == "selection":
        mask = case.sample.auto_mask
        assert mask is not None and mask.selection is not None
        selection = replace(
            mask.selection, ranges=(FittingRange(-1, 1), *mask.selection.ranges[1:])
        )
        replacement = replace(case.sample, auto_mask=replace(mask, selection=selection))
        case.project.datasets[case.project.datasets.index(case.sample)] = replacement
        case.window._open_dataset = replacement
    else:
        old = case.sample if changed == "sample" else case.resolution
        spectrum = old.dataset.spectra[0]
        dataset = replace(
            old.dataset,
            spectra=(
                replace(spectrum, intensity=spectrum.intensity * 1.1),
                *old.dataset.spectra[1:],
            ),
        )
        replacement = replace(old, dataset=dataset)
        case.project.datasets[case.project.datasets.index(old)] = replacement
        if changed == "sample":
            case.window._open_dataset = replacement
    dialog.reject()
    dialog.deleteLater()
    case.window._fit_all_q_events._replay()
    assert case.session.result_workspace.current_result is before


def test_manual_cancel_delivers_completed_result_first(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _start_manual(case, monkeypatch)
    dialog = _modal(case.window)
    run.finish()
    case.window._cancel_fit_all_q()
    _assert_delivered(case, run)
    assert case.window._active_fit_all_q_generation is None
    dialog.reject()
    dialog.deleteLater()


def test_live_manual_cancel_keeps_finished_anchor(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    progressed = Event()
    run = _start_manual(case, monkeypatch, progress=progressed)
    progressed.wait()
    case.window._cancel_fit_all_q()
    run.finish()
    current = case.session.result_workspace.current_result
    assert current is run.results[0].snapshot.result
    assert current.outcome(0).status is MultiQFitStatus.SUCCESS
    assert current.outcome(1).status is MultiQFitStatus.NOT_RUN


def _auto_pending(
    problem: AutoFitGuiProblem, monkeypatch: pytest.MonkeyPatch
) -> tuple[
    auto_module.AutoFitCandidateDialog, QInputDialog, SelectedAutoFitMultiQResult
]:
    window, project, dataset, workflow, session, outcome, successful = problem
    selected = successful[0]
    result = SelectedAutoFitMultiQResult(
        MultiQExecutionStatus.COMPLETED,
        (selected.candidate,),
        (_candidate_branch(selected, 10),),
    )
    release = Event()

    def execute(*args: object, **kwargs: object) -> SelectedAutoFitMultiQResult:
        release.wait()
        return result

    monkeypatch.setattr(auto_module, "continue_selected_auto_fit_candidates", execute)
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    _select_only(dialog, (selected,))
    assert dialog.run_selected_across_q()
    naming = _modal(dialog)
    thread = dialog._worker_thread
    assert thread is not None
    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    release.set()
    loop.exec()
    QCoreApplication.sendPostedEvents()
    assert dialog._run_result is None
    return dialog, naming, result


@pytest.mark.parametrize("action", ["cancel", "button", "close", "esc", "reject"])
@pytest.mark.parametrize("save_after", [False, True])
def test_auto_user_action_delivers_completion_and_preserves_outcome(
    auto_fit_gui_problem: AutoFitGuiProblem,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    save_after: bool,
) -> None:
    dialog, naming, result = _auto_pending(auto_fit_gui_problem, monkeypatch)
    dialog._save_after_run = save_after
    saved: list[bool] = []

    def save() -> None:
        saved.append(True)
        dialog.accept()

    monkeypatch.setattr(dialog, "_save_checked_branches", save)
    if action == "cancel":
        assert not dialog.request_cancel()
    elif action == "button":
        dialog._cancel_or_reject()
    elif action == "close":
        dialog.close()
    elif action == "reject":
        dialog.reject()
    else:
        QApplication.sendEvent(
            dialog,
            QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
            ),
        )
    assert dialog._run_result is result
    assert dialog.executed_branches == result.branches
    assert not dialog.is_running
    assert dialog.cancel_button.text() == "Cancel"
    assert "cancelled" not in dialog.selection_status_label.text().lower()
    assert saved == ([True] if save_after else [])
    naming.reject()
    naming.deleteLater()
    dialog.deleteLater()


@pytest.mark.parametrize(
    ("choice", "delivery"),
    [
        (choice, delivery)
        for choice in ("save", "discard", "cancel")
        for delivery in ("before", "prompt", "naming")
        if choice == "save" or delivery != "naming"
    ]
    + [("panel_cancel", "naming")],
)
def test_close_decision_uses_delivered_real_result(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delivery: str,
    choice: str,
) -> None:
    destination = tmp_path / "queued.ezqens"
    run = _start_manual(case, monkeypatch)
    generation = -1
    if delivery == "before":
        modal = _modal(case.window)
        run.finish()
        modal.reject()
        modal.deleteLater()
    else:
        # Enter the stopped-worker close path with a real completion posted
        # during the nested prompt, without keeping a physical thread alive.
        # The real worker has already produced the same immutable evidence.
        modal = _modal(case.window)
        run.finish()
        active_generation = case.window._active_fit_all_q_generation
        assert active_generation is not None
        generation = active_generation
        case.window._fit_all_q_events.clear()
        modal.reject()
        modal.deleteLater()
    actual_choose = choose_dialog

    def choose(*args: object, **kwargs: object) -> str:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QPushButton

        def respond() -> None:
            widget = QApplication.activeModalWidget()
            assert isinstance(widget, QDialog)
            if delivery == "prompt":
                case.window._on_fit_all_q_completed(generation, run.results[0])
            label = {
                "save": "Save",
                "discard": "Don't Save",
                "cancel": "Cancel",
                "panel_cancel": "Save",
            }[choice]
            next(
                b for b in widget.findChildren(QPushButton) if b.text() == label
            ).click()

        QTimer.singleShot(0, respond)
        return actual_choose(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(main_module, "choose_dialog", choose)

    def choose_path(_project: object) -> Path | None:
        if delivery == "naming":
            modal = _modal(case.window)
            case.window._on_fit_all_q_completed(generation, run.results[0])
            modal.reject()
            modal.deleteLater()
        return None if choice == "panel_cancel" else destination

    monkeypatch.setattr(case.window, "_choose_project_destination", choose_path)
    with monkeypatch.context() as context:
        context.setattr(
            case.window, "_resolve_quit", MethodType(_REAL_QUIT, case.window)
        )
        closed = case.window.close()
    assert closed is (choice in ("save", "discard"))
    # A cancelled file panel can leave the queued event for normal replay.
    case.window._fit_all_q_events.flush()
    _assert_delivered(case, run)
    if choice == "save":
        loaded = open_project(destination)
        result = loaded.fittings[0].workspace.current_result
        assert result is not None and result.fitted_count == 2
    else:
        assert not destination.exists()
    assert case.window.isVisible() is (choice in ("cancel", "panel_cancel"))


@pytest.mark.parametrize("xscale", ["linear", "log", "symlog"])
@pytest.mark.parametrize("yscale", ["linear", "log", "symlog"])
def test_mask_artists_do_not_change_measured_view(
    case: Case, xscale: str, yscale: str
) -> None:
    view = case.window.dataset_view
    # The only Log-Y-visible point is at zero energy, far inside the handles.
    data = case.sample.dataset
    spectrum = replace(
        data.spectra[0], intensity=np.array([-1.0, -1.0, 3.0, -1.0, -1.0])
    )
    view.dataset = replace(data, spectra=(spectrum, *data.spectra[1:]))
    view.y_scale = yscale
    view.selection = None
    view._draw(preserve_view=False)
    assert view.spectrum_axes is not None
    view.spectrum_axes.set_xscale(xscale)
    view.spectrum_axes.autoscale(enable=True, axis="x")
    before = (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim())
    view.set_mask_boundary_coordinates(
        tuple(BoundaryCoordinates(-2.0, 2.0) for _ in data.spectra)
    )
    # Draw on the same axes with the requested X scale, as the reported repro.
    # Entering Mask preserves the existing view, including unusual X scales.
    view._capture_spectrum_limits()
    view.mask_inspection_mode = True
    view.spectrum_axes.clear()
    view.spectrum_axes.set_xscale(xscale)
    view._draw_spectrum(cast("object", view.dataset), view.spectrum_axes)  # type: ignore[arg-type]
    np.testing.assert_allclose(view.spectrum_axes.get_xlim(), before[0])
    np.testing.assert_allclose(view.spectrum_axes.get_ylim(), before[1])


def test_flush_ignores_modal_and_keeps_reentrant_fifo(case: Case) -> None:
    from functools import partial

    from ezqens.gui.dialogs import RunEventQueue

    queue = RunEventQueue(case.window)
    dialog = _modal(case.window)
    seen: list[int] = []

    def handle(value: int) -> None:
        if queue.defer(partial(handle, value)):
            return
        seen.append(value)
        if value == 1:
            handle(3)

    handle(1)
    handle(2)
    queue.flush()
    assert seen == [1, 2, 3]
    assert not queue.pending and not queue.timer.isActive()
    dialog.reject()
    dialog.deleteLater()


def test_auto_live_cancel_keeps_partial_outcome(
    auto_fit_gui_problem: AutoFitGuiProblem, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, project, dataset, workflow, session, outcome, successful = (
        auto_fit_gui_problem
    )
    selected = successful[0]
    result = SelectedAutoFitMultiQResult(
        MultiQExecutionStatus.CANCELLED,
        (selected.candidate,),
        (
            _candidate_branch(
                selected, 10, status=MultiQExecutionStatus.CANCELLED, processed_groups=1
            ),
        ),
    )
    release = Event()

    def execute(*args: object, **kwargs: object) -> SelectedAutoFitMultiQResult:
        release.wait()
        cancelled = kwargs["cancel_requested"]
        assert callable(cancelled) and cancelled()
        return result

    monkeypatch.setattr(auto_module, "continue_selected_auto_fit_candidates", execute)
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    _select_only(dialog, (selected,))
    assert dialog.run_selected_across_q()
    dialog._save_after_run = True
    assert dialog.request_cancel()
    assert not dialog._save_after_run
    assert dialog.cancel_button.text() == "Cancelling…"
    loop = QEventLoop()
    thread = dialog._worker_thread
    assert thread is not None
    thread.finished.connect(loop.quit)
    release.set()
    loop.exec()
    assert dialog._run_result is result
    assert dialog.executed_branches == result.branches
    assert "cancelled" in dialog.selection_status_label.text()
    dialog.deleteLater()


def test_transfer_dialog_unrelated_import_does_not_block_start(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from ezqens.gui.manual_fit_all_q import FitAllQTransferDialog

    case.fit()

    def accept(dialog: FitAllQTransferDialog) -> int:
        case.window.workspace.add_dataset(
            case.project, replace(_sample(), source_reference="Unrelated")
        )
        return QDialog.DialogCode.Accepted

    start = Mock()
    monkeypatch.setattr(FitAllQTransferDialog, "exec", accept)
    monkeypatch.setattr(case.window, "_start_fit_all_q", start)
    case.window._show_fit_all_q()
    start.assert_called_once()


def _presented_auto_action(
    dialog: auto_module.AutoFitCandidateDialog, action: str
) -> None:
    if action == "button":
        dialog.cancel_button.click()
    elif action == "esc":
        QApplication.sendEvent(
            dialog,
            QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
            ),
        )
    elif action == "close":
        dialog.close()
    else:
        assert action == "reject"
        dialog.reject()


def _start_presented_auto(
    problem: AutoFitGuiProblem, monkeypatch: pytest.MonkeyPatch
) -> tuple[
    auto_module.AutoFitCandidateDialog,
    Event,
    QEventLoop,
    list[SelectedAutoFitMultiQResult],
]:
    from ezqens.workflow import continue_selected_auto_fit_candidates

    window, project, dataset, workflow, session, outcome, successful = problem
    selected = successful[0]
    release = Event()
    results: list[SelectedAutoFitMultiQResult] = []

    def execute(*args: object, **kwargs: object) -> SelectedAutoFitMultiQResult:
        release.wait()
        result = continue_selected_auto_fit_candidates(*args, **kwargs)  # type: ignore[arg-type]
        results.append(result)
        return result

    monkeypatch.setattr(auto_module, "continue_selected_auto_fit_candidates", execute)
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    _select_only(dialog, (selected,))
    dialog.show()
    assert dialog.run_selected_across_q()
    loop = QEventLoop()
    thread = dialog._worker_thread
    assert thread is not None
    thread.finished.connect(loop.quit)
    return dialog, release, loop, results


@pytest.mark.parametrize("blocker_kind", ["popup", "modal"])
@pytest.mark.parametrize("action", ["button", "esc", "close", "reject"])
@pytest.mark.parametrize("save_after", [False, True])
def test_presented_running_action_keeps_completed_branches_open(
    auto_fit_gui_problem: AutoFitGuiProblem,
    monkeypatch: pytest.MonkeyPatch,
    blocker_kind: str,
    action: str,
    save_after: bool,
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMenu, QWidget

    dialog, release, loop, results = _start_presented_auto(
        auto_fit_gui_problem, monkeypatch
    )
    dialog._save_after_run = save_after
    blocker: QWidget
    if blocker_kind == "popup":
        blocker = QMenu(dialog)
        blocker.addAction("Preview display")
        blocker.popup(dialog.mapToGlobal(dialog.rect().center()))
        assert QApplication.activePopupWidget() is blocker
    else:
        blocker = _modal(dialog)
    release.set()
    loop.exec()
    assert results[0].status is MultiQExecutionStatus.COMPLETED
    assert dialog._run_result is None and dialog.is_running
    assert dialog.isVisible() and dialog.cancel_button.isEnabled()
    assert dialog.cancel_button.text() == "Cancel run"
    blocker.close()
    blocker.deleteLater()
    assert dialog.is_running  # No event pumping between dismissal and action.
    naming: list[ResultNamesDialog] = []
    original_exec = ResultNamesDialog.exec

    def cancel_names(prompt: ResultNamesDialog) -> int:
        naming.append(prompt)
        # Escape the real naming prompt while the outer user action is flushing.
        QTimer.singleShot(
            0,
            lambda: QApplication.sendEvent(
                prompt,
                QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_Escape,
                    Qt.KeyboardModifier.NoModifier,
                ),
            ),
        )
        return original_exec(prompt)

    monkeypatch.setattr(ResultNamesDialog, "exec", cancel_names)
    texts: list[str] = []
    original_text = dialog.cancel_button.setText

    def set_text(text: str) -> None:
        texts.append(text)
        original_text(text)

    monkeypatch.setattr(dialog.cancel_button, "setText", set_text)
    _presented_auto_action(dialog, action)
    assert dialog.isVisible() and not dialog._finalized
    assert not dialog.is_running and dialog._run_result is results[0]
    assert dialog.executed_branches == results[0].branches
    assert len(naming) == int(save_after)
    assert "Cancelling…" not in texts
    assert dialog.cancel_button.text() == "Cancel"
    assert not dialog._run_events.pending
    dialog.reject()  # A subsequent idle dismiss still closes normally.
    assert not dialog.isVisible()
    dialog.deleteLater()


@pytest.mark.parametrize("action", ["button", "esc", "close", "reject"])
@pytest.mark.parametrize("save_after", [False, True])
def test_presented_live_cancel_retains_existing_behaviour(
    auto_fit_gui_problem: AutoFitGuiProblem,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    save_after: bool,
) -> None:
    dialog, release, loop, results = _start_presented_auto(
        auto_fit_gui_problem, monkeypatch
    )
    dialog._save_after_run = save_after
    _presented_auto_action(dialog, action)
    assert dialog.isVisible() and dialog.is_running
    assert dialog.cancel_button.text() == "Cancelling…"
    assert dialog._cancel_event is not None and dialog._cancel_event.is_set()
    assert not dialog._save_after_run
    release.set()
    loop.exec()
    assert results[0].status is MultiQExecutionStatus.CANCELLED
    assert dialog.executed_branches == results[0].branches
    assert (
        results[0].branches[0].branch_result.outcome(0).status
        is MultiQFitStatus.SUCCESS
    )
    assert dialog.isVisible() and not dialog.is_running
    dialog.reject()
    dialog.deleteLater()


@pytest.mark.parametrize("action", ["button", "esc", "close", "reject"])
def test_presented_idle_actions_close(
    auto_fit_gui_problem: AutoFitGuiProblem, action: str
) -> None:
    window, project, dataset, workflow, session, outcome, _successful = (
        auto_fit_gui_problem
    )
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    dialog.show()
    assert not dialog.is_running
    _presented_auto_action(dialog, action)
    assert not dialog.isVisible() and dialog._finalized
    assert dialog.result() == QDialog.DialogCode.Rejected
    dialog.deleteLater()


@pytest.mark.parametrize("action", ["button", "esc", "close", "reject"])
def test_presented_action_leaves_flushed_finalization_untouched(
    auto_fit_gui_problem: AutoFitGuiProblem,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    dialog, release, loop, results = _start_presented_auto(
        auto_fit_gui_problem, monkeypatch
    )
    dialog._save_after_run = True
    blocker = _modal(dialog)
    release.set()
    loop.exec()
    blocker.reject()
    blocker.deleteLater()
    finished: list[int] = []
    dialog.finished.connect(finished.append)
    monkeypatch.setattr(dialog, "_save_checked_branches", dialog.accept)
    _presented_auto_action(dialog, action)
    assert dialog._run_result is results[0]
    assert dialog.executed_branches == results[0].branches
    assert not dialog.isVisible() and dialog._finalized
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert finished == [QDialog.DialogCode.Accepted]
    dialog.deleteLater()
