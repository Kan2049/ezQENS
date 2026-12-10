"""Round B: nested Qt loops, measured-data views and per-use widget disposal."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMenu,
    QWidget,
)
from shiboken6 import Shiboken
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_auto_fit import AutoFitGuiProblem, _wait_until
from test_gui_slice3_auto_fit import application as application
from test_gui_slice3_auto_fit import auto_fit_gui_problem as auto_fit_gui_problem

from ezqens.batch import MultiQFitOutcome
from ezqens.gui.dialogs import DialogChoice, RunEventQueue, choose_dialog
from ezqens.gui.unexpected_error import WorkerFailure
from ezqens.preprocessing import BoundarySide
from ezqens.workflow import ManualMultiQFitExecutionOutcome


def _deletes(application: QApplication) -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()


@pytest.fixture(params=["file", "input", "choice", "menu"])
def foreign_loop(
    request: pytest.FixtureRequest, application: QApplication
) -> Iterator[str]:
    yield str(request.param)


def _exec_foreign(kind: str, owner: QWidget, during: Mock) -> None:
    def probe() -> None:
        during()
        widget = QApplication.activePopupWidget() or QApplication.activeModalWidget()
        assert widget is not None
        widget.close()

    QTimer.singleShot(0, probe)
    if kind == "choice":
        choose_dialog(
            owner, "Test", "Synthetic", (DialogChoice("OK", "ok"),), cancel_value="ok"
        )
        return
    dialog: QDialog | QMenu
    if kind == "file":
        dialog = QFileDialog(owner)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    elif kind == "input":
        dialog = QInputDialog(owner)
    else:
        dialog = QMenu(owner)
        dialog.addAction("Synthetic")
    try:
        if isinstance(dialog, QMenu):
            dialog.exec(QPoint(10, 10))
        else:
            dialog.exec()
    finally:
        dialog.deleteLater()


def test_fit_run_events_defer_and_replay_in_order(
    case: Case, foreign_loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    queue = window._fit_all_q_events
    seen: list[int] = []
    # Exercise all four entry points, keeping their original generation checks.
    window._active_fit_all_q_generation = 7
    window._fit_all_q_live_statuses = None
    monkeypatch.setattr(
        window, "_finish_fit_all_q_run", lambda generation: seen.append(generation)
    )

    def during() -> None:
        window._on_fit_all_q_group_started(7, 0)
        window._on_fit_all_q_progress(
            6, cast(MultiQFitOutcome, None)
        )  # stale, ignored on replay
        window._on_fit_all_q_completed(7, cast(ManualMultiQFitExecutionOutcome, None))
        window._on_fit_all_q_failed(7, WorkerFailure("synthetic"))
        assert [
            cast(partial[None], event).func.__name__ for event in queue._events
        ] == [
            "_on_fit_all_q_group_started",
            "_on_fit_all_q_progress",
            "_on_fit_all_q_completed",
            "_on_fit_all_q_failed",
        ]
        assert not seen

    _exec_foreign(foreign_loop, window, Mock(side_effect=during))
    QTest.qWait(120)
    assert seen == [7, 7]
    assert not queue._events and not queue.timer.isActive()
    window._active_fit_all_q_generation = None


def test_stale_fit_run_events_drop_after_context_invalidation(case: Case) -> None:
    window = case.window
    window._active_fit_all_q_generation = 3

    def during() -> None:
        window._on_fit_all_q_group_started(3, 1)
        window._on_fit_all_q_completed(3, cast(ManualMultiQFitExecutionOutcome, None))
        window._active_fit_all_q_generation = None

    _exec_foreign("input", window, Mock(side_effect=during))
    QTest.qWait(120)
    assert window.dataset_view.current_group_index == 0
    assert not window._fit_all_q_events._events


def test_autofit_events_and_thread_finish_wait_for_naming(
    auto_fit_gui_problem: AutoFitGuiProblem,
    application: QApplication,
    foreign_loop: str,
) -> None:
    window, project, dataset, workflow, session, outcome, _successful = (
        auto_fit_gui_problem
    )
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    dialog._running = True
    dialog._active_run_generation = 4
    before = dialog.selection_status_label.text()

    def during() -> None:
        dialog._execution_progress(4, None)
        dialog._execution_completed(None)
        dialog._execution_failed(WorkerFailure("synthetic"))
        dialog._execution_thread_finished()
        assert len(dialog._run_events._events) == 4
        assert dialog.selection_status_label.text() == before
        assert dialog.is_running

    _exec_foreign(foreign_loop, dialog, Mock(side_effect=during))
    _wait_until(application, lambda: not dialog.is_running, timeout=5.0)
    assert "synthetic" in dialog.selection_status_label.text()
    assert not dialog._run_events._events
    dialog.deleteLater()


def test_queue_allows_own_modal_and_orders_reentrant_events(case: Case) -> None:
    owner = QDialog(case.window)
    queue = RunEventQueue(owner)
    seen: list[int] = []

    def during() -> None:
        assert not queue.defer(partial(seen.append, 1))
        owner.reject()

    QTimer.singleShot(0, during)
    owner.exec()
    owner.deleteLater()


@pytest.mark.parametrize("parented", [False, True])
def test_choice_dismissals_release_cpp_instances(
    case: Case, application: QApplication, parented: bool
) -> None:
    dialogs: list[QDialog] = []
    for _ in range(5):

        def dismiss() -> None:
            widget = QApplication.activeModalWidget()
            assert isinstance(widget, QDialog)
            dialogs.append(widget)
            widget.reject()

        QTimer.singleShot(0, dismiss)
        choose_dialog(
            case.window if parented else None,
            "Test",
            "Synthetic",
            (DialogChoice("OK", "ok"),),
            cancel_value="cancel",
        )
    _deletes(application)
    assert all(not Shiboken.isValid(dialog) for dialog in dialogs)


def test_manual_overlays_and_fit_preserve_measured_limits(case: Case) -> None:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    view = window.dataset_view
    axes = view.spectrum_axes
    assert axes is not None
    before = (axes.get_xlim(), axes.get_ylim())
    # Background preview is deliberately far outside the measured Y range.
    from test_gui_slice3_manual_fit import _set_runnable_background

    _set_runnable_background(window, upper=10000.0)
    assert window._manual_draft is not None
    model = window._manual_draft.setups[0].model
    assert model is not None and model.b0 is not None
    from dataclasses import replace

    window._manual_draft = window._manual_draft.with_model(
        0, replace(model, b0=replace(model.b0, current_value=9999.0))
    )
    window._refresh_manual_fit()
    assert view.spectrum_axes is not None
    np.testing.assert_allclose(view.spectrum_axes.get_xlim(), before[0])
    np.testing.assert_allclose(view.spectrum_axes.get_ylim(), before[1])
    case.fit()
    assert view.spectrum_axes is not None
    np.testing.assert_allclose(view.spectrum_axes.get_xlim(), before[0])
    np.testing.assert_allclose(view.spectrum_axes.get_ylim(), before[1])


@pytest.mark.parametrize("kind", ["workspace", "spectrum", "overview", "navigation"])
def test_per_use_menus_release_instances(
    case: Case, application: QApplication, kind: str
) -> None:
    menus: list[QMenu] = []
    view = case.window.dataset_view
    for _ in range(5):

        def dismiss() -> None:
            menu = QApplication.activePopupWidget()
            assert isinstance(menu, QMenu)
            menus.append(menu)
            menu.close()

        QTimer.singleShot(0, dismiss)
        if kind == "workspace":
            case.window.workspace._show_context_menu(QPoint(2, 2))
        elif kind == "spectrum":
            view._show_spectrum_context_menu(QPoint(2, 2))
        elif kind == "overview":
            view._show_overview_context_menu(QPoint(2, 2))
        else:
            view._show_navigation_q_context_menu(view, QPoint(2, 2))
        _deletes(application)
    assert len(menus) == 5
    assert all(not Shiboken.isValid(menu) for menu in menus)


def test_saved_mask_component_additions_preserve_axes(case: Case) -> None:
    from ezqens.workflow import ManualComponentKind

    window = case.window
    window.show_manual_fit(case.project, case.sample)
    window.enter_mask_task()
    assert window._mask_draft is not None
    assert window._mask_draft.set_auto_boundary(0, side=BoundarySide.LEFT, energy=-1.0)
    assert window._mask_draft.set_auto_boundary(0, side=BoundarySide.RIGHT, energy=1.0)
    window._refresh_mask_preview()
    assert window.save_mask_task()
    view = window.dataset_view
    assert view.spectrum_axes is not None
    before = (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim())
    for kind in (ManualComponentKind.ELASTIC, ManualComponentKind.LORENTZIAN):
        window._begin_manual_component_interaction(kind)
        window._complete_manual_component_interaction(
            kind,
            {
                "component_peak_center": 0.0,
                "component_peak_height": 10.0,
                "width_endpoint_energy": 0.5,
            },
        )
        assert view.spectrum_axes is not None
        np.testing.assert_allclose(view.spectrum_axes.get_xlim(), before[0])
        np.testing.assert_allclose(view.spectrum_axes.get_ylim(), before[1])


def test_autofit_worker_completes_inside_naming_prompt(
    auto_fit_gui_problem: AutoFitGuiProblem,
    application: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
) -> None:
    from threading import Event

    from test_gui_slice3_auto_fit import _candidate_branch, _select_only

    import ezqens.gui.auto_fit as auto_fit_module
    from ezqens.batch import MultiQExecutionStatus
    from ezqens.workflow import SelectedAutoFitMultiQResult

    window, project, dataset, workflow, session, outcome, successful = (
        auto_fit_gui_problem
    )
    selected = successful[0]
    result = SelectedAutoFitMultiQResult(
        MultiQExecutionStatus.COMPLETED,
        (selected.candidate,),
        (_candidate_branch(selected, 10),),
    )
    release = Event()

    def execute(*args: object, **kwargs: object) -> SelectedAutoFitMultiQResult:
        assert release.wait(5.0)
        return result

    monkeypatch.setattr(
        auto_fit_module, "continue_selected_auto_fit_candidates", execute
    )
    dialog = window._create_auto_fit_dialog(
        project, dataset, workflow, session.draft, outcome
    )
    _select_only(dialog, (selected,))
    assert dialog.run_selected_across_q()
    naming = QInputDialog(dialog)
    observed: list[bool] = []

    def probe() -> None:
        release.set()
        if dialog._worker_thread is not None:
            QTimer.singleShot(5, probe)
            return
        observed.append(dialog._run_result is None and dialog.is_running)
        naming.reject()

    QTimer.singleShot(0, probe)
    QTimer.singleShot(5000, naming.reject)
    naming.exec()
    naming.deleteLater()
    _wait_until(application, lambda: not dialog.is_running)
    assert observed == [True]
    assert dialog._run_result is result
    assert not qt_slot_errors
    dialog.deleteLater()


def test_reentrant_event_is_replayed_after_older_queued_events(case: Case) -> None:
    queue = RunEventQueue(case.window)
    seen: list[int] = []

    def handle(value: int) -> None:
        if queue.defer(partial(handle, value)):
            return
        seen.append(value)
        if value == 1:
            handle(3)

    def during() -> None:
        handle(1)
        handle(2)
        assert not seen

    _exec_foreign("choice", case.window, Mock(side_effect=during))
    QTest.qWait(120)
    assert seen == [1, 2, 3]
    assert not queue.timer.isActive()
