"""Regression coverage for the v1.0 GUI teardown and error-path audit."""

from __future__ import annotations

import sys
from collections.abc import Callable
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from PySide6.QtCore import (
    SIGNAL,
    QCoreApplication,
    QEvent,
    QEventLoop,
    QObject,
    Qt,
    QThread,
    QTimer,
)
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPlainTextEdit, QPushButton
from shiboken6 import isValid
from test_gui_audit import _error_reporter, _unexpected_error_dialogs
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_auto_fit import _candidate_branch, _wait_until
from test_gui_ui_round_3c import _apply_resolution, _open_autofit
from test_gui_ui_round_3c import spectrum_case as spectrum_case

from ezqens.batch import MultiQExecutionStatus
from ezqens.domain import DiagnosticSeverity
from ezqens.gui import auto_fit, main_window, manual_fit_all_q
from ezqens.gui.scientific_canvas import ScientificCanvas
from ezqens.workflow import (
    ManualMultiQFitExecutionOutcome,
    MultiQConstraintTransferPolicy,
    SelectedAutoFitMultiQResult,
    WorkflowDiagnostic,
    WorkflowDiagnosticCode,
    WorkflowError,
    fit_all_q_from_current_with_adoption,
    resolve_manual_fit_context,
)


def _app() -> QApplication:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    return app


@pytest.mark.parametrize("runner", ["AutoFit", "Fit to All Q"])
@pytest.mark.parametrize("ending", ["complete", "fail", "cancel"])
def test_worker_lifetime_until_main_thread_wait(
    spectrum_case: Case,
    monkeypatch: pytest.MonkeyPatch,
    runner: str,
    ending: str,
) -> None:
    case = spectrum_case
    window = case.window
    _apply_resolution(case)
    dialog = None
    hold = Event()
    started = Event()
    owner: QObject
    worker_class: type[QObject]
    if runner == "AutoFit":
        dialog = _open_autofit(case)
        (candidate,) = dialog.checked_candidates
        complete = SelectedAutoFitMultiQResult(
            MultiQExecutionStatus.COMPLETED,
            (candidate.candidate,),
            (_candidate_branch(candidate, 2, processed_groups=2),),
        )
        cancelled = SelectedAutoFitMultiQResult(
            MultiQExecutionStatus.CANCELLED,
            (candidate.candidate,),
            (),
        )

        def execute_auto(
            *_args: object, **kwargs: object
        ) -> SelectedAutoFitMultiQResult:
            started.set()
            assert hold.wait(5)
            if ending == "fail":
                raise RuntimeError("synthetic run error")
            cancel = kwargs["cancel_requested"]
            assert callable(cancel) and cancel() == (ending == "cancel")
            return cancelled if cancel() else complete

        monkeypatch.setattr(
            auto_fit, "continue_selected_auto_fit_candidates", execute_auto
        )
        owner, thread_attr, worker_attr = dialog, "_worker_thread", "_worker"
        start: Callable[[], object] = dialog.run_selected_across_q
        cancel_run: Callable[[], object] = dialog.request_cancel
        worker_class = auto_fit._SelectedCandidatesWorker
    else:
        case.fit()
        session = case.session

        def start_manual() -> None:
            fit, model = session.fit_result, session.draft.setup(0).model
            assert fit is not None and model is not None
            window._start_fit_all_q(session, fit, MultiQConstraintTransferPolicy(model))

        def execute_manual(
            *args: Any, **kwargs: Any
        ) -> ManualMultiQFitExecutionOutcome:
            started.set()
            assert hold.wait(5)
            if ending == "fail":
                raise RuntimeError("synthetic run error")
            assert kwargs["cancel_requested"]() == (ending == "cancel")
            return fit_all_q_from_current_with_adoption(*args, **kwargs)

        monkeypatch.setattr(
            manual_fit_all_q, "fit_all_q_from_current_with_adoption", execute_manual
        )
        monkeypatch.setattr(main_window, "show_message_dialog", lambda *_args: None)
        owner, thread_attr, worker_attr = (
            window,
            "_fit_all_q_thread",
            "_fit_all_q_worker",
        )
        start, cancel_run = start_manual, window._cancel_fit_all_q
        worker_class = manual_fit_all_q.FitAllQWorker

    waits: list[tuple[bool, bool, bool]] = []
    deletions: list[str] = []
    receivers: list[int] = []
    wait = QThread.wait

    def observe_wait(thread: QThread, *args: Any, **kwargs: Any) -> bool:
        waits.append(
            (
                QThread.currentThread() is _app().thread(),
                getattr(owner, thread_attr) is thread,
                getattr(owner, worker_attr) is not None,
            )
        )
        return wait(thread, *args, **kwargs)

    monkeypatch.setattr(QThread, "wait", observe_wait)
    monkeypatch.setattr(
        worker_class, "deleteLater", lambda _self: deletions.append("worker")
    )
    monkeypatch.setattr(
        QThread, "deleteLater", lambda _self: deletions.append("thread")
    )
    cycles = 3 if ending == "cancel" else 1
    try:
        for _ in range(cycles):
            hold.clear()
            started.clear()
            start()
            thread = getattr(owner, thread_attr)
            worker = getattr(owner, worker_attr)
            assert thread is not None and worker is not None
            try:
                assert started.wait(3)
                receivers.append(thread.receivers(SIGNAL("finished()")))
                assert thread.isRunning() and getattr(owner, worker_attr) is worker
                if ending == "cancel":
                    cancel_run()
            finally:
                hold.set()
            _wait_until(_app(), lambda: getattr(owner, thread_attr) is None)
            assert getattr(owner, worker_attr) is None
            if dialog is not None:
                assert not dialog.is_running
            else:
                assert window._active_fit_all_q_generation is None
                assert window.dataset_view.group_spinbox.isEnabled()
    finally:
        if dialog is not None:
            dialog.reject()
            dialog.deleteLater()
    assert waits == [(True, True, True)] * cycles
    assert receivers == [1] * cycles
    assert deletions == []


@pytest.mark.parametrize("replace_figure", [False, True])
def test_canvas_callback_errors_reach_excepthook(
    case: Case, qt_slot_errors: list[BaseException], replace_figure: bool
) -> None:
    canvas = case.window.dataset_view.canvas
    assert isinstance(canvas, ScientificCanvas)
    if replace_figure:
        replacement = Figure()
        replacement.set_canvas(canvas)
        canvas.figure = replacement
    error = RuntimeError("Matplotlib callback")

    def fail(_event: MouseEvent) -> None:
        raise error

    cid = canvas.mpl_connect("button_press_event", fail)
    canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", canvas, 0, 0)
    )
    canvas.mpl_disconnect(cid)
    assert qt_slot_errors == [error]
    qt_slot_errors.clear()


def test_unexpected_error_outlives_the_modal_prompt(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = QDialog(case.window)
    prompt.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    loop = QEventLoop()
    shown: list[QDialog] = []
    during_prompt: list[bool] = []

    def report() -> None:
        prompt.activateWindow()
        error = RuntimeError("error while prompt is open")
        sys.excepthook(type(error), error, None)

    def close_prompt(_entry: object) -> None:
        shown.extend(_unexpected_error_dialogs())
        during_prompt.append(prompt.isVisible())
        prompt.reject()

    def open_prompt() -> None:
        prompt.exec()
        loop.quit()

    with _error_reporter(monkeypatch) as reporter, monkeypatch.context() as patch:
        # Offscreen activation may leave the main window active during exec().
        # Supply the native active-window choice while exercising a real modal.
        patch.setattr(_app(), "activeWindow", lambda: prompt)
        reporter.reported.connect(close_prompt, Qt.ConnectionType.QueuedConnection)
        QTimer.singleShot(0, prompt, report)
        QTimer.singleShot(3000, prompt, prompt.reject)
        QTimer.singleShot(0, open_prompt)
        loop.exec()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not isValid(prompt)
        (dialog,) = shown
        assert isValid(dialog) and dialog.isVisible()
        assert dialog.parentWidget() is case.window
        assert during_prompt == [True]
        button = next(
            item
            for item in dialog.findChildren(QPushButton)
            if item.text() == "Show Details"
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        details = dialog.findChild(QPlainTextEdit)
        assert details is not None and details.isVisible()
        dialog.reject()


@pytest.mark.parametrize("action", ["Close Project", "Quit"])
@pytest.mark.parametrize("phase", ["Mask", "Q edits", "Project"])
def test_unexpected_prompt_error_leaves_window_open(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
    action: str,
    phase: str,
) -> None:
    from test_gui_unified_result import _REAL_QUIT

    window = case.window
    error = RuntimeError(f"unexpected error in {phase} prompt")

    def fail(*_args: object) -> bool:
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(window, "_resolve_quit", lambda: _REAL_QUIT(window))
        patch.setattr(
            window,
            {
                "Mask": "_resolve_mask_task_transition",
                "Q edits": "_allow_discard_q_drafts",
                "Project": "_maybe_save_project",
            }[phase],
            fail,
        )
        if action == "Quit":
            event = QCloseEvent()
            window.closeEvent(event)
            assert not event.isAccepted()
        else:
            assert not window.remove_project(case.project)
    assert window.isVisible() and case.project in window.workspace.projects
    assert qt_slot_errors == [error]
    qt_slot_errors.clear()


@pytest.mark.parametrize("blocked", ["fit-all", "mask", "unprepared"])
def test_workspace_autofit_availability_matches_entry_points(
    spectrum_case: Case, monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    case = spectrum_case
    window = case.window
    if blocked != "unprepared":
        _apply_resolution(case)
        assert window.auto_fit_action.isEnabled()
    if blocked == "fit-all":
        monkeypatch.setattr(window, "_active_fit_all_q_generation", 42)
        window._sync_manual_fit_entry()
    elif blocked == "mask":
        window.enter_mask_task()
        draft = window._mask_draft
        assert draft is not None
        assert draft.exclude_points(0, case.sample.dataset.spectra[0].energy > 0.499)
        window._refresh_mask_preview()
    (action,) = [
        item for item in case.menu(case.sample).actions() if item.text() == "AutoFit…"
    ]
    assert not action.isEnabled()
    assert action.toolTip() == window.auto_fit_action.toolTip()
    with monkeypatch.context() as patch:
        patch.setattr(
            main_window,
            "run_single_q_auto_fit",
            lambda *_args: pytest.fail("AutoFit ran"),
        )
        window.show_auto_fit(case.project, case.sample)


def test_workspace_autofit_checks_the_group_the_sample_will_open_on(
    spectrum_case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = spectrum_case
    window = case.window
    _apply_resolution(case)
    window.dataset_view.set_current_group(1)
    assert window.dataset_view.current_group_index == 1
    assert window.open_dataset(case.project, case.resolution)
    resolve = Mock(wraps=resolve_manual_fit_context)
    monkeypatch.setattr(main_window, "resolve_manual_fit_context", resolve)

    (action,) = [
        item for item in case.menu(case.sample).actions() if item.text() == "AutoFit…"
    ]

    assert action.isEnabled()
    assert resolve.call_count == 1
    assert resolve.call_args.args[2] == 1


def test_fit_all_q_unlocks_after_unexpected_completion_error(
    case: Case, monkeypatch: pytest.MonkeyPatch, qt_slot_errors: list[BaseException]
) -> None:
    case.fit()
    window = case.window
    session = case.session
    fit, model = session.fit_result, session.draft.setup(0).model
    assert fit is not None and model is not None
    generation = 42
    context = SimpleNamespace(generation=generation)
    outcome = fit_all_q_from_current_with_adoption(
        window._workflow_project_for(case.project),
        session.draft,
        anchor_group_index=0,
        current_fit=fit,
        transfer_policy=MultiQConstraintTransferPolicy(model),
    )
    window._active_fit_all_q_generation = generation
    window._fit_all_q_session = session
    monkeypatch.setattr(window, "_fit_all_q_run_context", context)
    monkeypatch.setattr(window, "_fit_all_q_context_is_current", lambda _context: True)
    window._set_fit_all_q_context_locked(True)
    window.dataset_view.set_q_navigation_enabled(False)
    error = RuntimeError("completion render failed")

    def fail(*_args: object) -> None:
        raise error

    monkeypatch.setattr(window, "_project_current_snapshot", fail)
    QTimer.singleShot(0, lambda: window._on_fit_all_q_completed(generation, outcome))
    _wait_until(_app(), lambda: bool(qt_slot_errors))
    assert qt_slot_errors == [error]
    qt_slot_errors.clear()
    assert window._active_fit_all_q_generation is None
    assert window.dataset_view.group_spinbox.isEnabled()
    assert window.manual_fit_editor.run_button.isEnabled()


@pytest.mark.parametrize("terminal", ["completed", "failed"])
def test_autofit_replays_finished_after_a_terminal_presentation_error(
    spectrum_case: Case,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
    terminal: str,
) -> None:
    from ezqens.gui.unexpected_error import WorkerFailure

    _apply_resolution(spectrum_case)
    dialog = _open_autofit(spectrum_case)
    dialog._running = True
    modal_open = True
    monkeypatch.setattr(dialog._run_events, "_foreign_dialog", lambda: modal_open)
    error = RuntimeError("terminal display failed")
    update = dialog._update_calculated_groups
    failing = True

    def fail() -> None:
        nonlocal failing
        if failing:
            failing = False
            raise error
        update()

    try:
        # A nested prompt holds both the terminal report and the unlock.
        monkeypatch.setattr(dialog, "_update_calculated_groups", fail)
        if terminal == "completed":
            (candidate,) = dialog.checked_candidates
            dialog._execution_completed(
                SelectedAutoFitMultiQResult(
                    MultiQExecutionStatus.CANCELLED,
                    (candidate.candidate,),
                    (),
                )
            )
        else:
            dialog._execution_failed(WorkerFailure("failed fit"))
        dialog._execution_thread_finished()
        assert dialog.is_running
        modal_open = False
        _wait_until(_app(), lambda: bool(qt_slot_errors))
        assert qt_slot_errors == [error]
        qt_slot_errors.clear()
        _wait_until(_app(), lambda: not dialog.is_running, timeout=1)
        assert dialog.cancel_button.text() == "Cancel"
    finally:
        dialog._running = False
        dialog.reject()
        dialog.deleteLater()


def test_error_report_controls_work_over_modal_autofit(
    spectrum_case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    _apply_resolution(spectrum_case)
    auto = _open_autofit(spectrum_case)
    states: list[tuple[bool, bool, str, bool]] = []
    clipboard = _app().clipboard()
    copy_details = Mock()
    monkeypatch.setattr(clipboard, "setText", copy_details)
    with _error_reporter(monkeypatch) as reporter:

        def inspect_report(_entry: object) -> None:
            reports = _unexpected_error_dialogs()
            if states or len(reports) != 1:
                return
            report = reports[0]
            details = report.findChild(QPlainTextEdit)
            assert details is not None
            if "Repeated 2 times" not in details.toPlainText():
                return
            buttons = {
                button.text(): button for button in report.findChildren(QPushButton)
            }
            on_top = _app().activeModalWidget() is report
            QTest.mouseClick(buttons["Show Details"], Qt.MouseButton.LeftButton)
            assert details.isVisible()
            QTest.mouseClick(buttons["Copy Details"], Qt.MouseButton.LeftButton)
            QTest.mouseClick(buttons["Close"], Qt.MouseButton.LeftButton)
            states.append(
                (
                    on_top,
                    not report.isVisible(),
                    details.toPlainText(),
                    _app().activeModalWidget() is auto,
                )
            )
            if report.isVisible():
                report.reject()
            auto.reject()

        def dispatch() -> None:
            error = RuntimeError("modal AutoFit error")
            for _ in range(2):
                sys.excepthook(type(error), error, None)

        reporter.reported.connect(inspect_report, Qt.ConnectionType.QueuedConnection)
        QTimer.singleShot(0, auto, dispatch)
        QTimer.singleShot(3000, auto, auto.reject)
        auto.exec()
    auto.deleteLater()
    ((on_top, closed, details, returned),) = states
    assert on_top and closed and returned
    copy_details.assert_called_once_with(details)


@pytest.mark.parametrize("runner", ["AutoFit", "Fit to All Q"])
@pytest.mark.parametrize("expected", [True, False])
def test_worker_errors_report_only_unexpected_failures(
    spectrum_case: Case,
    monkeypatch: pytest.MonkeyPatch,
    runner: str,
    expected: bool,
) -> None:
    case = spectrum_case
    window = case.window
    _apply_resolution(case)
    messages = Mock()
    monkeypatch.setattr(main_window, "show_message_dialog", messages)
    diagnostic = WorkflowDiagnostic(
        WorkflowDiagnosticCode.RESOLUTION_PREPARATION_FAILED,
        DiagnosticSeverity.ERROR,
        "test workflow refusal",
    )
    message = str(WorkflowError((diagnostic,))) if expected else "test worker failure"

    def fail_inside_worker(*_args: object, **_kwargs: object) -> None:
        assert QThread.currentThread() is not _app().thread()
        if expected:
            raise WorkflowError((diagnostic,))
        raise RuntimeError(message)

    auto = None
    if runner == "AutoFit":
        auto = _open_autofit(case)
        monkeypatch.setattr(
            auto_fit, "continue_selected_auto_fit_candidates", fail_inside_worker
        )
        start: Callable[[], object] = auto.run_selected_across_q
    else:
        case.fit()
        fit, model = case.session.fit_result, case.session.draft.setup(0).model
        assert fit is not None and model is not None
        policy = MultiQConstraintTransferPolicy(model)
        monkeypatch.setattr(
            manual_fit_all_q, "fit_all_q_from_current_with_adoption", fail_inside_worker
        )

        def start_manual() -> None:
            window._start_fit_all_q(case.session, fit, policy)

        start = start_manual

    reports: list[str] = []
    loop = QEventLoop()
    with _error_reporter(monkeypatch) as reporter:

        def read_report(_entry: object) -> None:
            for report in _unexpected_error_dialogs():
                details = report.findChild(QPlainTextEdit)
                assert details is not None
                reports.append(details.toPlainText())
                report.reject()

        reporter.reported.connect(read_report, Qt.ConnectionType.QueuedConnection)
        poll = QTimer()
        poll.setInterval(10)
        idle_seen = False

        def stop_when_finished() -> None:
            nonlocal idle_seen
            running = (
                auto.is_running or auto._worker_thread is not None
                if auto is not None
                else window._fit_all_q_thread is not None
                or window._active_fit_all_q_generation is not None
            )
            # The report is delivered by a queued signal after terminal cleanup.
            if not running and idle_seen:
                loop.quit()
            idle_seen = not running

        poll.timeout.connect(stop_when_finished)
        QTimer.singleShot(0, start)
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        timeout.start(3000)
        poll.start()
        loop.exec()
        _app().processEvents()
        assert timeout.isActive()
        poll.stop()
        timeout.stop()

    if auto is not None:
        assert not auto.is_running and auto._worker_thread is None
        assert auto.selection_status_label.text() == f"Run failed: {message}"
        assert auto.cancel_button.isEnabled()
        auto.reject()
        auto.deleteLater()
        messages.assert_not_called()
    else:
        assert window.dataset_view.group_spinbox.isEnabled()
        if expected:
            messages.assert_called_once_with(window, "Fit to All Q", message)
        else:
            messages.assert_not_called()
    if expected:
        assert reports == []
    else:
        (details,) = reports
        assert "in fail_inside_worker" in details
        assert f"RuntimeError: {message}" in details
