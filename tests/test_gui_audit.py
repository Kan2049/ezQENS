"""Regression cases for the GUI audit on synthetic inputs."""

from __future__ import annotations

import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QEventLoop,
    QObject,
    QPoint,
    QPointF,
    QSettings,
    Qt,
    QThread,
    QTimer,
)
from PySide6.QtGui import QFontMetrics, QMouseEvent, QPaintEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
    QToolButton,
    QWidget,
)
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_manual_fit import _transfer_metadata

from ezqens.batch import MultiQFitOutcome, MultiQFitStatus
from ezqens.domain import DiagnosticSeverity, QBins
from ezqens.fitting import (
    ManualFitDiagnosticCode,
    ManualFitReadinessDiagnostic,
    ManualParameterIntent,
)
from ezqens.gui import application, main_window, masking, q_editor
from ezqens.gui.manual_fit_all_q import FitAllQTransferDialog, TransferDefaultsStore
from ezqens.gui.unexpected_error import (
    UnexpectedErrorReporter,
    install_unexpected_error_reporter,
)
from ezqens.preprocessing import BoundarySide
from ezqens.resolution import ResolutionDiagnostic
from ezqens.workflow import (
    ManualFitDraft,
    ManualFitExecutionOutcome,
    ManualLorentzianState,
    ManualWorkflowReadiness,
    WorkflowDiagnostic,
    WorkflowDiagnosticCode,
    WorkflowProject,
    run_and_adopt_manual_fit,
)


@contextmanager
def _error_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[UnexpectedErrorReporter]:
    with monkeypatch.context() as patch:
        patch.setattr(sys, "excepthook", sys.__excepthook__)
        patch.setattr(threading, "excepthook", threading.__excepthook__)
        app = application.create_application()
        install_unexpected_error_reporter(app)
        reporter = app.findChild(UnexpectedErrorReporter)
        assert reporter is not None
        try:
            yield reporter
        finally:
            reporter.deleteLater()
            QCoreApplication.sendPostedEvents(reporter, QEvent.Type.DeferredDelete)


def _unexpected_error_dialogs() -> list[QDialog]:
    return [
        dialog
        for dialog in QApplication.topLevelWidgets()
        if isinstance(dialog, QDialog) and dialog.windowTitle() == "Unexpected Error"
    ]


def test_unexpected_error_reporter_routes_and_coalesces(
    case: Case, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = QEventLoop()
    entries: list[object] = []
    user_event = QEvent.Type.User
    filtered_event = QEvent.Type(QEvent.registerEventType())

    def received(entry: object) -> None:
        entries.append(entry)
        if len(entries) == 9:
            loop.quit()

    def boom() -> None:
        raise RuntimeError("slot boom")

    class BrokenWidget(QWidget):
        painted = False

        def event(self, event: QEvent) -> bool:
            if event.type() == user_event:
                raise ValueError("event override boom")
            return super().event(event)

        def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
            if not self.painted:
                self.painted = True
                raise ValueError("paintEvent override boom")
            super().paintEvent(event)

        def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
            raise ValueError("mousePressEvent override boom")

    class BrokenFilter(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
            if event.type() == filtered_event:
                raise ValueError("eventFilter override boom")
            return super().eventFilter(watched, event)

    class BrokenQtThread(QThread):
        def run(self) -> None:
            raise LookupError("QThread.run boom")

    def fail_in_thread() -> None:
        raise LookupError("thread boom")

    widget = BrokenWidget(case.window)
    event_filter = BrokenFilter(widget)
    widget.installEventFilter(event_filter)
    worker = BrokenQtThread(case.window)

    def report_errors() -> None:
        threading_worker = threading.Thread(target=fail_in_thread)
        threading_worker.start()
        threading_worker.join()
        worker.start()
        QTimer.singleShot(0, boom)
        QTimer.singleShot(0, boom)
        widget.show()
        QCoreApplication.postEvent(widget, QEvent(user_event))
        QCoreApplication.postEvent(widget, QEvent(filtered_event))
        QCoreApplication.postEvent(
            widget,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(4, 4),
                QPointF(widget.mapToGlobal(QPoint(4, 4))),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        try:
            raise OSError("hook boom")
        except OSError as error:
            sys.excepthook(type(error), error, error.__traceback__)

    with _error_reporter(monkeypatch) as reporter:
        reporter.reported.connect(received, Qt.ConnectionType.QueuedConnection)
        QTimer.singleShot(0, report_errors)
        QTimer.singleShot(3000, loop, loop.quit)
        loop.exec()
        assert worker.wait(3000)
        dialogs = _unexpected_error_dialogs()
        assert len(dialogs) == 1
        dialog = dialogs[0]
        buttons = {button.text(): button for button in dialog.findChildren(QPushButton)}
        details = dialog.findChild(QPlainTextEdit)
        assert details is not None and not details.isVisible()
        buttons["Show Details"].click()
        text = details.toPlainText()
        assert details.isVisible() and text.count("RuntimeError: slot boom") == 1
        for line in (
            "Repeated 2 times",
            "LookupError: thread boom",
            "QThread.run boom",
            "event override boom",
            "paintEvent override boom",
            "mousePressEvent override boom",
            "eventFilter override boom",
            "OSError: hook boom",
            "Traceback",
        ):
            assert line in text
        buttons["Copy Details"].click()
        assert QApplication.clipboard().text() == text and dialog.isVisible()
        dialog.reject()
        assert case.window.isVisible()
        printed = capsys.readouterr().err
        assert printed.count("RuntimeError: slot boom") == 2
        assert "LookupError: thread boom" in printed
        assert "OSError: hook boom" in printed


def test_unexpected_error_is_shown_inside_a_nested_dialog_exec(
    case: Case, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = QEventLoop()
    modal = QDialog(case.window)
    observed: list[tuple[bool, str]] = []

    def fail_inside_modal() -> None:
        raise RuntimeError("slot boom inside nested exec")

    def observe(_entry: object) -> None:
        try:
            for dialog in _unexpected_error_dialogs():
                details = dialog.findChild(QPlainTextEdit)
                assert details is not None
                observed.append((modal.isVisible(), details.toPlainText()))
                dialog.reject()
        finally:
            modal.reject()

    def open_modal() -> None:
        QTimer.singleShot(0, fail_inside_modal)
        QTimer.singleShot(3000, modal, modal.reject)
        modal.exec()
        loop.quit()

    with _error_reporter(monkeypatch) as reporter:
        reporter.reported.connect(observe, Qt.ConnectionType.QueuedConnection)
        QTimer.singleShot(0, open_modal)
        loop.exec()
        ((during_exec, details),) = observed
        assert during_exec
        assert "RuntimeError: slot boom inside nested exec" in details
        assert "RuntimeError: slot boom inside nested exec" in capsys.readouterr().err
        assert case.window.isVisible()


def test_unexpected_error_before_exec_prints_without_opening_a_dialog(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with _error_reporter(monkeypatch):
        loop = QEventLoop()
        try:
            raise RuntimeError("before exec")
        except RuntimeError as error:
            sys.excepthook(type(error), error, error.__traceback__)
        QTimer.singleShot(0, loop.quit)
        loop.exec()
        assert not _unexpected_error_dialogs()
        printed = capsys.readouterr().err
        assert "Traceback" in printed and "RuntimeError: before exec" in printed


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
def test_control_exceptions_do_not_open_unexpected_error_dialog(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: type[BaseException],
) -> None:
    with _error_reporter(monkeypatch):
        loop = QEventLoop()

        def report_control_exception() -> None:
            try:
                if kind is KeyboardInterrupt:
                    signal.default_int_handler(signal.SIGINT, None)
                else:
                    sys.exit(0)
            except (KeyboardInterrupt, SystemExit) as error:
                sys.excepthook(type(error), error, error.__traceback__)
            QTimer.singleShot(0, loop.quit)

        QTimer.singleShot(0, report_control_exception)
        loop.exec()
        assert not _unexpected_error_dialogs()
        assert kind.__name__ in capsys.readouterr().err


def test_resolution_preparation_diagnostics_include_group_q_and_reason(
    case: Case,
) -> None:
    bins = case.sample.dataset.q_bins
    assert bins is not None
    detail = ResolutionDiagnostic(
        "synthetic",
        DiagnosticSeverity.ERROR,
        "Resolution has no usable support",
        1,
        "Group 2",
    )
    readiness = ManualWorkflowReadiness(
        False,
        None,
        (
            WorkflowDiagnostic(
                WorkflowDiagnosticCode.RESOLUTION_PREPARATION_FAILED,
                DiagnosticSeverity.ERROR,
                "The applied Resolution could not be prepared",
                resolution_diagnostics=(detail,),
            ),
        ),
    )
    editor = case.window.manual_fit_editor
    editor.set_state(None, (), readiness, diagnostic_q_bins=bins)
    for text in (editor.status_label.toolTip(), editor.diagnostics_label.text()):
        assert "Group 2 · Q = 0.6" in text
        assert "Group Group" not in text
        assert detail.message in text


def _dave_file(
    path: Path,
    group_energies: tuple[tuple[str, ...], ...],
    *,
    labels: tuple[str, ...] | None = None,
) -> Path:
    lines = ["#X Units: Energy / meV", "#Y Units: counts", "#Begin"]
    for index, energies in enumerate(group_energies):
        label = str(index + 1) if labels is None else labels[index]
        lines.extend((f"#Group Number: {label}", "#X Value Intensity dIntensity"))
        lines.extend(
            f"{energy} {index + 2}.0 0.2" for index, energy in enumerate(energies)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_batch_import_keeps_nonfinite_energy_group_with_core_warning(
    case: Case, tmp_path: Path
) -> None:
    energies = ("-1.0", "0.0", "1.0")
    damaged = _dave_file(
        tmp_path / "no-energy.dat",
        (("nan",) * 3, energies),
        labels=("Group 2", "Second"),
    )
    good = _dave_file(tmp_path / "good.dat", (energies,))
    window = case.window
    result = window.import_paths((damaged, good), project=case.project)
    assert not result.failures and len(result.imported) == 2
    state = result.imported[0]
    assert state.auto_mask is not None and state.auto_mask.selection is None
    assert not state.mask_editable
    assert result.imported[1].mask_editable
    assert window.open_dataset(case.project, state)
    warning = next(
        item
        for item in state.dataset.diagnostics
        if item.code == "invalid_energy_values"
    )
    assert warning.group == state.dataset.spectra[0].group_label == "Group 2"
    tooltip = window.dataset_view.metadata_status_label.toolTip()
    assert f"Warning: Group 1 · {warning.message}" in tooltip
    assert "Group Group" not in tooltip


def test_fitting_selection_block_shows_automask_group_diagnostic(case: Case) -> None:
    window = case.window
    original = case.sample.dataset
    first, second = original.spectra
    dataset = replace(
        original,
        spectra=(first, replace(second, uncertainty=np.zeros_like(second.uncertainty))),
    )
    state = window.workspace.add_dataset(case.project, dataset)
    assert state.auto_mask is not None and state.auto_mask.selection is None
    detail = state.auto_mask.diagnostic
    assert detail is not None and second.group_label in detail
    assert window.open_dataset(case.project, state)
    window.show_manual_fit(case.project, state)
    editor = window.manual_fit_editor
    assert detail in editor.status_label.toolTip()
    assert detail in editor.diagnostics_label.text()


def test_nonfinite_automask_diagnostic_follows_a_q_edit(case: Case) -> None:
    window = case.window
    original = case.sample.dataset
    first, second = original.spectra
    dataset = replace(
        original,
        spectra=(
            first,
            replace(second, energy=np.full_like(second.energy, np.nan)),
        ),
    )
    state = window.workspace.add_dataset(case.project, dataset)
    assert window.open_dataset(case.project, state)
    window.show_manual_fit(case.project, state)
    editor = window.manual_fit_editor
    for text in (editor.status_label.toolTip(), editor.diagnostics_label.text()):
        assert "Group 2 · Q = 0.6 · No usable measured points" in text
        assert "Group Group" not in text
    window.show_q_editor()
    q_editor_widget = window.dataset_view.q_editor
    q_editor_widget.set_q_center_slot(1, "1.3")
    assert q_editor_widget.apply()
    for text in (editor.status_label.toolTip(), editor.diagnostics_label.text()):
        assert "Group 2 · Q = 1.3 · No usable measured points" in text
        assert "Q = 0.6" not in text


def test_unreadable_dave_q_bins_uses_plain_message(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "unreadable.txt"
    path.write_bytes(b"\xff\xfe\x00")
    editor = q_editor.QAssignmentEditor()
    editor.open_for_dataset(case.sample.dataset)
    messages: list[str] = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    monkeypatch.setattr(
        q_editor, "show_message_dialog", lambda _p, _s, text: messages.append(text)
    )
    editor._prompt_dave_import()
    expected = str(path) if sys.platform == "win32" else path.name
    assert messages == [f"The file could not be read.\n{expected}"]


@pytest.mark.parametrize("source", (q_editor.Q_CENTER, q_editor.Q_EDGES))
def test_switching_q_representations_keeps_one_coherent_draft(
    case: Case, source: str
) -> None:
    editor = q_editor.QAssignmentEditor()
    editor.open_for_dataset(
        replace(case.sample.dataset, q_bins=QBins.from_edges([0.2, 0.4, 0.8]))
    )
    editor.representation_combo.setCurrentText(source)
    if source == q_editor.Q_CENTER:
        editor.values_edit.setPlainText("1.5 2.5")
        editor.representation_combo.setCurrentText(q_editor.Q_EDGES)
        assert not editor.values_edit.toPlainText()
        bins = editor.build_q_bins()
        assert bins.edges is None
    else:
        editor.values_edit.setPlainText("1 2 3")
        editor.representation_combo.setCurrentText(q_editor.Q_CENTER)
        assert q_editor.parse_q_values(editor.values_edit.toPlainText()).tolist() == [
            1.5,
            2.5,
        ]
        bins = editor.build_q_bins()
        assert bins.edges is not None and bins.edges.tolist() == [1, 2, 3]
    assert editor.apply()
    assert bins.q_values.tolist() == [1.5, 2.5]


def test_descending_mask_boundary_reincludes_only_low_energy_padding(
    case: Case,
) -> None:
    original = case.sample.dataset
    energy = np.linspace(1.0, -1.0, 31)
    intensity = 10 * np.exp(-(energy**2) / 0.1) + 1
    intensity[:6] = intensity[-6:] = 0.0
    sigma = np.full(31, 0.1)
    sigma[:6] = sigma[-6:] = 0.05
    dataset = replace(
        original,
        spectra=tuple(
            replace(s, energy=energy, intensity=intensity, uncertainty=sigma)
            for s in original.spectra
        ),
    )
    state = masking.create_auto_mask_state(dataset)
    draft = masking.MaskTaskDraft(state, dataset)
    auto = state.padding.spectra[0].auto_mask
    assert auto[:6].all() and auto[-6:].all()
    assert draft.set_auto_boundary(0, side=BoundarySide.LEFT, energy=-0.75)
    newly_retained = draft.selection.retained_mask(0) & auto
    assert newly_retained.any()
    assert np.all(energy[newly_retained] < 0)


@pytest.mark.parametrize("status", (MultiQFitStatus.FAILED, MultiQFitStatus.BLOCKED))
def test_fit_all_q_finished_group_projects_outcome_without_adoption(
    case: Case, status: MultiQFitStatus
) -> None:
    window = case.window
    case.fit(0)
    session = case.session
    saved_workspace = session.result_workspace
    view = window.dataset_view
    window._fit_all_q_session = session
    window._active_fit_all_q_generation = 2
    window._fit_all_q_live_statuses = [MultiQFitStatus.SUCCESS, None]
    window._fit_all_q_anchor_group = 0
    view.set_q_navigation_enabled(False)
    try:
        window._on_fit_all_q_group_started(2, 1)
        assert view.current_group_index == 0
        assert view.fit_status_descriptions[1] == "Processing"
        diagnostic = ManualFitReadinessDiagnostic(
            ManualFitDiagnosticCode.INVALID_BOUNDS,
            DiagnosticSeverity.ERROR,
            "Synthetic invalid bounds",
        )
        window._on_fit_all_q_progress(
            2, MultiQFitOutcome(1, status, diagnostics=(diagnostic,))
        )
        assert view.current_group_index == 1
        assert view._manual_fit_result is None
        assert (
            window.manual_fit_editor.result_toggle_button.text()
            == f"Result · {status.value.capitalize()}"
        )
        assert session.result_workspace is saved_workspace
        assert not view.group_spinbox.isEnabled()
    finally:
        window._finish_fit_all_q_run(2)
    assert view.current_group_index == 0


@pytest.mark.parametrize("repeat", [1, 25])
def test_resolution_chooser_displays_full_names_and_item_tooltips(
    case: Case, repeat: int
) -> None:
    window = case.window
    name = "Long instrument resolution " + "reference_run_" * repeat + "0042.dat"
    choice = window.workspace.add_dataset(
        case.project, replace(case.resolution.dataset, source_reference=name)
    )
    snapshots = []

    def select_resolution() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QInputDialog)
        try:
            combo = dialog.findChild(QComboBox)
            assert combo is not None
            combo.setCurrentIndex(combo.findText(name))
            option = QStyleOptionComboBox()
            combo.initStyleOption(option)
            field = combo.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox,
                option,
                QStyle.SubControl.SC_ComboBoxEditField,
                combo,
            )
            combo.showPopup()
            view = combo.view()
            snapshots.append(
                (
                    combo.currentText(),
                    combo.toolTip(),
                    combo.width(),
                    QFontMetrics(combo.font()).horizontalAdvance(name),
                    field.width(),
                    view.viewport().width(),
                    view.isVisible(),
                    view.textElideMode(),
                    [
                        (
                            combo.itemText(index),
                            combo.itemData(index, Qt.ItemDataRole.ToolTipRole),
                        )
                        for index in range(combo.count())
                    ],
                )
            )
            combo.hidePopup()
        finally:
            dialog.accept()

    QTimer.singleShot(0, select_resolution)
    assert window.apply_resolution_for_sample(
        case.project, case.sample, replace_confirmed=True
    )
    selected, tooltip, width, text_width, field, popup, visible, elide, items = (
        snapshots.pop()
    )
    assert selected == tooltip == name
    assert visible and elide is Qt.TextElideMode.ElideNone
    assert dict(items) == {case.resolution.name: case.resolution.name, name: name}
    if repeat == 1:
        assert text_width <= min(field, popup)
    else:
        assert width <= 720 < text_width
    association = window._workflow_project_for(case.project).resolution_associations[0]
    assert association.resolution_id == choice.workflow_dataset_id


def test_default_transfer_settings_are_isolated_for_standalone_dialog(
    case: Case,
) -> None:
    case.fit()
    model = case.session.draft.setup(0).model
    assert model is not None
    dialog = FitAllQTransferDialog(
        model, case.window, metadata=_transfer_metadata(model)
    )
    first = dialog.defaults
    second = TransferDefaultsStore()
    assert first._settings.format() == QSettings.Format.IniFormat
    assert first._settings.fileName() != second._settings.fileName()
    first.save({("fixed", "synthetic"): False})
    assert not first.selected("fixed", "synthetic")
    assert second.selected("fixed", "synthetic")


def test_run_fit_paints_inspector_viewport_once_and_shows_busy_immediately(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    case.fit()
    window = case.window
    editor = window.manual_fit_editor
    scroll = window.inspector_scroll_area
    viewport = scroll.viewport()
    initial_fields = editor.parameter_controls
    paints: list[bool] = []
    busy_paints: list[bool] = []
    rebuild_updates: list[bool] = []
    clear = editor._clear_sections

    class PaintProbe(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.Paint and isinstance(watched, QWidget):
                if watched is viewport:
                    paints.append(True)
                elif watched.objectName() == "busyFeedback":
                    busy_paints.append(True)
            return False

    def clear_sections() -> None:
        rebuild_updates.append(editor.updatesEnabled())
        clear()

    def run(
        project: WorkflowProject, draft: ManualFitDraft, group: int
    ) -> ManualFitExecutionOutcome:
        assert any(
            label.isVisible() and label.text() == "Fitting…"
            for label in window.findChildren(QLabel, "busyFeedback")
        )
        assert busy_paints
        assert editor.status_label.text() == editor.run_button.text() == "Fitting…"
        assert not editor.run_button.isEnabled()
        assert editor.parameter_controls == initial_fields and not rebuild_updates
        viewport.repaint()
        assert not scroll.updatesEnabled() and not viewport.updatesEnabled()
        assert not paints
        return run_and_adopt_manual_fit(project, draft, group)

    app = application.create_application()
    app.processEvents()
    probe = PaintProbe()
    app.installEventFilter(probe)
    monkeypatch.setattr(editor, "_clear_sections", clear_sections)
    monkeypatch.setattr(main_window, "run_and_adopt_manual_fit", run)
    try:
        window._run_manual_fit()
        app.processEvents()
        assert rebuild_updates == [False]
        assert len(paints) == 1
        assert scroll.updatesEnabled() and viewport.updatesEnabled()
    finally:
        app.removeEventFilter(probe)


def test_run_fit_restores_inspector_scroll_and_rebuilt_parameter_focus(
    case: Case,
) -> None:
    window = case.window
    window.activateWindow()
    case.fit()
    editor = window.manual_fit_editor
    scroll = window.inspector_scroll_area
    scroll.setFixedHeight(195)
    reference, controls = next(iter(editor.parameter_controls.items()))
    field = controls.current
    field.setFocus()
    scroll.ensureWidgetVisible(field)
    app = application.create_application()
    app.processEvents()
    position = scroll.verticalScrollBar().value()
    assert position > 0 and field.hasFocus()

    window._run_manual_fit()
    app.processEvents()

    replacement = editor.parameter_controls[reference].current
    assert replacement is not field and replacement.hasFocus()
    assert scroll.verticalScrollBar().value() == position


def test_run_fit_restores_focus_to_the_l2_component_button(case: Case) -> None:
    window = case.window
    window.activateWindow()
    case.fit()
    draft = case.session.draft
    model = draft.setup(0).model
    assert model is not None
    lorentzians = tuple(
        ManualLorentzianState(
            area=ManualParameterIntent(0.15, free=False),
            center=ManualParameterIntent(center, free=False),
            fwhm=ManualParameterIntent(0.4, free=False),
        )
        for center in (-0.15, 0.15)
    )
    window._manual_draft = draft.with_model(0, replace(model, lorentzians=lorentzians))
    window._refresh_manual_fit()
    editor = window.manual_fit_editor
    scroll = window.inspector_scroll_area
    scroll.setFixedHeight(195)

    def button(number: str) -> QToolButton:
        return next(
            item
            for item in editor.findChildren(QToolButton, "manualComponentRowLabel")
            if item.isVisible() and item.text() == number
        )

    old_l2 = button("L2")
    old_l2.setFocus()
    scroll.ensureWidgetVisible(old_l2)
    QApplication.processEvents()
    position = scroll.verticalScrollBar().value()
    assert position > 0 and old_l2.hasFocus()

    window._run_manual_fit()
    QApplication.processEvents()
    assert button("L2") is not old_l2 and button("L2").hasFocus()
    assert not button("L1").hasFocus()
    assert scroll.verticalScrollBar().value() == position
