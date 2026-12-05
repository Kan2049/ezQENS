"""Qt interactions with the Manual transfer dialog and real continuation worker."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
)
from test_gui_canvas_gestures import _drag_spectrum, _release
from test_gui_slice3_manual_fit import (
    _current_fit,
    _set_runnable_background,
    _transfer_metadata,
    _window_with_manual_resolution,
)
from test_gui_slice3_manual_fit import application as application

import ezqens.gui.main_window as main_window_module
from ezqens.batch import MultiQFitStatus
from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    BackgroundModel,
    ManualFitDiagnosticCode,
    ManualParameterIntent,
    ParameterFamily,
    ParameterReference,
)
from ezqens.gui.main_window import MainWindow
from ezqens.gui.manual_fit_all_q import FitAllQTransferDialog, TransferDefaultsStore
from ezqens.workflow import (
    ManualComponentKind,
    ManualLorentzianState,
    ManualModelState,
    ManualParameterTieState,
    MultiQConstraintTransferPolicy,
    WorkflowProject,
)

_LEFT = Qt.MouseButton.LeftButton
_OFFSET = ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.OFFSET)
_SLOPE = ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.SLOPE)


def test_legacy_shared_center_uses_a_distinct_stable_chain_slot(
    window: MainWindow,
) -> None:
    first = ManualLorentzianState(ManualParameterIntent(1), ManualParameterIntent(0.1))
    second = ManualLorentzianState(ManualParameterIntent(1), ManualParameterIntent(0.2))
    model = ManualModelState(
        energy_shift=ManualParameterIntent(0),
        lorentzians=(first, second),
        parameter_ties=(
            ManualParameterTieState(
                "area-chain",
                tuple(
                    ParameterReference(item.identity, ParameterFamily.AREA)
                    for item in (first, second)
                ),
                first.area,
            ),
        ),
    )
    session = window._active_manual_session
    assert session is not None
    session.draft = session.draft.with_model(0, model)
    assert session.refresh_tie_slots() == {"area-chain": 1}
    for _ in range(2):
        dialog = FitAllQTransferDialog(
            model,
            metadata=_transfer_metadata(model),
            defaults=window._transfer_defaults,
            tie_slots=session.refresh_tie_slots(),
        )
        try:
            labels = {
                identity.group_id: rows[0].text()
                for identity, rows in dialog.tie_checkboxes.items()
            }
            assert labels == {"area-chain": "Chain 1", None: "Chain 2"}
        finally:
            dialog.close()
            dialog.deleteLater()
    assert session.refresh_tie_slots() == {"area-chain": 1, None: 2}
    session.draft = session.draft.with_model(0, None)
    assert session.refresh_tie_slots() == {}


@pytest.fixture
def window(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MainWindow]:
    window, _, _ = _window_with_manual_resolution(application)
    unexpected_messages: list[str] = []
    monkeypatch.setattr(
        main_window_module,
        "show_message_dialog",
        lambda _parent, _title, message: unexpected_messages.append(message),
    )
    window._transfer_defaults = TransferDefaultsStore(
        QSettings(str(tmp_path / "transfer.ini"), QSettings.Format.IniFormat)
    )
    window.show()
    yield window
    window.close()
    assert not unexpected_messages


def _show_dialog(
    window: MainWindow,
    interact: Callable[[FitAllQTransferDialog], None],
    *,
    shortcut: Qt.Key | None = None,
) -> None:
    def drive() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, FitAllQTransferDialog)
        try:
            interact(dialog)
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, drive)
    assert window.manual_fit_editor.fit_all_q_button.isEnabled()
    if shortcut is None:
        QTest.mouseClick(window.manual_fit_editor.fit_all_q_button, _LEFT)
    else:
        QTest.keyClick(window, shortcut)


def _click_popup(
    dialog: FitAllQTransferDialog, interact: Callable[[QDialog], None]
) -> None:
    def drive() -> None:
        popup = QApplication.activeModalWidget()
        assert isinstance(popup, QDialog)
        assert popup is not dialog
        try:
            assert popup.objectName() == "fitAllQConflictDialog"
            assert popup.parentWidget() is dialog and dialog.isVisible()
            interact(popup)
        finally:
            if popup.isVisible():
                popup.reject()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(drive)
    timer.start()
    QTest.mouseClick(dialog.execute_button, _LEFT)
    timer.stop()


def _button(parent: QDialog, text: str) -> QPushButton:
    return next(
        button for button in parent.findChildren(QPushButton) if button.text() == text
    )


def _wait_for_target(window: MainWindow) -> ManualModelState:
    thread = window._fit_all_q_thread
    assert thread is not None
    deadline = time.monotonic() + 10
    while window._fit_all_q_thread is thread and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert window._fit_all_q_thread is None
    session = window._active_manual_session
    assert session is not None
    current = session.result_workspace.current_result
    assert current is not None
    outcome = current.outcome(1)
    assert outcome.status is MultiQFitStatus.SUCCESS, outcome
    model = session.draft.setup(1).model
    assert model is not None
    return model


def _background_anchor_with_target(window: MainWindow) -> None:
    window.dataset_view.set_current_group(1)
    _set_runnable_background(window, lower=0.1, upper=3.0, free=False)
    window.dataset_view.set_current_group(0)
    _set_runnable_background(window, lower=None, upper=None, free=False)
    fixed_control = window.manual_fit_editor.parameter_controls[_OFFSET].fixed
    assert fixed_control.isChecked()
    QTest.mouseClick(fixed_control, _LEFT)
    window._run_manual_fit()
    session = window._active_manual_session
    assert session is not None and _current_fit(session) is not None


def _use_anchor_on_return(popup: QDialog) -> None:
    picks = popup.findChildren(QRadioButton)
    assert picks
    assert all(pick.isChecked() == (pick.text() == "Use anchor") for pick in picks)
    assert _button(popup, "Fit to All Q").isDefault()
    QTest.keyClick(popup, Qt.Key.Key_Return)


@pytest.mark.parametrize("transfer_free", (False, True))
def test_transfer_free_and_no_limit_adopt_through_real_worker(
    window: MainWindow, transfer_free: bool, qt_slot_errors: list[BaseException]
) -> None:
    _background_anchor_with_target(window)

    def interact(dialog: FitAllQTransferDialog) -> None:
        row = dialog.rows[_OFFSET]
        assert row.fixed.text() == "Free" and not row.fixed.isChecked()
        assert row.bounds.text() == "No limit" and not row.bounds.isChecked()
        QTest.mouseClick(row.bounds, _LEFT)
        if transfer_free:
            QTest.mouseClick(row.fixed, _LEFT)
        _click_popup(dialog, _use_anchor_on_return)
        assert not dialog.isVisible()

    _show_dialog(window, interact)
    target = _wait_for_target(window).parameter_intent(_OFFSET)
    assert target.free is transfer_free
    assert not target.user_bounds_enabled
    assert (target.user_lower_limit, target.user_upper_limit) == (0.1, 3.0)
    assert not qt_slot_errors


def test_conflict_popup_explains_overwrites_above_table(
    window: MainWindow, qt_slot_errors: list[BaseException]
) -> None:
    _background_anchor_with_target(window)

    def inspect(popup: QDialog) -> None:
        assert popup.windowTitle() == "Review Settings"
        layout = popup.layout()
        assert layout is not None
        introduction = (
            "Other Q groups have their own settings",
            "Some checked items differ from settings already used at other Q. "
            "Choose which to use for each.",
            "Q groups without their own setting use the anchor’s.",
        )
        for index, expected in enumerate(introduction):
            item = layout.itemAt(index)
            assert item is not None
            label = item.widget()
            assert isinstance(label, QLabel) and label.isVisible()
            assert label.text() == expected
            assert (label.property("secondary") is True) == (index == 2)
            if index == 0:
                assert label.objectName() == "fitAllQTransferTitle"
            elif index == 1:
                assert label.wordWrap()
        table = layout.itemAt(len(introduction))
        assert table is not None and isinstance(table.widget(), QScrollArea)

    def interact(dialog: FitAllQTransferDialog) -> None:
        QTest.mouseClick(dialog.rows[_OFFSET].fixed, _LEFT)
        _click_popup(dialog, inspect)

    _show_dialog(window, interact)
    assert not qt_slot_errors


@pytest.mark.parametrize("dismiss", ("cancel", "escape", "close"))
def test_conflict_popup_rejection_keeps_selection_and_uses_fresh_choices(
    window: MainWindow, dismiss: str, qt_slot_errors: list[BaseException]
) -> None:
    _background_anchor_with_target(window)

    def interact(dialog: FitAllQTransferDialog) -> None:
        row = dialog.rows[_OFFSET]
        QTest.mouseClick(row.bounds, _LEFT)
        QTest.mouseClick(row.fixed, _LEFT)
        assert row.bounds.isChecked() and row.fixed.isChecked()

        def decline(popup: QDialog) -> None:
            picks = popup.findChildren(QRadioButton)
            assert len(picks) == 4
            assert {label.text() for label in popup.findChildren(QLabel)} >= {
                "Background Offset · Bounds",
                "Background Offset · Fixed",
                "No limit",
                "Free",
                "Q = 0.6: 0.1 – 3 counts",
                "Q = 0.6: 0.5 counts",
            }
            assert all(
                pick.isChecked() == (pick.text() == "Use anchor") for pick in picks
            )
            keep_all = _button(popup, "Keep original for all")
            QTest.mouseClick(keep_all, _LEFT)
            assert all(
                pick.isChecked() == (pick.text() == "Keep original") for pick in picks
            )
            QTest.mouseClick(_button(popup, "Use anchor for all"), _LEFT)
            assert all(
                pick.isChecked() == (pick.text() == "Use anchor") for pick in picks
            )
            QTest.mouseClick(keep_all, _LEFT)
            if dismiss == "cancel":
                QTest.mouseClick(_button(popup, "Cancel"), _LEFT)
            elif dismiss == "escape":
                QTest.keyClick(popup, Qt.Key.Key_Escape)
            else:
                assert popup.close()

        _click_popup(dialog, decline)
        assert dialog.isVisible() and row.bounds.isChecked() and row.fixed.isChecked()
        assert window._fit_all_q_thread is None
        assert not dialog.transfer_policy().keep_existing

        def approve(popup: QDialog) -> None:
            picks = popup.findChildren(QRadioButton)
            assert all(
                pick.isChecked() == (pick.text() == "Use anchor") for pick in picks
            )
            fixed_keep = next(
                pick
                for pick in picks
                if pick.accessibleName() == "Background Offset · Fixed: Keep original"
            )
            QTest.mouseClick(fixed_keep, _LEFT)
            QTest.keyClick(popup, Qt.Key.Key_Return)

        _click_popup(dialog, approve)
        assert not dialog.isVisible()

    _show_dialog(window, interact)
    target = _wait_for_target(window).parameter_intent(_OFFSET)
    assert not target.free and target.current_value == 0.5
    assert not target.user_bounds_enabled
    assert not qt_slot_errors


def test_transfer_without_conflicts_launches_directly(
    window: MainWindow, qt_slot_errors: list[BaseException]
) -> None:
    _set_runnable_background(window)
    window._run_manual_fit()

    def interact(dialog: FitAllQTransferDialog) -> None:
        QTest.mouseClick(dialog.execute_button, _LEFT)
        assert not dialog.isVisible()

    _show_dialog(window, interact)
    _wait_for_target(window)
    assert not qt_slot_errors


def test_modal_transfer_cancels_canvas_gesture_before_conflict_review(
    window: MainWindow, qt_slot_errors: list[BaseException]
) -> None:
    _background_anchor_with_target(window)
    key = QShortcut(QKeySequence(Qt.Key.Key_F8), window)
    key.activated.connect(window.manual_fit_editor.fit_all_q_button.click)
    window.activateWindow()
    QApplication.processEvents()
    window._begin_manual_component_interaction(ManualComponentKind.ELASTIC)
    view = window.dataset_view
    pointer = _drag_spectrum(view)
    session = window._active_manual_session
    assert session is not None
    baseline = session.draft

    def interact(dialog: FitAllQTransferDialog) -> None:
        assert not view.canvas.gesture.active
        QTest.mouseClick(dialog.rows[_OFFSET].fixed, _LEFT)
        _click_popup(dialog, lambda popup: QTest.keyClick(popup, Qt.Key.Key_Escape))
        assert dialog.isVisible() and not view.canvas.gesture.active

    _show_dialog(window, interact, shortcut=Qt.Key.Key_F8)
    _release(view.canvas, pointer)
    assert session.draft is baseline
    assert window._fit_all_q_thread is None and not qt_slot_errors


def test_preview_error_uses_application_error_path_without_starting_worker(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
) -> None:
    _set_runnable_background(window)
    window._run_manual_fit()
    reported: list[str] = []

    def fail(_project: WorkflowProject, *_args: object, **_kwargs: object) -> None:
        raise ValueError("Synthetic preview error")

    monkeypatch.setattr(
        main_window_module, "preview_fit_all_q_transfer_conflicts", fail
    )
    monkeypatch.setattr(
        main_window_module,
        "show_message_dialog",
        lambda _parent, _title, message: reported.append(message),
    )

    def interact(dialog: FitAllQTransferDialog) -> None:
        before = dialog.transfer_policy()
        QTest.mouseClick(dialog.execute_button, _LEFT)
        assert dialog.isVisible() and dialog.transfer_policy() == before

    _show_dialog(window, interact)
    assert reported == ["Synthetic preview error"]
    assert window._fit_all_q_thread is None and not qt_slot_errors


def _lorentzian_anchor() -> ManualModelState:
    return ManualModelState(
        lorentzians=tuple(
            ManualLorentzianState(
                area=ManualParameterIntent(0.18, free=False),
                center=ManualParameterIntent(0.0, free=False),
                fwhm=ManualParameterIntent(width, free=False),
            )
            for width in (0.3, 0.8)
        ),
        background=BackgroundModel.LINEAR,
        b0=ManualParameterIntent(-0.0123456789, -1.23456789, 2.3456789, free=False),
        b1=ManualParameterIntent(0.0, free=False),
    )


def _refs(
    model: ManualModelState, family: ParameterFamily
) -> tuple[ParameterReference, ...]:
    return tuple(
        ParameterReference(peak.identity, family) for peak in model.lorentzians
    )


def test_area_and_width_transfer_and_not_tied_removes_whole_target_tie(
    window: MainWindow, qt_slot_errors: list[BaseException]
) -> None:
    model = _lorentzian_anchor()
    area = _refs(model, ParameterFamily.AREA)
    center = _refs(model, ParameterFamily.CENTER)
    width = _refs(model, ParameterFamily.FWHM)
    # Keep one optimizer parameter free; all shared peak parameters stay fixed.
    model = replace(model, b0=ManualParameterIntent(0.5))
    anchor = replace(
        model,
        parameter_ties=(
            ManualParameterTieState(
                "area", area, ManualParameterIntent(0.18, free=False)
            ),
            ManualParameterTieState(
                "width", width, ManualParameterIntent(0.3, free=False)
            ),
        ),
    )
    target = replace(
        model,
        parameter_ties=(
            ManualParameterTieState(
                "center", center, ManualParameterIntent(0.0, free=False)
            ),
        ),
    )
    session = window._active_manual_session
    assert session is not None
    session.draft = session.draft.with_model(0, anchor).with_model(1, target)
    window._refresh_manual_fit()
    window._run_manual_fit()

    def interact(dialog: FitAllQTransferDialog) -> None:
        untied = dialog.rows[center[0]].tie
        assert untied is not None and untied.text() == "None"
        assert not untied.isChecked()
        QTest.keyClick(untied, Qt.Key.Key_Space)
        assert untied.isChecked()
        assert all(
            check.isChecked()
            for checks in dialog.tie_checkboxes.values()
            for check in checks
        )
        _click_popup(dialog, _use_anchor_on_return)

    _show_dialog(window, interact)
    adopted = _wait_for_target(window)
    assert {tie.group_id for tie in adopted.parameter_ties} == {"area", "width"}
    assert adopted.tie_for(area[0]) is adopted.tie_for(area[1]) is not None
    assert adopted.tie_for(width[0]) is adopted.tie_for(width[1]) is not None
    assert all(adopted.tie_for(ref) is None for ref in center)
    assert not qt_slot_errors


def test_transfer_rows_precision_and_cleared_preferences(
    application: QApplication, tmp_path: Path, qt_slot_errors: list[BaseException]
) -> None:
    model = _lorentzian_anchor()
    settings = QSettings(str(tmp_path / "defaults.ini"), QSettings.Format.IniFormat)
    prefix = "manual_fit/transfer/"
    preserved = {
        f"{prefix}bounds/L1.fwhm": True,
        f"{prefix}fixed/Background.offset": False,
        f"{prefix}tie/L1.area": True,
    }
    for key, value in preserved.items():
        settings.setValue(key, value)
    dialog = FitAllQTransferDialog(
        model,
        metadata=_transfer_metadata(model),
        defaults=TransferDefaultsStore(settings),
    )
    dialog.show()
    assert dialog.rows[_OFFSET].bounds.text() == "-1.23 – 2.35"
    assert dialog.rows[_OFFSET].fixed.text() == "-0.01"
    assert not dialog.rows[_OFFSET].fixed.isChecked()
    assert all(dialog.rows[ref].tie is None for ref in (_OFFSET, _SLOPE))
    assert sum(label.text() == "None" for label in dialog.findChildren(QLabel)) == 2
    assert not dialog.rows[_refs(model, ParameterFamily.FWHM)[0]].bounds.isChecked()
    area = dialog.rows[_refs(model, ParameterFamily.AREA)[0]].tie
    assert area is not None and area.text() == "None" and not area.isChecked()
    QTest.mouseClick(dialog.transfer_none_button, _LEFT)
    assert dialog.transfer_policy() == MultiQConstraintTransferPolicy(model)
    QTest.mouseClick(dialog.save_defaults_button, _LEFT)
    assert all(settings.value(key) is value for key, value in preserved.items())
    assert f"{prefix}bounds/L2.fwhm" not in settings.allKeys()
    assert f"{prefix}tie/L2.area" not in settings.allKeys()
    dialog.close()
    assert not qt_slot_errors


def test_bulk_controls_remain_enabled_with_no_active_constraints(
    application: QApplication, tmp_path: Path, qt_slot_errors: list[BaseException]
) -> None:
    model = ManualModelState(
        background=BackgroundModel.LINEAR,
        b0=ManualParameterIntent(0.5),
        b1=ManualParameterIntent(0.0),
    )
    settings = QSettings(str(tmp_path / "cleared.ini"), QSettings.Format.IniFormat)
    dialog = FitAllQTransferDialog(
        model,
        metadata=_transfer_metadata(model),
        defaults=TransferDefaultsStore(settings),
    )
    dialog.show()
    assert (
        dialog.transfer_all_button.isEnabled()
        and dialog.transfer_none_button.isEnabled()
    )
    QTest.mouseClick(dialog.transfer_all_button, _LEFT)
    assert dialog.transfer_policy() == MultiQConstraintTransferPolicy(
        model,
        bounds=frozenset((_OFFSET, _SLOPE)),
        fixed=frozenset((_OFFSET, _SLOPE)),
    )
    QTest.mouseClick(dialog.save_defaults_button, _LEFT)
    assert not settings.allKeys()
    QTest.mouseClick(dialog.transfer_none_button, _LEFT)
    assert dialog.transfer_policy() == MultiQConstraintTransferPolicy(model)
    dialog.close()
    assert not qt_slot_errors


def test_ambiguous_seed_info_is_neutral_in_result_and_viewer(
    window: MainWindow, qt_slot_errors: list[BaseException]
) -> None:
    anchor = replace(_lorentzian_anchor(), b0=ManualParameterIntent(0.5))
    refs = _refs(anchor, ParameterFamily.FWHM)
    target = replace(
        anchor,
        parameter_ties=(
            ManualParameterTieState("own-width", refs, ManualParameterIntent(0.4)),
        ),
    )
    session = window._active_manual_session
    assert session is not None
    session.draft = session.draft.with_model(0, anchor).with_model(1, target)
    window._refresh_manual_fit()
    window._run_manual_fit()
    anchor_fit = _current_fit(session)
    assert anchor_fit is not None

    def interact(dialog: FitAllQTransferDialog) -> None:
        QTest.mouseClick(dialog.transfer_none_button, _LEFT)
        QTest.mouseClick(dialog.execute_button, _LEFT)
        assert not dialog.isVisible()

    _show_dialog(window, interact)
    _wait_for_target(window)
    current = session.result_workspace.current_result
    assert current is not None
    (diagnostic,) = current.outcome(1).diagnostics
    assert diagnostic.code is ManualFitDiagnosticCode.AMBIGUOUS_SEED_USED_TARGET_START
    note = f"Info: {diagnostic.message}"
    window.dataset_view.set_current_group(1)
    editor = window.manual_fit_editor
    assert editor.result_toggle_button.text() == "Result · Success"
    assert editor.result_outcome_message_label.property("secondary") is True
    assert editor.result_outcome_message_label.text() == note
    assert diagnostic.message not in editor.result_important_label.text()
    window.show_parameter_viewer()
    viewer = window.parameter_viewer
    assert viewer is not None
    assert any(group == 1 and note in tip for _, group, _, _, tip in viewer.hits)
    assert not qt_slot_errors
