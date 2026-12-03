"""Qt regressions for the shared scientific-canvas gesture contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.scale import SymmetricalLogTransform
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import (
    QContextMenuEvent,
    QKeySequence,
    QMouseEvent,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QToolButton
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_auto_fit import (
    AutoFitGuiProblem,
    _candidate_branch,
    _select_only,
    _wait_until,
)
from test_gui_slice3_auto_fit import application as application
from test_gui_slice3_auto_fit import auto_fit_gui_problem as auto_fit_gui_problem
from test_gui_slice3_manual_fit import _set_runnable_background

import ezqens.gui.auto_fit as auto_fit_module
import ezqens.gui.dataset_view as dataset_view_module
from ezqens.batch import MultiQExecutionStatus
from ezqens.fitting import CandidateFitResult
from ezqens.gui.auto_fit import AutoFitCandidateDialog
from ezqens.gui.dataset_view import ReducedDatasetView
from ezqens.gui.masking import MaskTaskDraft
from ezqens.gui.scientific_canvas import ScientificCanvas
from ezqens.gui.theme import Q_NAVIGATION_SELECTION
from ezqens.preprocessing import BoundarySide
from ezqens.workflow import ManualComponentKind, SelectedAutoFitMultiQResult

_LEFT = Qt.MouseButton.LeftButton
_NONE = Qt.MouseButton.NoButton
_NO_MOD = Qt.KeyboardModifier.NoModifier


def _paint(canvas: ScientificCanvas) -> None:
    # AutoFit margins and the overview tick layout can request a second paint.
    canvas.draw()  # type: ignore[no-untyped-call]
    canvas.draw()  # type: ignore[no-untyped-call]


def _position(canvas: ScientificCanvas, axes: Axes, x: float, y: float) -> QPointF:
    px, py = axes.transAxes.transform((x, y))
    ratio = canvas.device_pixel_ratio
    return QPointF(px / ratio, (canvas.figure.bbox.height - py) / ratio)


def _mouse(
    canvas: ScientificCanvas,
    kind: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    held: Qt.MouseButton,
) -> None:
    QApplication.sendEvent(
        canvas, QMouseEvent(kind, pos, canvas.mapToGlobal(pos), button, held, _NO_MOD)
    )


def _press(canvas: ScientificCanvas, pos: QPointF) -> None:
    _mouse(canvas, QEvent.Type.MouseButtonPress, pos, _LEFT, _LEFT)


def _move(canvas: ScientificCanvas, pos: QPointF, *, held: bool = True) -> None:
    _mouse(canvas, QEvent.Type.MouseMove, pos, _NONE, _LEFT if held else _NONE)


def _release(canvas: ScientificCanvas, pos: QPointF) -> None:
    _mouse(canvas, QEvent.Type.MouseButtonRelease, pos, _LEFT, _NONE)


def _menu(canvas: ScientificCanvas, pos: QPointF) -> None:
    spot = pos.toPoint()
    QApplication.sendEvent(
        canvas,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, spot, canvas.mapToGlobal(spot)
        ),
    )


@dataclass
class _Drag:
    canvas: ScientificCanvas
    axes: Axes
    start: QPointF
    end: QPointF
    menu: Mock
    state: Callable[[], object]
    committed: Callable[[], bool]


def _open_drag(
    case: Case,
    kind: str,
    auto_fit_problem: AutoFitGuiProblem,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> _Drag:
    window = case.window
    view = window.dataset_view
    menu = Mock()
    canvas = view.canvas
    axes = view.spectrum_axes
    start_x, start_y, end_x, end_y = 0.25, 0.35, 0.75, 0.7
    group: Callable[[], int] | None = None
    completed = Mock()
    if kind in ("heatmap", "rail"):
        view.set_overview_visible(kind == "heatmap")
        canvas = view.overview_canvas
        axes = view.overview_axes if kind == "heatmap" else view.navigator_axes
        start_x, end_x = 0.1, 0.9
        group = lambda: view.current_group_index  # noqa: E731
        monkeypatch.setattr(view, "_build_overview_context_menu", lambda: menu)
    elif kind in ("autofit-zoom", "autofit-q"):
        owner, _, _, workflow, session, outcome, successful = auto_fit_problem
        evidence = next(
            item for item in successful if item.candidate.lorentzian_count == 1
        )
        dialog = AutoFitCandidateDialog(
            outcome, owner, project=workflow, draft=session.draft
        )
        _select_only(dialog, (evidence,))
        dialog._executed_branches[evidence.candidate] = _candidate_branch(evidence, 10)
        dialog.fwhm_view_button.setChecked(True)
        request.addfinalizer(dialog.close)
        dialog.show()
        canvas = dialog.preview_canvas
        axes = dialog.spectrum_axes
        if kind == "autofit-q":
            axes = dialog.fwhm_axes_by_candidate[evidence.candidate]
            group = lambda: dialog.current_group_index  # noqa: E731
        monkeypatch.setattr(dialog, "_build_preview_context_menu", lambda: menu)
    elif kind == "viewer":
        case.fit()
        window.show_parameter_viewer()
        viewer = window.parameter_viewer
        assert viewer is not None
        canvas = viewer.canvas
        axes = viewer.axes["fwhm"]
        monkeypatch.setattr(viewer, "build_context_menu", lambda _panel: menu)
    else:
        monkeypatch.setattr(view, "_build_spectrum_context_menu", lambda: menu)
        if kind == "manual":
            # Use the real Manual editing path and scientific preview.
            window.show_manual_fit(case.project, case.sample)
            window._begin_manual_component_interaction(ManualComponentKind.LORENTZIAN)
            view.manual_component_completed.connect(completed)
            axes = view.spectrum_axes

    assert axes is not None
    canvas.window().activateWindow()
    QApplication.processEvents()
    _paint(canvas)
    if kind == "autofit-q":
        marker = dialog.fwhm_current_markers_by_candidate[evidence.candidate]
        center = marker.get_x() + marker.get_width() / 2
        display = axes.get_xaxis_transform().transform((center, 0.5))
        start_x = (display[0] - axes.bbox.xmin) / axes.bbox.width
    if group is not None:
        state: Callable[[], object] = group
        original_group = group()
        committed = lambda: group() != original_group  # noqa: E731
    elif kind == "manual":
        state = lambda: completed.call_count  # noqa: E731
        committed = lambda: completed.call_count == 1  # noqa: E731
    else:
        state = lambda: (axes.get_xlim(), axes.get_ylim())  # noqa: E731
        initial_limits = state()
        committed = lambda: state() != initial_limits  # noqa: E731
    return _Drag(
        canvas,
        axes,
        _position(canvas, axes, start_x, start_y),
        _position(canvas, axes, end_x, end_y),
        menu,
        state,
        committed,
    )


@pytest.mark.parametrize(
    "kind",
    (
        "spectrum-zoom",
        "manual",
        "heatmap",
        "rail",
        "autofit-zoom",
        "autofit-q",
        "viewer",
    ),
)
def test_canvas_gestures_share_owner_menu_wheel_and_cancel_rules(
    case: Case,
    kind: str,
    auto_fit_gui_problem: AutoFitGuiProblem,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
) -> None:
    drag = _open_drag(case, kind, auto_fit_gui_problem, request, monkeypatch)
    canvas = drag.canvas
    original_state = drag.state()

    def start() -> None:
        if kind == "manual" and case.window.dataset_view._manual_component_kind is None:
            case.window._begin_manual_component_interaction(
                ManualComponentKind.LORENTZIAN
            )
        _paint(canvas)
        _press(canvas, drag.start)
        assert canvas.pointer_capture_active
        _paint(canvas)

    for reason in ("escape", "deactivate", "lost", "mapping"):
        if reason == "mapping" and kind in ("manual", "heatmap", "rail", "autofit-q"):
            continue
        start()
        _move(canvas, drag.end)
        if reason == "escape":
            QTest.keyClick(canvas, Qt.Key.Key_Escape)
        elif reason == "deactivate":
            QApplication.sendEvent(
                canvas.window(), QEvent(QEvent.Type.WindowDeactivate)
            )
        elif reason == "lost":
            _move(canvas, drag.end, held=False)
        else:
            bounds = drag.axes.get_xlim()
            drag.axes.set_xlim(bounds[0], float(np.mean(bounds)))
            _release(canvas, drag.end)
            drag.axes.set_xlim(bounds)
        assert not canvas.pointer_capture_active, reason
        _release(canvas, drag.end)
        assert drag.state() == original_state

    start()
    _move(canvas, drag.end)
    _paint(canvas)
    before = drag.state()
    limits = drag.axes.get_xlim(), drag.axes.get_ylim()
    for button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
        _mouse(canvas, QEvent.Type.MouseButtonPress, drag.end, button, _LEFT | button)
        _mouse(
            canvas, QEvent.Type.MouseButtonDblClick, drag.end, button, _LEFT | button
        )
        _mouse(canvas, QEvent.Type.MouseButtonRelease, drag.end, button, _LEFT)
        assert canvas.pointer_capture_active
        assert drag.state() == before
    _menu(canvas, drag.start)
    canvas.customContextMenuRequested.emit(drag.start.toPoint())
    drag.menu.exec.assert_not_called()
    QApplication.sendEvent(
        canvas,
        QWheelEvent(
            drag.start,
            canvas.mapToGlobal(drag.start),
            QPoint(),
            QPoint(0, 120),
            _LEFT,
            _NO_MOD,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),
    )
    assert (drag.axes.get_xlim(), drag.axes.get_ylim()) == limits
    assert canvas.pointer_capture_active
    _release(canvas, drag.end)
    assert not canvas.pointer_capture_active and drag.committed()
    _menu(canvas, drag.start)
    drag.menu.exec.assert_called_once()
    assert not qt_slot_errors


@pytest.fixture
def autofit_scrub(
    auto_fit_gui_problem: AutoFitGuiProblem,
    request: pytest.FixtureRequest,
) -> tuple[AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult]:
    window, _, _, workflow, session, outcome, successful = auto_fit_gui_problem
    source, pending = successful[:2]
    dialog = AutoFitCandidateDialog(
        outcome, window, project=workflow, draft=session.draft
    )
    request.addfinalizer(dialog.close)
    _select_only(dialog, (source, pending))
    dialog._executed_branches[source.candidate] = _candidate_branch(source, 10)
    dialog.fwhm_view_button.setChecked(True)
    dialog.show()
    dialog.activateWindow()
    QApplication.processEvents()
    _paint(dialog.preview_canvas)
    return dialog, source, pending


def _q_band_pointer(
    dialog: AutoFitCandidateDialog, source: CandidateFitResult, group: int
) -> QPointF:
    axes = dialog.fwhm_axes_by_candidate[source.candidate]
    derived = dialog._derived_result(source.candidate)
    assert derived is not None
    x0, x1 = axes.get_xlim()
    q = derived.q_bins.q_values[group]
    return _position(dialog.preview_canvas, axes, (q - x0) / (x1 - x0), 0.5)


def _start_q_band_drag(
    dialog: AutoFitCandidateDialog, source: CandidateFitResult
) -> QPointF:
    _paint(dialog.preview_canvas)
    start = _q_band_pointer(dialog, source, dialog.current_group_index)
    _press(dialog.preview_canvas, start)
    assert dialog._q_drag_source == (source.candidate, "fwhm")
    return start


def test_autofit_scrub_uses_only_painted_panels(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    canvas = dialog.preview_canvas
    start = _start_q_band_drag(dialog, source)
    _release(canvas, start)
    assert dialog.current_group_index == 0 and not canvas.pointer_capture_active

    _start_q_band_drag(dialog, source)
    original_spectrum = dialog.spectrum_axes
    assert original_spectrum is not None
    spectrum_view = original_spectrum.get_xlim(), original_spectrum.get_ylim()
    _move(canvas, _q_band_pointer(dialog, source, 2))
    assert dialog.current_group_index == 2 and canvas.pointer_capture_active
    assert dialog.spectrum_axes is not original_spectrum
    assert all(
        (axes.get_xlim(), axes.get_ylim()) == spectrum_view
        for axes in dialog.spectrum_axes_by_candidate.values()
    )
    assert (
        dialog.fwhm_current_markers_by_candidate[source.candidate].get_linewidth()
        == Q_NAVIGATION_SELECTION.drag_linewidth
    )
    _move(canvas, _q_band_pointer(dialog, source, 4))
    assert dialog.current_group_index == 2
    _paint(canvas)
    _move(canvas, _q_band_pointer(dialog, source, 4))
    assert dialog.current_group_index == 4
    _release(canvas, _q_band_pointer(dialog, source, 6))
    assert dialog.current_group_index == 4 and not canvas.pointer_capture_active

    _start_q_band_drag(dialog, source)
    _release(canvas, _q_band_pointer(dialog, source, 6))
    assert dialog.current_group_index == 6 and not canvas.pointer_capture_active
    assert not qt_slot_errors


@pytest.mark.parametrize(
    "reason", ("escape", "deactivate", "blocked", "lost", "menu", "stale")
)
def test_autofit_scrub_cancel_restores_start_group(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    reason: str,
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    canvas = dialog.preview_canvas
    _start_q_band_drag(dialog, source)
    _move(canvas, _q_band_pointer(dialog, source, 2))
    assert dialog.current_group_index == 2
    _paint(canvas)
    moved = _q_band_pointer(dialog, source, 2)
    if reason == "escape":
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
    elif reason == "deactivate":
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowDeactivate))
    elif reason == "blocked":
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowBlocked))
    elif reason == "lost":
        _move(canvas, moved, held=False)
    elif reason == "menu":
        dialog._build_preview_context_menu().aboutToShow.emit()
    else:
        _press(canvas, moved)
    assert dialog.current_group_index == 0 and not canvas.pointer_capture_active
    _release(canvas, moved)
    assert dialog.current_group_index == 0
    assert not qt_slot_errors


@pytest.mark.parametrize("keep_panel", (True, False))
def test_autofit_worker_rebuild_during_q_drag(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    keep_panel: bool,
    monkeypatch: pytest.MonkeyPatch,
    application: QApplication,
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, pending = autofit_scrub
    canvas = dialog.preview_canvas
    ready = Event()
    result = SelectedAutoFitMultiQResult(
        MultiQExecutionStatus.COMPLETED,
        (pending.candidate,),
        (_candidate_branch(pending, 10),),
    )

    def complete(*args: object, **kwargs: object) -> SelectedAutoFitMultiQResult:
        assert ready.wait(5)
        return result

    monkeypatch.setattr(
        auto_fit_module, "continue_selected_auto_fit_candidates", complete
    )
    assert dialog.run_selected_across_q()
    try:
        _start_q_band_drag(dialog, source)
        _move(canvas, _q_band_pointer(dialog, source, 2))
        assert dialog.current_group_index == 2
        before = dialog.fwhm_axes_by_candidate[source.candidate]
        # Stage a visibility change for the terminal comparison draw.
        dialog.fwhm_visible = keep_panel
    finally:
        ready.set()
        _wait_until(application, lambda: not dialog.is_running)
    assert result.branches[0] in dialog.executed_branches
    assert dialog.current_group_index == 2
    if keep_panel:
        assert canvas.pointer_capture_active
        assert dialog.fwhm_axes_by_candidate[source.candidate] is not before
        _paint(canvas)
        _move(canvas, _q_band_pointer(dialog, source, 5))
        assert dialog.current_group_index == 5
        _release(canvas, QPointF())
    else:
        assert source.candidate not in dialog.fwhm_axes_by_candidate
        assert not canvas.pointer_capture_active and dialog._q_drag_source is None
        _release(canvas, QPointF())
        assert dialog.current_group_index == 2
    assert not canvas.pointer_capture_active and not qt_slot_errors


@pytest.mark.parametrize("close", ("window", "reject"))
def test_autofit_close_ends_scrub_without_rollback(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    close: str,
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    canvas = dialog.preview_canvas
    _start_q_band_drag(dialog, source)
    _move(canvas, _q_band_pointer(dialog, source, 2))
    assert dialog.current_group_index == 2 and canvas.pointer_capture_active
    if close == "window":
        assert dialog.close()
    else:
        dialog.reject()
    assert not canvas.pointer_capture_active and not dialog.isVisible()
    assert dialog.current_group_index == 2 and not qt_slot_errors


def test_autofit_rebuild_cancels_derived_panel_box_zoom(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    canvas = dialog.preview_canvas
    _press(canvas, _q_band_pointer(dialog, source, 4))
    assert canvas.pointer_capture_active and dialog._zoom_rectangle is not None
    assert dialog._q_drag_source is None
    _move(canvas, _q_band_pointer(dialog, source, 6))
    dialog.set_eisf_visible(True)
    assert not canvas.pointer_capture_active and dialog._zoom_rectangle is None
    _release(canvas, _q_band_pointer(dialog, source, 7))
    assert dialog.current_group_index == 0 and not qt_slot_errors


@pytest.mark.parametrize("outside", (False, True))
def test_manual_release_uses_last_painted_hints(
    case: Case, outside: bool, qt_slot_errors: list[BaseException]
) -> None:
    window = case.window
    view = window.dataset_view
    window.show_manual_fit(case.project, case.sample)
    window._begin_manual_component_interaction(ManualComponentKind.LORENTZIAN)
    preview = Mock()
    view.manual_component_preview_requested.connect(preview)
    canvas = view.canvas
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    _press(canvas, _position(canvas, axes, 0.3, 0.6))
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    painted = _position(canvas, axes, 0.56, 0.6)
    _move(canvas, painted)
    _paint(canvas)
    kind, painted_hints = preview.call_args.args
    assert kind is ManualComponentKind.LORENTZIAN and painted_hints is not None
    axes = view.spectrum_axes
    assert axes is not None
    unpainted = _position(canvas, axes, 0.8, 0.6)
    _move(canvas, unpainted)
    assert view.spectrum_axes is not axes
    pending = preview.call_args.args[1]
    assert pending is not None and pending != painted_hints
    preview.reset_mock()
    _move(canvas, _position(canvas, axes, 0.9, 0.6))
    submitted = Mock()
    view.manual_component_completed.connect(submitted)
    _release(canvas, QPointF(-40, -40) if outside else unpainted)
    submitted.assert_called_once_with(ManualComponentKind.LORENTZIAN, painted_hints)
    preview.assert_not_called()
    assert not canvas.pointer_capture_active and not qt_slot_errors


def _open_manual_drag(
    case: Case, kind: ManualComponentKind, *, locked: bool = False
) -> tuple[ReducedDatasetView, Mock, Mock]:
    window = case.window
    view = window.dataset_view
    window.show_manual_fit(case.project, case.sample)
    view.set_y_range_locked(locked)
    window._begin_manual_component_interaction(kind)
    preview, submitted = Mock(), Mock()
    view.manual_component_preview_requested.connect(preview)
    view.manual_component_completed.connect(submitted)
    _paint(view.canvas)
    return view, preview, submitted


def _drag_spectrum(view: ReducedDatasetView) -> QPointF:
    canvas = view.canvas
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    _press(canvas, _position(canvas, axes, 0.41, 0.56))
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    end = _position(canvas, axes, 0.65, 0.68)
    _move(canvas, end)
    _paint(canvas)
    assert canvas.gesture.active
    return end


@pytest.mark.parametrize(
    ("first", "second"),
    (
        ("Lorentzian", "Lorentzian"),
        ("Elastic", "Elastic"),
        ("Background", "Background"),
        ("Lorentzian", "Background"),
    ),
)
def test_restart_manual_with_space_ends_old_drag_before_arming_new_one(
    case: Case, first: str, second: str, qt_slot_errors: list[BaseException]
) -> None:
    window = case.window
    view = window.dataset_view
    window.show_manual_fit(case.project, case.sample)
    editor = window.manual_fit_editor
    original = window._manual_draft
    first_button = editor.findChild(QToolButton, f"add{first}Button")
    next_button = editor.findChild(QToolButton, f"add{second}Button")
    assert first_button is not None and next_button is not None
    submitted = Mock()
    view.manual_component_completed.connect(submitted)
    first_button.setFocus()
    QTest.keyClick(first_button, Qt.Key.Key_Space)
    end = _drag_spectrum(view)
    if first != second:
        next_button.setFocus()
    assert next_button.hasFocus()
    prior = window._pending_manual_interaction
    QTest.keyClick(next_button, Qt.Key.Key_Space)
    _release(view.canvas, end)
    assert not qt_slot_errors
    submitted.assert_not_called()
    assert not view.canvas.gesture.active and window._manual_draft is original
    token = window._pending_manual_interaction
    kind = ManualComponentKind(second.casefold())
    assert token is not None and token is not prior and token.component_kind is kind
    assert view._manual_component_kind is kind
    _release(view.canvas, _drag_spectrum(view))
    submitted.assert_called_once()
    assert submitted.call_args.args[0] is kind
    assert window._pending_manual_interaction is None and not qt_slot_errors


@pytest.mark.parametrize("kind", ("manual", "spectrum-zoom", "overview"))
def test_group_spinbox_key_supersedes_held_gesture(
    case: Case, kind: str, qt_slot_errors: list[BaseException]
) -> None:
    view = case.window.dataset_view
    if kind == "manual":
        _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    spinbox = view.group_spinbox
    spinbox.setFocus()
    if kind == "overview":
        canvas = view.overview_canvas
        _paint(canvas)
        axes = view.overview_axes
        assert axes is not None
        end = _position(canvas, axes, 0.1, 0.5)
        _press(canvas, end)
        assert canvas.gesture.active
    else:
        canvas = view.canvas
        end = _drag_spectrum(view)
    QTest.keyClick(spinbox, Qt.Key.Key_Up)
    assert view.current_group_index == 1
    assert not canvas.gesture.active
    _release(canvas, end)
    assert view.current_group_index == 1
    assert case.window._pending_manual_interaction is None
    assert view._spectrum_zoom_rectangle is None and not qt_slot_errors


def test_manual_parameter_return_discards_drag_before_draft_edit(
    case: Case, qt_slot_errors: list[BaseException]
) -> None:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    reference = _set_runnable_background(window)
    view, _, submitted = _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    edit = window.manual_fit_editor.parameter_controls[reference].current
    edit.setFocus()
    end = _drag_spectrum(view)
    assert edit.hasFocus()
    QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    edit.selectAll()
    QTest.keyClicks(edit, "0.75")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert window._manual_draft is not None
    model = window._manual_draft.setup(0).model
    assert model is not None and model.b0 is not None
    assert model.b0.current_value == 0.75
    assert not view.canvas.gesture.active and window._pending_manual_interaction is None
    _release(view.canvas, end)
    submitted.assert_not_called()
    assert not qt_slot_errors


@pytest.mark.parametrize("redo", (False, True))
def test_mask_history_shortcut_finishes_preview_before_mutating(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    redo: bool,
    qt_slot_errors: list[BaseException],
) -> None:
    window, view = case.window, case.window.dataset_view
    window.enter_mask_task()
    window._edit_auto_boundary(0, BoundarySide.LEFT, -1.0)
    draft = window._mask_draft
    assert draft is not None and draft.can_undo
    if redo:
        window._undo_mask()
    start = draft.boundary_coordinates[0].left_energy
    expected = -1.0 if redo else -2.0
    button = window.mask_redo_button if redo else window.mask_undo_button
    key = QShortcut(QKeySequence(Qt.Key.Key_F8), window)
    key.activated.connect(button.click)
    command = "redo" if redo else "undo"
    original = getattr(MaskTaskDraft, command)
    held_when_mutated: list[bool] = []

    def observe(owner: MaskTaskDraft) -> None:
        held_when_mutated.append(view.canvas.gesture.active)
        original(owner)

    monkeypatch.setattr(MaskTaskDraft, command, observe)
    _paint(view.canvas)
    axes = view.spectrum_axes
    assert axes is not None
    low, high = axes.get_xlim()
    _press(view.canvas, _position(view.canvas, axes, (start - low) / (high - low), 0.5))
    end = _position(view.canvas, axes, 0.62, 0.5)
    _move(view.canvas, end)
    assert view.mask_boundary_gesture_active
    QTest.keyClick(window, Qt.Key.Key_F8)
    assert held_when_mutated == [False]
    assert not view.canvas.gesture.active
    _release(view.canvas, end)
    assert draft.boundary_coordinates[0].left_energy == expected
    assert not qt_slot_errors


def test_save_figure_action_shortcut_is_cancelled_by_modal_window_block(
    case: Case, monkeypatch: pytest.MonkeyPatch, qt_slot_errors: list[BaseException]
) -> None:
    window, view = case.window, case.window.dataset_view
    _, _, submitted = _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    menu = view._build_spectrum_context_menu()
    save = next(action for action in menu.actions() if action.text() == "Save Figure…")
    key = QShortcut(QKeySequence(Qt.Key.Key_F9), window)
    key.activated.connect(save.trigger)
    observed: list[bool] = []

    execute = QFileDialog.exec

    def choose(dialog: QFileDialog) -> int:
        assert view.canvas.gesture.active
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)

        def finish() -> None:
            observed.append(view.canvas.gesture.active)
            dialog.reject()

        QTimer.singleShot(0, finish)
        return execute(dialog)

    monkeypatch.setattr(QFileDialog, "exec", choose)
    end = _drag_spectrum(view)
    QTest.keyClick(window, Qt.Key.Key_F9)
    _release(view.canvas, end)
    assert observed == [False]
    submitted.assert_not_called()
    assert not view.canvas.gesture.active and not qt_slot_errors


@pytest.mark.parametrize("event", ("motion", "release"))
def test_manual_handler_finishes_quietly_if_drag_start_disappears(
    case: Case, event: str, qt_slot_errors: list[BaseException]
) -> None:
    view, _, submitted = _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    end = _drag_spectrum(view)
    view._manual_interaction_start = None
    if event == "motion":
        _move(view.canvas, end)
    else:
        # Call through the dispatcher so Matplotlib cannot log and swallow an
        # exception raised by the release handler on the offscreen backend.
        view._on_spectrum_button_release(
            MouseEvent(
                "button_release_event", view.canvas, 0, 0, button=MouseButton.LEFT
            )
        )
    assert not view.canvas.gesture.active and not qt_slot_errors
    submitted.assert_not_called()
    assert case.window._pending_manual_interaction is None


def test_autofit_group_button_key_supersedes_q_scrub(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    button = dialog.next_group_button
    button.setFocus()
    _start_q_band_drag(dialog, source)
    canvas = dialog.preview_canvas
    _move(canvas, _q_band_pointer(dialog, source, 2))
    assert dialog.current_group_index == 2 and canvas.gesture.active
    QTest.keyClick(button, Qt.Key.Key_Space)
    assert dialog.current_group_index == 3 and not canvas.gesture.active
    _paint(canvas)
    _release(canvas, _q_band_pointer(dialog, source, 5))
    assert dialog.current_group_index == 3 and not qt_slot_errors


def test_autofit_checkbox_rebuild_keeps_scrub_on_surviving_panel(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, pending = autofit_scrub
    row = dialog.outcome.recommendation.candidate_results.index(pending)
    checkbox = dialog.candidate_checkbox(row)
    checkbox.setFocus()
    _start_q_band_drag(dialog, source)
    canvas = dialog.preview_canvas
    _move(canvas, _q_band_pointer(dialog, source, 2))
    assert dialog.current_group_index == 2
    QTest.keyClick(checkbox, Qt.Key.Key_Space)
    assert not checkbox.isChecked() and canvas.gesture.active
    _paint(canvas)
    _move(canvas, _q_band_pointer(dialog, source, 4))
    _release(canvas, QPointF())
    assert dialog.current_group_index == 4
    assert not canvas.gesture.active and not qt_slot_errors


def test_parameter_viewer_panel_key_cancels_stable_zoom(
    case: Case,
    qt_slot_errors: list[BaseException],
) -> None:
    case.fit()
    window = case.window
    window.show_parameter_viewer()
    viewer = window.parameter_viewer
    assert viewer is not None
    canvas, toggle = viewer.canvas, viewer.panel_buttons["tau"]
    toggle.setFocus()
    _paint(canvas)
    axes = viewer.axes["fwhm"]
    _press(canvas, _position(canvas, axes, 0.3, 0.33))
    end = _position(canvas, axes, 0.7, 0.66)
    _move(canvas, end)
    assert canvas.gesture.active
    QTest.keyClick(toggle, Qt.Key.Key_Space)
    assert "tau" not in viewer.axes and not canvas.gesture.active
    _release(canvas, end)
    assert viewer._zoom_rectangle is None and not qt_slot_errors


def test_display_only_action_shortcut_does_not_end_manual_gesture(
    case: Case,
    qt_slot_errors: list[BaseException],
) -> None:
    window = case.window
    view, _, submitted = _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    action = window.toggle_inspector_action
    action.setShortcut(QKeySequence(Qt.Key.Key_F6))
    checked = action.isChecked()
    end = _drag_spectrum(view)
    QTest.keyClick(window, Qt.Key.Key_F6)
    assert action.isChecked() is not checked
    assert view.canvas.gesture.active
    _release(view.canvas, end)
    submitted.assert_called_once()
    assert not view.canvas.gesture.active and not qt_slot_errors


@pytest.mark.parametrize("kind", tuple(ManualComponentKind))
def test_manual_release_at_same_pixel_keeps_preview_after_remap(
    case: Case, kind: ManualComponentKind, qt_slot_errors: list[BaseException]
) -> None:
    view, preview, submitted = _open_manual_drag(case, kind)
    canvas = view.canvas
    axes = view.spectrum_axes
    assert axes is not None
    _press(canvas, _position(canvas, axes, 0.49, 0.2))
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    old_y = axes.get_ylim()
    end = _position(canvas, axes, 0.59, 0.93)
    _move(canvas, end)
    evaluation = view._manual_pending_evaluation
    assert evaluation is not None
    axes = view.spectrum_axes
    assert axes is not None
    # Overlays no longer remap Y. Exercise an explicit remap for every family.
    axes.set_ylim(old_y[0], old_y[1] + 1.0)
    if kind is not ManualComponentKind.BACKGROUND:
        if kind is ManualComponentKind.LORENTZIAN:
            # Lorentzian release X, not release Y, was used for the width hint.
            low, high = axes.get_xlim()
            axes.set_xlim(low, high + 0.8)
    _paint(canvas)
    assert axes.get_ylim() != old_y
    hints = preview.call_args.args[1]
    assert hints is not None
    _release(canvas, end)
    submitted.assert_called_once_with(kind, hints)
    assert view._manual_preview is not None
    np.testing.assert_allclose(
        view._manual_preview.display_evaluation.total, evaluation.total
    )
    assert not canvas.pointer_capture_active and not qt_slot_errors


@pytest.mark.parametrize("clear", ("pending", "display"))
def test_manual_empty_paint_discards_previously_visible_hints(
    case: Case, clear: str, qt_slot_errors: list[BaseException]
) -> None:
    view, _, submitted = _open_manual_drag(case, ManualComponentKind.LORENTZIAN)
    canvas = view.canvas
    axes = view.spectrum_axes
    assert axes is not None
    _press(canvas, _position(canvas, axes, 0.3, 0.6))
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    _move(canvas, _position(canvas, axes, 0.6, 0.6))
    _paint(canvas)
    assert view._manual_pending_evaluation is not None
    if clear == "pending":
        view.set_manual_pending_preview(None)
    else:
        view.set_manual_display_state(None, None)
    _paint(canvas)
    _release(canvas, QPointF(-10, -10))
    submitted.assert_not_called()
    assert view._manual_component_kind is None
    assert not canvas.pointer_capture_active and not qt_slot_errors


@pytest.mark.parametrize("kind", tuple(ManualComponentKind))
@pytest.mark.parametrize("first_repaint", (False, True))
def test_manual_release_preserves_click_and_ordinary_drag_hints(
    case: Case,
    kind: ManualComponentKind,
    first_repaint: bool,
    qt_slot_errors: list[BaseException],
) -> None:
    view, preview, submitted = _open_manual_drag(case, kind, locked=True)
    canvas = view.canvas
    axes = view.spectrum_axes
    assert axes is not None
    old_y = axes.get_ylim()
    _press(canvas, _position(canvas, axes, 0.3, 0.52))
    if first_repaint:
        _paint(canvas)
        axes = view.spectrum_axes
        assert axes is not None
        end = _position(canvas, axes, 0.67, 0.61)
        _move(canvas, end)
        _paint(canvas)
        assert view.spectrum_axes is not None
        assert view.spectrum_axes.get_ylim() == old_y
    else:
        # The release position must not replace the press point before a paint.
        end = _position(canvas, axes, 0.9, 0.75)
    hints = preview.call_args.args[1]
    _release(canvas, end)
    if kind is ManualComponentKind.LORENTZIAN and not first_repaint:
        submitted.assert_not_called()
    else:
        assert hints is not None
        submitted.assert_called_once_with(kind, hints)
    assert view._manual_component_kind is None
    assert not canvas.pointer_capture_active and not qt_slot_errors


@pytest.mark.parametrize("expanded", (False, True))
def test_scrub_skips_unpainted_mapping_and_resumes(
    case: Case, expanded: bool, qt_slot_errors: list[BaseException]
) -> None:
    view = case.window.dataset_view
    view.set_overview_visible(expanded)
    canvas = view.overview_canvas
    _paint(canvas)
    axes = view.overview_axes if expanded else view.navigator_axes
    assert axes is not None
    _press(canvas, _position(canvas, axes, 0.1, 0.5))
    assert canvas.pointer_capture_active and view.current_group_index == 0
    lo, hi = axes.get_xlim()
    axes.set_xlim(lo + 0.01, hi)
    _move(canvas, _position(canvas, axes, 0.9, 0.5))
    assert view.current_group_index == 0 and canvas.pointer_capture_active
    _paint(canvas)
    _move(canvas, _position(canvas, axes, 0.9, 0.5))
    assert view.current_group_index == 1
    _release(canvas, QPointF(canvas.width() + 50, -20))
    assert view.current_group_index == 1 and not canvas.pointer_capture_active
    assert not qt_slot_errors


def test_mask_replacement_span_failure_keeps_original_exception(
    case: Case, monkeypatch: pytest.MonkeyPatch, qt_slot_errors: list[BaseException]
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    canvas = view.canvas
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None

    def energy(x: float) -> QPointF:
        xmin, xmax = axes.get_xlim()
        return _position(canvas, axes, (x - xmin) / (xmax - xmin), 0.5)

    _press(canvas, energy(-2.0))
    _move(canvas, energy(-0.8))
    assert view._boundary_preview_spans
    failure = RuntimeError("replacement spans failed")

    def fail(*_args: object) -> None:
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(dataset_view_module, "_draw_mask_inspection_spans", fail)
        _move(canvas, energy(0.1))
    assert qt_slot_errors == [failure]
    qt_slot_errors.clear()
    assert view._boundary_preview_spans is None and not canvas.pointer_capture_active
    assert view._boundary_handle_positions["left"] == -2.0
    assert all(span.get_visible() for span in view._mask_inspection_spans)
    assert not window._mask_boundary_preview_active
    assert window.close_mask_task("discard")


def _symlog_y_view(axes: Axes | None) -> tuple[tuple[float, float], float]:
    assert axes is not None
    transform = axes.yaxis.get_transform()
    assert isinstance(transform, SymmetricalLogTransform)
    return axes.get_ylim(), float(transform.linthresh)


@pytest.mark.parametrize(
    "target",
    (
        "rail",
        "heatmap",
        "click",
        "next",
        "typed",
        "space",
        "disable",
        "replace",
        "cancel",
    ),
)
@pytest.mark.parametrize("locked", (False, True))
def test_dataset_group_view_updates_at_end_of_navigation(
    case: Case, target: str, locked: bool, qt_slot_errors: list[BaseException]
) -> None:
    view = case.window.dataset_view
    source = case.sample.dataset
    first, second = source.spectra
    second = replace(second, intensity=second.intensity * 30)
    state = case.window.workspace.add_dataset(
        case.project, replace(source, spectra=(first, second))
    )
    assert case.window.open_dataset(case.project, state)
    if target not in {"next", "typed"}:
        view.set_overview_visible(target in {"heatmap", "space"})
    view.set_y_scale("symlog")
    if target == "cancel":
        assert view.spectrum_axes is not None
        view.spectrum_axes.set_ylim(-0.2, 1.5)
    view.set_y_range_locked(locked)
    start = _symlog_y_view(view.spectrum_axes)

    if target == "next":
        QTest.mouseClick(view.next_button, _LEFT)
    elif target == "typed":
        view.group_spinbox.selectAll()
        QTest.keyClicks(view.group_spinbox, "2")
        QTest.keyClick(view.group_spinbox, Qt.Key.Key_Return)
    else:
        if target == "space":
            view.overview_toggle_button.setFocus()
        canvas = view.overview_canvas
        _paint(canvas)
        axes = view.overview_axes if view.overview_visible else view.navigator_axes
        assert axes is not None
        end = _position(canvas, axes, 0.9, 0.5)
        if target == "click":
            _press(canvas, end)
        else:
            _press(canvas, _position(canvas, axes, 0.1, 0.5))
            _move(canvas, end)
        assert view.current_group_index == 1 and canvas.pointer_capture_active
        assert _symlog_y_view(view.spectrum_axes) == start
        if target == "space":
            QTest.keyClick(view.overview_toggle_button, Qt.Key.Key_Space)
            assert not view.overview_visible
        elif target == "disable":
            view.set_q_navigation_enabled(False)
        elif target == "replace":
            view.replace_dataset(replace(state.dataset))
        elif target == "cancel":
            QTest.keyClick(canvas, Qt.Key.Key_Escape)
        if target in {"space", "disable", "replace", "cancel"}:
            assert not canvas.pointer_capture_active
        _release(canvas, end)
        assert not canvas.pointer_capture_active

    assert view.current_group_index == (0 if target == "cancel" else 1)
    assert not qt_slot_errors
    final = _symlog_y_view(view.spectrum_axes)
    if locked or target == "cancel":
        assert final == start
    else:
        assert final[0][1] > start[0][1] and final[1] > start[1]
        view.reset_view()
        assert _symlog_y_view(view.spectrum_axes) == final


@pytest.mark.parametrize("scrub", (False, True), ids=("next", "scrub"))
def test_autofit_group_view_updates_at_end_of_navigation(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    scrub: bool,
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    dialog.set_y_scale("symlog")
    start = _symlog_y_view(dialog.spectrum_axes)
    if scrub:
        _start_q_band_drag(dialog, source)
        end = _q_band_pointer(dialog, source, 2)
        _move(dialog.preview_canvas, end)
        assert dialog.current_group_index == 2
        assert all(
            _symlog_y_view(axes) == start
            for axes in dialog.spectrum_axes_by_candidate.values()
        )
        _release(dialog.preview_canvas, end)
    else:
        dialog._sync_controls()
        assert dialog.next_group_button.isEnabled()
        QTest.mouseClick(dialog.next_group_button, _LEFT)
        assert dialog.current_group_index == 1
    final = _symlog_y_view(dialog.spectrum_axes)
    assert final[0] != start[0] and final[1] != start[1]
    assert all(
        _symlog_y_view(axes) == final
        for axes in dialog.spectrum_axes_by_candidate.values()
    )
    dialog.reset_view()
    assert _symlog_y_view(dialog.spectrum_axes) == final
    assert not qt_slot_errors


def test_autofit_accepts_scrub_when_fwhm_panel_is_hidden(
    autofit_scrub: tuple[
        AutoFitCandidateDialog, CandidateFitResult, CandidateFitResult
    ],
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
) -> None:
    dialog, source, _ = autofit_scrub
    dialog.set_y_scale("symlog")
    button = dialog.fwhm_view_button
    assert button.isChecked()
    button.setFocus()
    start = _symlog_y_view(dialog.spectrum_axes)
    canvas = dialog.preview_canvas
    _start_q_band_drag(dialog, source)
    end = _q_band_pointer(dialog, source, 2)
    _move(canvas, end)
    assert dialog.current_group_index == 2 and canvas.pointer_capture_active
    assert _symlog_y_view(dialog.spectrum_axes) == start

    draw = Mock(wraps=dialog._draw_comparison)
    with monkeypatch.context() as patch:
        patch.setattr(dialog, "_draw_comparison", draw)
        QTest.keyClick(button, Qt.Key.Key_Space)
    draw.assert_called_once_with()
    assert not dialog.fwhm_axes_by_candidate and not canvas.pointer_capture_active
    final = _symlog_y_view(dialog.spectrum_axes)
    assert final[0] != start[0] and final[1] != start[1]
    assert all(
        _symlog_y_view(axes) == final
        for axes in dialog.spectrum_axes_by_candidate.values()
    )
    _release(canvas, end)
    assert dialog.current_group_index == 2 and not qt_slot_errors
    dialog.reset_view()
    assert _symlog_y_view(dialog.spectrum_axes) == final
