"""Dataset navigation and Mask toolbar regressions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton
from test_gui_canvas_gestures import _move, _paint, _position, _press, _release
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice2 import _padding_dataset

from ezqens.fitting import BACKGROUND_COMPONENT
from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS, Appearance
from ezqens.workflow import ManualComponentKind


def test_dataset_and_mask_tools_are_exclusive_and_restore_defaults(case: Case) -> None:
    window = case.window
    view = window.dataset_view
    tools = (
        view.box_zoom_button,
        view.pan_button,
        window.mask_rectangle_button,
        window.mask_lasso_button,
        window.mask_boundary_button,
    )
    assert view.box_zoom_button.isChecked()
    assert window.mask_task_bar.isHidden()
    view.pan_button.click()
    assert view.pan_button.isChecked()

    window.enter_mask_task()
    assert window.mask_boundary_button.isChecked()
    assert window.mask_exclude_button.isChecked()
    assert not window.mask_exclude_button.isEnabled()
    assert not window.mask_restore_button.isEnabled()
    assert window.mask_restore_button.toolTip()
    assert window.project_context_label.text().endswith("Mask editing")

    for button in tools:
        button.click()
        assert tuple(item for item in tools if item.isChecked()) == (button,)
    window.mask_rectangle_button.click()
    window.mask_restore_button.click()
    assert view.mask_operation == "restore"
    window.mask_lasso_button.click()
    assert view.mask_operation == "exclude"
    assert window.mask_exclude_button.isChecked()
    assert window.close_mask_task("discard")
    assert view.box_zoom_button.isChecked()
    assert all(not button.isChecked() for button in tools[1:])
    assert "Mask editing" not in window.project_context_label.text()


@pytest.mark.parametrize("locked", [True, False])
def test_spectrum_pan_persists_on_group_change_and_cancels_with_escape(
    case: Case, locked: bool
) -> None:
    view = case.window.dataset_view
    canvas = view.canvas
    view.set_y_range_locked(locked)
    view.pan_button.click()
    canvas.setFocus()
    _paint(canvas)
    axes = view.spectrum_axes
    assert axes is not None
    original = axes.get_xlim(), axes.get_ylim()
    start = _position(canvas, axes, 0.4, 0.45)
    end = _position(canvas, axes, 0.55, 0.61)
    _press(canvas, start)
    _move(canvas, end)
    assert axes.get_xlim() != original[0]
    assert axes.get_ylim() != original[1]
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    _release(canvas, end)
    assert (axes.get_xlim(), axes.get_ylim()) == original

    _paint(canvas)
    _press(canvas, start)
    _move(canvas, end)
    _release(canvas, end)
    panned = axes.get_xlim(), axes.get_ylim()
    assert panned[0] != original[0] and panned[1] != original[1]
    view.next_group()
    axes = view.spectrum_axes
    assert axes is not None
    assert axes.get_xlim() == panned[0]
    assert (axes.get_ylim() == panned[1]) is locked

    _paint(canvas)
    before = axes.get_xlim(), axes.get_ylim()
    _press(canvas, _position(canvas, axes, 0.4, 0.45))
    _move(canvas, _position(canvas, axes, 0.6, 0.63))
    view.box_zoom_button.click()
    assert (axes.get_xlim(), axes.get_ylim()) == before

    view.pan_button.click()
    _paint(canvas)
    _press(canvas, _position(canvas, axes, 0.4, 0.45))
    _move(canvas, _position(canvas, axes, 0.6, 0.63))
    view.previous_group()
    assert view.spectrum_axes is not None
    assert view.spectrum_axes.get_xlim() == before[0]


def test_reset_view_matches_a_spectrum_double_click(case: Case) -> None:
    view = case.window.dataset_view
    view.pan_button.click()
    axes = view.spectrum_axes
    assert axes is not None
    axes.set_xlim(-0.2, 0.2)
    axes.set_ylim(1, 2)
    view.reset_view_button.click()
    axes = view.spectrum_axes
    assert axes is not None
    reset = axes.get_xlim(), axes.get_ylim()

    axes.set_xlim(-0.2, 0.2)
    axes.set_ylim(1, 2)
    _paint(view.canvas)
    point = _position(view.canvas, axes, 0.5, 0.5)
    QTest.mouseDClick(view.canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())
    assert view.spectrum_axes is not None
    assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == reset


def test_spectrum_tools_follow_the_painted_axes_and_stay_above_the_data(
    case: Case,
) -> None:
    window = case.window
    view = window.dataset_view
    canvas = view.canvas

    def check_position() -> int:
        QApplication.processEvents()
        _paint(canvas)
        axes = view.spectrum_axes
        assert axes is not None
        toolbar = view.spectrum_view_tools
        assert toolbar.isVisible() and toolbar.parentWidget() is canvas
        assert canvas.rect().contains(toolbar.geometry())
        ratio = canvas.device_pixel_ratio
        top = (canvas.figure.bbox.height - axes.bbox.ymax) / ratio
        right = axes.bbox.xmax / ratio
        assert toolbar.y() + toolbar.height() <= top
        assert abs(toolbar.x() + toolbar.width() - right) <= 1
        assert view.spectrum_q_title is not None
        title_box = view.spectrum_q_title.get_window_extent()
        title_center = canvas.figure.bbox.height - (title_box.y0 + title_box.y1) / 2
        assert abs(toolbar.y() + toolbar.height() / 2 - title_center / ratio) <= 1
        return toolbar.x()

    window.resize(1280, 800)
    original = check_position()
    window.resize(1440, 900)
    resized = check_position()
    assert resized > original
    window.set_inspector_visible(True)
    assert check_position() < resized
    view.set_y_scale("log")
    check_position()
    case.fit()
    assert view.residual_axes is not None
    check_position()
    window._clear_open_context()
    assert view.spectrum_view_tools.isHidden()


def test_spectrum_tool_click_is_separate_from_a_corner_gesture(case: Case) -> None:
    view = case.window.dataset_view
    canvas = view.canvas
    _paint(canvas)
    QTest.mousePress(view.pan_button, Qt.MouseButton.LeftButton)
    assert not canvas.gesture.active
    QTest.mouseRelease(view.pan_button, Qt.MouseButton.LeftButton)
    assert view.pan_button.isChecked() and not canvas.gesture.active

    axes = view.spectrum_axes
    assert axes is not None
    start = _position(canvas, axes, 0.97, 0.96)
    end = _position(canvas, axes, 0.9, 0.9)
    original = axes.get_xlim(), axes.get_ylim()
    _press(canvas, start)
    assert canvas.gesture.active
    _move(canvas, end)
    _release(canvas, end)
    assert (axes.get_xlim(), axes.get_ylim()) != original
    assert not canvas.gesture.active


def test_navigator_height_matches_pre_toolbar_layout(case: Case) -> None:
    view = case.window.dataset_view
    font_height = view.fontMetrics().height()
    for expanded, expected in (
        (True, font_height * 8),
        (False, max(38, round(font_height * 2.5))),
    ):
        view.set_overview_visible(expanded)
        QApplication.processEvents()
        assert view.overview_canvas.height() == expected
        assert view.controls_container.height() == expected


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
@pytest.mark.parametrize(("width", "height"), [(1280, 800), (1440, 900)])
def test_mask_toolbar_fits_aligned_columns(
    case: Case, appearance: Appearance, width: int, height: int
) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        window.set_inspector_visible(True)
        window.resize(width, height)
        window.splitter.setSizes([260, width - 260 - 420 - 16, 420])
        window.enter_mask_task()
        QApplication.processEvents()

        bar = window.mask_task_bar
        assert (window.width(), window.height()) == (width, height)
        assert window.splitter.sizes()[::2] == [260, 420]
        assert bar.width() <= window.dataset_view.width()
        columns = (
            (window.mask_exclude_button, window.mask_restore_button),
            (
                window.mask_rectangle_button.parentWidget(),
                window.mask_boundary_all_button,
            ),
            (window.mask_rerun_button, window.mask_disable_auto_button),
            (window.mask_reset_group_button, window.mask_reset_all_button),
            (window.mask_undo_button, window.mask_redo_button),
            (window.mask_save_button, window.mask_close_button),
        )
        for top, bottom in columns:
            assert top is not None
            assert top.x() == bottom.x()
            assert top.width() == bottom.width()
            assert top.y() == columns[0][0].y()
            assert bottom.y() == columns[0][1].y()
            assert (
                top.height() == bottom.height() == DEFAULT_LAYOUT_TOKENS.control_height
            )

        for button in bar.findChildren(QToolButton):
            assert bar.rect().contains(
                QRect(button.mapTo(bar, QPoint()), button.size())
            )
            assert button.width() >= button.sizeHint().width()
        left = window.mask_exclude_button.mapTo(bar, QPoint()).x()
        right = (
            window.mask_close_button.mapTo(bar, QPoint()).x()
            + window.mask_close_button.width()
        )
        assert abs((left + right) / 2 - bar.width() / 2) <= 1

        assert window.mask_rerun_button.text() == "Run AutoMask"
        assert window.mask_reset_group_button.text() == "Reset Q"
        assert (
            window.mask_reset_group_button.toolTip()
            == "Reset the mask for the current Q"
        )
        assert window.mask_boundary_all_button.text() == "Apply to All Q"
        assert "appl" in window.mask_boundary_all_button.toolTip().lower()
        assert (
            window.mask_redo_button.toolButtonStyle()
            == window.mask_undo_button.toolButtonStyle()
        )
        history_style = (
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            if width == 1440 or bar.width() >= bar._labelled_width
            else Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        assert window.mask_undo_button.toolButtonStyle() == history_style

        for button in (
            window.dataset_view.reset_view_button,
            window.dataset_view.box_zoom_button,
            window.dataset_view.pan_button,
            window.mask_rectangle_button,
            window.mask_lasso_button,
            window.mask_boundary_button,
        ):
            assert (
                button.width()
                == button.height()
                == DEFAULT_LAYOUT_TOKENS.control_height
            )
            assert button.accessibleName() and button.toolTip()
            assert not button.icon().isNull()
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_mask_toolbar_gap_states_hysteresis_and_centred_block(case: Case) -> None:
    window = case.window
    window.enter_mask_task()
    bar = window.mask_task_bar
    slot = bar._hint_slot
    tokens = DEFAULT_LAYOUT_TOKENS
    fit = bar._labelled_width
    thresholds = (fit, fit + bar._hint_widths[0], fit + bar._hint_widths[1])
    columns = [
        bar.grid.itemAtPosition(0, column) for column in range(bar.grid.columnCount())
    ]

    def check(width: int, state: int, spacing: int) -> None:
        bar.setFixedWidth(width)
        QApplication.processEvents()
        assert slot.isVisible() == (state >= 2)
        assert bar.tool_hint_second_line.isVisible() == (state == 2)
        assert (
            window.mask_undo_button.toolButtonStyle()
            is Qt.ToolButtonStyle.ToolButtonIconOnly
        ) == (state == 0)
        assert bar.grid.horizontalSpacing() == spacing
        frames = []
        for item in columns:
            assert item is not None
            widget = item.widget()
            assert widget is not None
            x = widget.mapTo(bar, QPoint()).x()
            frames.append((x, x + widget.width()))
        assert all(
            next_left - right == spacing
            for (_, right), (next_left, _) in zip(frames[:-1], frames[1:], strict=True)
        )
        right = slot.x() + slot.width() if state >= 2 else frames[-1][1]
        assert abs(frames[0][0] + right - bar.width()) <= 2
        if state >= 2:
            assert bar.tool_hint.mapTo(slot, QPoint()).x() == 24
            assert abs(slot.x() - frames[-1][1]) <= 1
            assert right <= bar.width()

    base = tokens.toolbar_spacing
    maximum = tokens.mask_toolbar_max_spacing
    band = tokens.mask_toolbar_hint_hysteresis
    check(fit - 8, 0, base)
    for state, threshold in enumerate(thresholds):
        previous_gaps = base if state == 0 else maximum
        check(threshold + band - 1, state, previous_gaps)
        check(threshold + band, state + 1, base)
        check(threshold + band - 1, state + 1, base)
        check(threshold, state + 1, base)
        check(threshold - 1, state, previous_gaps)
        check(threshold + band - 1, state, previous_gaps)
        check(threshold + band + 24, state + 1, base + 4)
    check(thresholds[-1] + 400, 3, maximum)


@pytest.mark.parametrize("one_line", (False, True))
def test_mask_toolbar_hints_keep_positions_for_every_tool_and_operation(
    case: Case, one_line: bool
) -> None:
    window = case.window
    window.enter_mask_task()
    bar = window.mask_task_bar
    bar.setFixedWidth(bar._labelled_width + bar._hint_widths[one_line] + 12)
    QApplication.processEvents()
    assert window.mask_boundary_button.isChecked()
    buttons = bar.findChildren(QToolButton)
    positions = [button.mapTo(bar, QPoint()).x() for button in buttons]
    for button, first, second in (
        (
            window.mask_boundary_button,
            "Boundary: drag a dashed line,",
            "or click its number to type a value",
        ),
        (window.mask_rectangle_button, "Rectangle: drag a box", "to exclude points"),
        (window.mask_lasso_button, "Lasso: draw around points", "to exclude them"),
        (
            window.dataset_view.box_zoom_button,
            "Box Zoom: drag a box to zoom in;",
            "double-click to reset",
        ),
        (
            window.dataset_view.pan_button,
            "Pan: drag to move the view;",
            "double-click to reset",
        ),
    ):
        button.click()
        operations = (
            (window.mask_restore_button, window.mask_exclude_button)
            if button in (window.mask_rectangle_button, window.mask_lasso_button)
            else (None,)
        )
        for operation in operations:
            if operation is not None:
                operation.click()
            line = (
                second.replace("exclude", "restore")
                if operation is window.mask_restore_button
                else second
            )
            QApplication.processEvents()
            assert bar.tool_hint.isVisible()
            assert bar.tool_hint_second_line.isVisible() is not one_line
            assert bar.tool_hint.text() == (f"{first} {line}" if one_line else first)
            if not one_line:
                assert bar.tool_hint_second_line.text() == line
                assert (
                    bar.tool_hint.mapTo(bar, QPoint()).y()
                    == window.mask_save_button.mapTo(bar, QPoint()).y()
                )
                assert (
                    bar.tool_hint_second_line.mapTo(bar, QPoint()).y()
                    == window.mask_close_button.mapTo(bar, QPoint()).y()
                )
            assert [item.mapTo(bar, QPoint()).x() for item in buttons] == positions


@pytest.mark.parametrize("scale", ["linear", "symlog", "log"])
@pytest.mark.parametrize("mask_open", [True, False])
def test_double_click_frames_points_drawn_in_each_mode(
    case: Case, scale: str, mask_open: bool
) -> None:
    window = case.window
    original = case.sample.dataset
    intensity = np.array([8.0, 10.0, 100.0, 1e-12, 9.0])
    sample = window.workspace.add_dataset(
        case.project,
        replace(
            original,
            spectra=(
                replace(original.spectra[0], intensity=intensity),
                original.spectra[1],
            ),
        ),
    )
    assert window.open_dataset(case.project, sample)
    window.enter_mask_task()
    window._exclude_rectangle(0, -0.5, 0.5, 80.0, 110.0, "exclude")
    window._exclude_rectangle(0, 0.5, 1.5, 0.0, 0.1, "exclude")
    assert window.save_mask_task()
    if not mask_open:
        assert window.close_mask_task("discard")
    view = window.dataset_view
    view.set_y_scale(scale)
    axes = view.spectrum_axes
    assert axes is not None
    axes.set_ylim(3, 5)
    _paint(view.canvas)
    point = _position(view.canvas, axes, 0.6, 0.5)
    QTest.mouseDClick(view.canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())
    assert view.spectrum_axes is not None
    lower, upper = view.spectrum_axes.get_ylim()
    assert (upper > 100) if mask_open else (upper < 20)
    if scale == "log" and mask_open:
        floor = np.percentile(intensity, 10) / 100
        top = 100.0
        assert lower == pytest.approx(floor * (top / floor) ** -0.05)


@pytest.mark.parametrize("scale", ["log", "symlog"])
@pytest.mark.parametrize("lock_y", [False, True])
def test_mask_reframes_the_same_points_on_scale_change_and_reset(
    case: Case, scale: str, lock_y: bool
) -> None:
    window = case.window
    dataset = case.sample.dataset
    spectrum = replace(
        dataset.spectra[0], intensity=np.array([80.0, -8.0, 10.0, 12.0, -60.0])
    )
    sample = window.workspace.add_dataset(
        case.project, replace(dataset, spectra=(spectrum, dataset.spectra[1]))
    )
    assert window.open_dataset(case.project, sample)
    window.enter_mask_task()
    view = window.dataset_view
    view.set_y_range_locked(lock_y)
    view.mask_boundary_value_requested.emit(0, "left", "-1")
    view.mask_boundary_value_requested.emit(0, "right", "1")
    assert view.selection is not None
    assert view.selection.excluded_mask(0).tolist() == [True, False, False, False, True]

    view.box_zoom_button.click()

    def double_click_after_zooming() -> None:
        axes = view.spectrum_axes
        assert axes is not None
        axes.set_xlim(-0.5, 0.5)
        axes.set_ylim(5, 15)
        _paint(view.canvas)
        point = _position(view.canvas, axes, 0.5, 0.5)
        QTest.mouseDClick(view.canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())

    def assert_mask_frame(expected_scale: str) -> tuple[float, float]:
        axes = view.spectrum_axes
        assert axes is not None and axes.get_yscale() == expected_scale
        assert axes.get_xlim() == (-2.2, 2.2)
        low, high = limits = axes.get_ylim()
        assert (
            (0 < low < 80 < high)
            if expected_scale == "log"
            else (low < -60 < 80 < high)
        )
        assert view._locked_y_limits == (limits if lock_y else None)
        return limits

    view.set_y_scale(scale)
    alternate_y = assert_mask_frame(scale)
    if lock_y:
        view.next_group()
        assert assert_mask_frame(scale) == alternate_y
        view.previous_group()
        assert assert_mask_frame(scale) == alternate_y
    view.set_y_scale("linear")
    restored_y = assert_mask_frame("linear")
    double_click_after_zooming()
    assert assert_mask_frame("linear") == restored_y

    assert window.save_mask_task()
    assert window.close_mask_task("discard")
    for normal_scale in (scale, "linear"):
        view.set_y_scale(normal_scale)
        axes = view.spectrum_axes
        assert axes is not None and axes.get_yscale() == normal_scale
        low, high = axes.get_ylim()
        assert axes.get_xlim() == (-1.1, 1.1)
        assert -30 < low < 12 < high < 40
        assert view._locked_y_limits == ((low, high) if lock_y else None)


def test_mask_actions_keep_the_current_unlocked_view(case: Case) -> None:
    window = case.window
    view = window.dataset_view
    view.set_y_range_locked(False)
    axes = view.spectrum_axes
    assert axes is not None
    axes.set_xlim(-2.2, 2.2)
    axes.set_ylim(0.5, 3.5)
    limits = axes.get_xlim(), axes.get_ylim()

    def check(action: Callable[[], object]) -> None:
        action()
        assert view.spectrum_axes is not None
        assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == limits

    check(window.enter_mask_task)
    draft = window._mask_draft
    assert draft is not None

    def drag_boundary() -> None:
        _paint(view.canvas)
        axes = view.spectrum_axes
        assert axes is not None
        start = view._boundary_handle_positions["left"]
        start_x = (start - limits[0][0]) / (limits[0][1] - limits[0][0])
        end_x = (-0.8 - limits[0][0]) / (limits[0][1] - limits[0][0])
        press = _position(view.canvas, axes, start_x, 0.5)
        release = _position(view.canvas, axes, end_x, 0.5)
        _press(view.canvas, press)
        _move(view.canvas, release)
        _release(view.canvas, release)

    check(drag_boundary)
    assert draft.boundary_coordinates[0].left_energy > -2
    check(lambda: view.mask_boundary_value_requested.emit(0, "right", "1.1"))
    assert draft.boundary_coordinates[0].right_energy == 1
    check(lambda: window._apply_mask_boundary_to_all_groups(confirmed=True))
    assert draft.boundary_coordinates[1] == draft.boundary_coordinates[0]
    check(window._undo_mask)
    check(window._redo_mask)
    check(window._reset_mask_group)
    check(lambda: window._reset_mask_all(confirmed=True))
    check(lambda: view.mask_rectangle_requested.emit(0, -0.5, 0.5, 2.5, 3.2, "exclude"))
    assert draft.selection.excluded_mask(0)[2]
    triangle = ((-0.8, 2.5), (0.8, 2.5), (0, 3.4))
    check(lambda: view.mask_lasso_requested.emit(0, triangle, "restore"))
    assert not draft.selection.excluded_mask(0)[2]
    check(lambda: window.rerun_auto_mask(confirmed=True))
    check(lambda: window.close_mask_task("discard"))


def test_disable_auto_mask_keeps_current_unlocked_view(case: Case) -> None:
    window = case.window
    sample = window.workspace.add_dataset(case.project, _padding_dataset())
    assert window.open_dataset(case.project, sample)
    window.enter_mask_task()
    view = window.dataset_view
    view.set_y_range_locked(False)
    axes = view.spectrum_axes
    assert axes is not None and window.mask_disable_auto_button.isEnabled()
    axes.set_xlim(4.0, 6.1)
    axes.set_ylim(1.0, 4.0)
    window.mask_disable_auto_button.click()
    assert (
        window._mask_draft is not None and not window._mask_draft.can_disable_auto_mask
    )
    assert view.spectrum_axes is not None
    assert view.spectrum_axes.get_xlim() == (4.0, 6.1)
    assert view.spectrum_axes.get_ylim() == (1.0, 4.0)


@pytest.mark.parametrize("descending", [False, True])
def test_mask_shading_meets_both_boundaries_and_leaves_other_runs_alone(
    case: Case, descending: bool
) -> None:
    window = case.window
    original = case.sample.dataset
    spectra = original.spectra
    if descending:
        spectra = tuple(
            replace(
                s,
                energy=s.energy[::-1],
                intensity=s.intensity[::-1],
                uncertainty=s.uncertainty[::-1],
            )
            for s in spectra
        )
    sample = window.workspace.add_dataset(
        case.project, replace(original, spectra=spectra)
    )
    assert window.open_dataset(case.project, sample)
    window.enter_mask_task()
    view = window.dataset_view
    view.mask_boundary_value_requested.emit(0, "left", "-1")
    view.mask_boundary_value_requested.emit(0, "right", "1")
    view.mask_rectangle_requested.emit(0, -0.5, 0.5, 2.5, 3.5, "exclude")
    ranges = sorted(
        (span.get_bbox().xmin, span.get_bbox().xmax)
        for span in view._mask_inspection_spans
    )
    assert ranges == [
        (-2, view._boundary_handle_positions["left"]),
        (0, 0),
        (view._boundary_handle_positions["right"], 2),
    ]


def test_manual_component_changes_and_run_fit_keep_the_view(case: Case) -> None:
    window = case.window
    view = window.dataset_view
    window.show_manual_fit(case.project, case.sample)
    view.set_y_range_locked(False)
    axes = view.spectrum_axes
    assert axes is not None
    axes.set_xlim(-1.3, 1.2)
    axes.set_ylim(0.2, 4.4)
    limits = axes.get_xlim(), axes.get_ylim()

    def check_limits() -> None:
        assert view.spectrum_axes is not None
        assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == limits

    window._begin_manual_component_interaction(ManualComponentKind.BACKGROUND)
    window._complete_manual_component_interaction(
        ManualComponentKind.BACKGROUND,
        {
            "first_energy": -1.0,
            "first_height": 1.0,
            "second_energy": 1.0,
            "second_height": 1.0,
        },
    )
    check_limits()
    window.manual_fit_editor.run_button.click()
    assert window._manual_fit_result is not None
    check_limits()
    window._remove_manual_component(BACKGROUND_COMPONENT)
    assert window._manual_fit_result is None
    check_limits()
