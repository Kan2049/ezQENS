"""Save live figures and exercise the v1.0 plotting/Workspace controls."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO, Literal
from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt, QTimer
from PySide6.QtGui import (
    QContextMenuEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QLineEdit,
    QMenu,
    QStyle,
    QStyleOptionToolButton,
    QWidget,
)
from shiboken6 import delete
from test_gui_export import Case, _action
from test_gui_export import case as case
from test_gui_unified_result import _respond

import ezqens.gui.export_gui as exports
import ezqens.gui.main_window as main_window
from ezqens.gui.dataset_view import ReducedDatasetView
from ezqens.gui.theme import Q_NAVIGATION_SELECTION, Appearance
from ezqens.preprocessing import BoundarySide
from ezqens.workflow import ResultWorkingCopy, SavedFitResult, set_best_saved_result

_FORMATS = {
    "png": ("PNG image (*.png)", b"\x89PNG\r\n\x1a\n"),
    "pdf": ("PDF document (*.pdf)", b"%PDF-"),
    "svg": ("SVG image (*.svg)", b"<svg"),
}


def _menu(case: Case, role: str) -> tuple[Figure, QMenu]:
    view = case.window.dataset_view
    if role == "overview":
        return view.overview_canvas.figure, view._build_overview_context_menu()
    if role == "parameters":
        case.window.show_parameter_viewer()
        viewer = case.window.parameter_viewer
        assert viewer is not None
        return viewer.canvas.figure, viewer.build_context_menu("fwhm")
    return view.canvas.figure, view._build_spectrum_context_menu()


def _held_mask_event(
    name: str, view: ReducedDatasetView, x: float, y: float, *, dblclick: bool = False
) -> MouseEvent:
    return MouseEvent(
        name,
        view.canvas,
        x,  # type: ignore[arg-type]  # Keep fractional display coordinates.
        y,  # type: ignore[arg-type]
        button=MouseButton.LEFT,
        dblclick=dblclick,
        buttons={MouseButton.LEFT} if name == "motion_notify_event" else None,
    )


@pytest.mark.parametrize("role", ("spectrum", "overview", "parameters"))
@pytest.mark.parametrize("fmt", tuple(_FORMATS))
def test_save_figure_from_each_menu(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, fmt: str
) -> None:
    window = case.window
    window._appearance_controller.set_appearance(Appearance.DARK)
    try:
        case.fit(1)
        case.save_as("A/B")
        figure, menu = _menu(case, role)
        if role == "spectrum":
            assert len(figure.axes) == 2  # Spectrum plus residual.
        elif role == "parameters":
            assert len(figure.axes) == 3  # The complete viewer, not one panel.
        axes = figure.axes[0]
        lower, upper = axes.get_xlim()
        axes.set_xlim(lower + (upper - lower) * 0.1, upper)
        figure.canvas.draw()
        limits = [
            (ax.get_xlim(), ax.get_ylim(), ax.get_yscale(), ax.get_position().bounds)
            for ax in figure.axes
        ]
        appearance = [ax.get_facecolor() for ax in figure.axes]
        size = tuple(figure.get_size_inches())
        engine = figure.get_layout_engine()
        workspace = case.session.result_workspace
        source = case.sample.source_path
        assert source is not None
        source.parent.mkdir()
        case.settings.setValue("export/last_directory", str(tmp_path / "missing"))
        expected = {
            "spectrum": "Sample_A_B_Q02.png",
            "overview": "Sample_overview.png",
            "parameters": "Sample_A_B_parameters.png",
        }[role]
        calls: list[tuple[str, str]] = []
        filter_, signature = _FORMATS[fmt]

        def choose(
            _parent: QWidget, _title: str, default: str, filters: str
        ) -> tuple[str, str]:
            calls.append((default, filters))
            return str(tmp_path / "figure"), filter_

        monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
        replace = os.replace
        destinations: list[Path] = []

        def install(temporary: Path, destination: Path) -> None:
            assert temporary != destination and temporary.parent == destination.parent
            assert signature in temporary.read_bytes()[:512]
            destinations.append(destination)
            replace(temporary, destination)

        monkeypatch.setattr(os, "replace", install)
        assert menu.actions()[-2].isSeparator()
        assert menu.actions()[-1].text() == "Save Figure…"
        with rc_context({"savefig.bbox": "tight"}):
            _action(menu, "Save Figure…").trigger()
        path = tmp_path / f"figure.{fmt}"
        assert destinations == [path]
        payload = path.read_bytes()
        assert len(payload) > 100 and signature in payload[:512]
        if role == "parameters" and fmt == "svg":
            assert Q_NAVIGATION_SELECTION.fill.encode() not in payload
            assert Q_NAVIGATION_SELECTION.outline.encode() not in payload
        if fmt == "png":
            image = QImage(str(path))
            assert image.pixelColor(0, 0).name() == "#ffffff"
            assert image.dotsPerMeterX() == pytest.approx(300 / 0.0254, abs=1)
            assert (image.width(), image.height()) == pytest.approx(
                tuple(value * 300 for value in size), abs=1
            )
        assert calls == [
            (
                str(source.parent / expected),
                ";;".join(item[0] for item in _FORMATS.values()),
            )
        ]
        assert case.settings.value("export/last_directory") == str(tmp_path)
        assert tuple(figure.get_size_inches()) == size
        assert figure.get_layout_engine() is engine
        assert case.session.result_workspace is workspace
        assert [ax.get_facecolor() for ax in figure.axes] == appearance
        for ax, (xlim, ylim, scale, bounds) in zip(figure.axes, limits, strict=True):
            assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
            assert ax.get_yscale() == scale
            assert ax.get_position().bounds == pytest.approx(bounds)
    finally:
        window._appearance_controller.set_appearance(Appearance.SYSTEM)


@pytest.mark.parametrize("fitted", (False, True))
def test_spectrum_default_name_and_read_only_save_during_mask(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fitted: bool
) -> None:
    if fitted:
        case.fit()
    case.window.enter_mask_task()
    draft = case.window._mask_draft
    assert draft is not None
    state = draft.selection
    case.settings.setValue("export/last_directory", str(tmp_path))
    calls: list[str] = []

    def choose(
        _parent: QWidget, _title: str, default: str, _filters: str
    ) -> tuple[str, str]:
        calls.append(default)
        return default, _FORMATS["png"][0]

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    _figure, menu = _menu(case, "spectrum")
    action = _action(menu, "Save Figure…")
    assert action.isEnabled()
    action.trigger()
    expected = tmp_path / ("Sample_Untitled_Q01.png" if fitted else "Sample_Q01.png")
    assert calls == [str(expected)] and expected.is_file()
    assert case.window._mask_draft is draft and draft.selection is state


@pytest.mark.parametrize("failure", ("savefig", "replace"))
def test_figure_failed_overwrite_preserves_file_and_live_state(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    controller = case.window._appearance_controller
    controller.set_appearance(Appearance.DARK)
    try:
        _check_failed_overwrite(case, tmp_path, monkeypatch, failure)
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def _check_failed_overwrite(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    figure, menu = _menu(case, "overview")
    axes = figure.axes[0]
    engine = figure.get_layout_engine()
    live_style = (
        axes.get_facecolor(),
        axes.yaxis.label.get_color(),
        axes.spines["left"].get_edgecolor(),
    )
    assert live_style[0] != to_rgba("white")
    path = tmp_path / "plot.pdf"
    path.write_bytes(b"old")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_: (str(path.with_suffix("")), _FORMATS["pdf"][0]),
    )
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        exports,
        "show_message_dialog",
        lambda _parent, title, message: messages.append((title, message)),
    )

    def partial(stream: BinaryIO, **kwargs: object) -> None:
        assert kwargs["format"] == "pdf"
        assert axes.get_facecolor() == to_rgba("white")
        assert axes.yaxis.label.get_color() != live_style[1]
        assert figure.get_layout_engine() is not engine
        stream.write(b"partial")
        raise OSError("partial")

    def locked(temporary: Path, destination: Path) -> None:
        assert destination == path
        assert temporary.read_bytes().startswith(b"%PDF-")
        raise PermissionError("locked")

    if failure == "savefig":
        monkeypatch.setattr(figure, "savefig", partial)
    else:
        monkeypatch.setattr(os, "replace", locked)

    confirm = _respond(("Replace Export Files", "Cancel"))
    _action(menu, "Save Figure…").trigger()
    assert any(path.name in label for label in confirm)
    assert not messages and path.read_bytes() == b"old"
    _respond(("Replace Export Files", "Replace"))
    _action(menu, "Save Figure…").trigger()
    [(title, message)] = messages
    assert title == "Save Figure Failed"
    prefix = (
        "The figure was not saved. Any existing file at this location is unchanged.\n"
    )
    assert message == (
        prefix + "partial"
        if failure == "savefig"
        else prefix + "locked" + exports._LOCKED_FILE_HINT
    )
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".ezqens-figure-*"))
    assert case.settings.value("export/last_directory") is None
    assert figure.get_layout_engine() is engine
    assert (
        axes.get_facecolor(),
        axes.yaxis.label.get_color(),
        axes.spines["left"].get_edgecolor(),
    ) == live_style


@pytest.mark.parametrize(
    "change",
    (
        "group",
        "dataset",
        "result",
        "viewer-result",
        "close-viewer",
        "destroy-viewer",
        "confirm-overwrite",
    ),
)
def test_save_figure_rechecks_display_identity_after_modal_dialogs(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    window = case.window
    result_changes = change in {"result", "viewer-result"}
    previous = None
    if result_changes:
        case.fit()
        previous = case.save_as("A")
        case.save_as("A" if change == "viewer-result" else "B")
        window._activate_manual_session(case.session)
    is_viewer = change in {"viewer-result", "close-viewer", "destroy-viewer"}
    if is_viewer and not result_changes:
        case.fit()
    _figure, menu = _menu(case, "parameters" if is_viewer else "spectrum")
    viewer = window.parameter_viewer
    path = tmp_path / "plot.png"
    messages: list[tuple[QWidget, str, str]] = []
    monkeypatch.setattr(
        exports,
        "show_message_dialog",
        lambda parent, title, detail: messages.append((parent, title, detail)),
    )

    def choose(*_args: object) -> tuple[str, str]:
        if change == "group":
            window.dataset_view.set_current_group(1)
        elif change == "dataset":
            assert window.open_dataset(case.project, case.resolution)
        elif result_changes:
            assert previous is not None
            window._open_saved_result(case.project, case.sample, previous)
        elif change == "close-viewer":
            assert viewer is not None
            viewer.close()
        elif change == "destroy-viewer":
            assert viewer is not None
            delete(viewer)
        if change == "confirm-overwrite":
            return str(path.with_suffix("")), _FORMATS["png"][0]
        return str(path), _FORMATS["png"][0]

    if change == "confirm-overwrite":
        path.write_bytes(b"old")

        def confirm(_parent: QWidget, paths: tuple[Path, ...]) -> bool:
            assert paths == (path,)
            window.dataset_view.set_current_group(1)
            return True

        monkeypatch.setattr(exports, "_confirm_replace", confirm)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    try:
        _action(menu, "Save Figure…").trigger()
    finally:
        if change == "destroy-viewer":
            window.parameter_viewer = None
    assert messages == [
        (
            viewer if change == "viewer-result" else window,
            "Save Figure",
            "The displayed figure changed while choosing a file. "
            "The figure was not saved.",
        )
    ]
    if change == "confirm-overwrite":
        assert path.read_bytes() == b"old"
    else:
        assert not path.exists()
    assert case.settings.value("export/last_directory") is None


@pytest.mark.parametrize(
    "change", ("same-name-saved", "untitled-to-saved", "saved-to-untitled", "viewer")
)
def test_save_figure_requires_same_active_result_entry(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    window = case.window
    case.fit()
    saved = case.save_as("Untitled")

    def fresh_fit() -> None:
        window._fresh_workspace_dataset(case.project, case.sample)
        case.fit()

    if change == "same-name-saved":
        case.save_as(saved.name)
    elif change == "untitled-to-saved":
        fresh_fit()
    active = case.session.result_workspace.active_item
    assert isinstance(
        active, ResultWorkingCopy if change == "untitled-to-saved" else SavedFitResult
    )
    role = "parameters" if change == "viewer" else "spectrum"
    _figure, menu = _menu(case, role)
    original = window._displayed_figure(role)
    assert original is not None
    path = tmp_path / f"{original.stem}.png"
    messages: list[tuple[QWidget, str, str]] = []
    monkeypatch.setattr(
        exports,
        "show_message_dialog",
        lambda parent, title, message: messages.append((parent, title, message)),
    )

    def choose(*_args: object) -> tuple[str, str]:
        if change == "viewer":
            # Replace the active entry before the Viewer has refreshed.
            session = case.session
            session.result_workspace = set_best_saved_result(
                session.result_workspace, saved
            )
        elif change == "saved-to-untitled":
            fresh_fit()
        else:
            if change == "untitled-to-saved":
                _respond(("Replace Untitled", "Discard"))
            window._open_saved_result(case.project, case.sample, saved)
        current_item = case.session.result_workspace.active_item
        assert current_item is not active and isinstance(
            current_item,
            ResultWorkingCopy if change == "saved-to-untitled" else SavedFitResult,
        )
        current = window._displayed_figure(role)
        assert current is not None
        assert current.stem == original.stem and current.group == original.group
        assert current.figure is original.figure
        assert current.viewer_result is original.viewer_result
        return str(path), _FORMATS["png"][0]

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    _action(menu, "Save Figure…").trigger()
    assert messages == [
        (
            original.viewer if original.viewer is not None else window,
            "Save Figure",
            "The displayed figure changed while choosing a file. "
            "The figure was not saved.",
        )
    ]
    assert not path.exists()
    assert case.settings.value("export/last_directory") is None

    # The same display with no replacement during the next picker still saves.
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_: (str(path), _FORMATS["png"][0])
    )
    _action(menu, "Save Figure…").trigger()
    assert path.read_bytes().startswith(_FORMATS["png"][1])
    assert case.settings.value("export/last_directory") == str(tmp_path)
    assert len(messages) == 1


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_selected_sample_branch_still_draws_expand_indicator(
    case: Case, appearance: Appearance
) -> None:
    case.fit()
    case.save_as("Result")
    tree = case.window.workspace.tree
    row = case.row(case.sample)
    case.window._appearance_controller.set_appearance(appearance)
    try:
        tree.setCurrentItem(row)
        assert row.isSelected() and row.childCount() == 1
        rect = tree.visualItemRect(row)
        branch = QRect(
            rect.x() - tree.indentation(), rect.y(), tree.indentation(), rect.height()
        )
        row.setExpanded(True)
        QApplication.processEvents()
        opened = tree.viewport().grab(branch).toImage()
        row.setExpanded(False)
        QApplication.processEvents()
        closed = tree.viewport().grab(branch).toImage()
        assert not opened.isNull() and not closed.isNull() and opened != closed
    finally:
        case.window._appearance_controller.set_appearance(Appearance.SYSTEM)


def test_viewer_plus_has_no_indicator_but_opens_menu(case: Case) -> None:
    case.fit()
    case.window.show_parameter_viewer()
    viewer = case.window.parameter_viewer
    assert viewer is not None
    button = viewer.add_button
    option = QStyleOptionToolButton()
    option.initFrom(button)
    option.features |= QStyleOptionToolButton.ToolButtonFeature.HasMenu
    assert (
        button.style().pixelMetric(
            QStyle.PixelMetric.PM_MenuButtonIndicator, option, button
        )
        == 0
    )
    shown: list[str] = []

    def close_popup() -> None:
        popup = QApplication.activePopupWidget()
        assert popup is viewer.add_menu
        try:
            shown.extend(action.text() for action in popup.actions())
        finally:
            popup.close()

    QTimer.singleShot(0, close_popup)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert "Background Offset" in shown


def test_modified_result_places_revert_before_exports_and_delete(case: Case) -> None:
    case.fit()
    case.save_as("Result")
    case.fit(1)
    [entry] = case.session.result_workspace.saved_results
    assert entry.modified_copy is not None
    assert [action.text() for action in case.menu(entry).actions()] == [
        "Rename…",
        "Mark as Best",
        "Revert to Saved",
        "",
        "Export Data…",
        "Export Parameters…",
        "",
        "Delete Result",
    ]


def _boundary_editor(case: Case, side: str) -> QLineEdit:
    view = case.window.dataset_view
    QApplication.processEvents()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    box = view._boundary_labels[side].get_window_extent()
    ratio = view.canvas.device_pixel_ratio
    position = QPoint(
        round((box.x0 + box.width / 2) / ratio),
        round((view.canvas.figure.bbox.height - box.y0 - box.height / 2) / ratio),
    )
    QTest.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=position)
    editor = view._boundary_value_editor
    assert editor is not None and editor.text() == view._boundary_labels[
        side
    ].get_text().removeprefix("◀ ").removesuffix(" ▶")
    return editor


def _set_test_pixel_ratio(
    case: Case, monkeypatch: pytest.MonkeyPatch, dpr: int
) -> None:
    canvas = case.window.dataset_view.canvas
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: float(dpr))
    canvas._update_pixel_ratio()
    assert canvas.device_pixel_ratio == dpr


def _type_boundary(
    case: Case, side: str, value: str, key: Qt.Key = Qt.Key.Key_Return
) -> None:
    editor = _boundary_editor(case, side)
    editor.setText(value)
    QTest.keyClick(editor, key)
    assert case.window.dataset_view._boundary_value_editor is None


def test_typed_boundary_matches_drag_and_undo_redo(case: Case) -> None:
    window = case.window
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    initial = draft.boundary_coordinates
    view = window.dataset_view
    assert view._boundary_labels["left"].get_text() == "-2.00"
    _type_boundary(case, "left", "−0.6")
    typed = draft.boundary_coordinates
    typed_mask = draft.selection.excluded_mask(0).copy()
    assert typed[0].left_energy == 0
    assert typed[1] == initial[1]
    assert view._boundary_labels["left"].get_text() == "0.00"
    window._undo_mask()
    assert draft.boundary_coordinates == initial and not draft.can_undo
    window._redo_mask()
    assert draft.boundary_coordinates == typed
    window._undo_mask()
    axes = view.spectrum_axes
    assert axes is not None
    view.canvas.draw()  # type: ignore[no-untyped-call]
    x, y = axes.get_xaxis_transform().transform((-2, 0.5))
    target, _ = axes.get_xaxis_transform().transform((-0.6, 0.5))
    view._on_spectrum_button_press(
        MouseEvent("button_press_event", view.canvas, x, y, button=MouseButton.LEFT)
    )
    view._on_spectrum_mouse_motion(
        _held_mask_event("motion_notify_event", view, target, y)
    )
    view._on_spectrum_button_release(
        MouseEvent(
            "button_release_event", view.canvas, target, y, button=MouseButton.LEFT
        )
    )
    assert draft.boundary_coordinates == typed
    np.testing.assert_array_equal(draft.selection.excluded_mask(0), typed_mask)
    _type_boundary(case, "left", "-999")
    assert draft.boundary_coordinates == initial
    assert view._boundary_labels["left"].get_text() == "-2.00"
    _type_boundary(case, "right", "0.6")
    assert view._boundary_labels["right"].get_text() == "0.00"
    _type_boundary(case, "right", "999")
    assert draft.boundary_coordinates == initial


def test_invalid_crossing_escape_and_focus_loss_do_not_edit_mask(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    selection = draft.selection
    coordinates = draft.boundary_coordinates
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window,
        "show_message_dialog",
        lambda _parent, title, message: messages.append((title, message)),
    )
    _type_boundary(case, "left", "abc")
    _type_boundary(case, "left", "2.1")
    _type_boundary(case, "right", "-2.1")
    _type_boundary(case, "left", "0", Qt.Key.Key_Escape)
    editor = _boundary_editor(case, "right")
    editor.setText("0")
    window.dataset_view.group_spinbox.setFocus()
    assert window.dataset_view._boundary_value_editor is None
    assert messages == [
        ("Invalid Value", "Enter a number."),
        (
            "Invalid Value",
            "The left boundary must not be greater than the right boundary.",
        ),
        (
            "Invalid Value",
            "The right boundary must not be smaller than the left boundary.",
        ),
    ]
    assert draft.selection is selection and draft.boundary_coordinates == coordinates
    assert not draft.can_undo


@pytest.mark.parametrize("tool", ("boundary", "rectangle", "lasso"))
@pytest.mark.parametrize("lock_y", (False, True))
def test_mask_double_click_resets_without_a_mask_edit(
    case: Case, tool: str, lock_y: bool
) -> None:
    window = case.window
    view = window.dataset_view
    view.set_y_range_locked(lock_y)
    view.reset_view()
    assert view.spectrum_axes is not None
    reset_limits = (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim())
    view._spectrum_x_limits = (-1, 1)
    view._spectrum_y_limits = (1, 4)
    window.enter_mask_task()
    window._set_mask_tool(tool, True)
    draft = window._mask_draft
    axes = view.spectrum_axes
    assert draft is not None and axes is not None
    assert axes.get_xlim() == (-1, 1)  # Entering Mask keeps the zoom.
    before = (draft.boundary_coordinates, draft.can_undo, draft.can_redo)
    selection = draft.selection
    view.canvas.draw()  # type: ignore[no-untyped-call]
    x, y = axes.transData.transform((0, 3))

    def mouse(name: str, *, dx: int = 0, dblclick: bool = False) -> MouseEvent:
        return _held_mask_event(name, view, x + dx, y, dblclick=dblclick)

    view._on_spectrum_button_press(mouse("button_press_event"))
    view._on_spectrum_mouse_motion(mouse("motion_notify_event", dx=1))
    view._on_spectrum_button_release(mouse("button_release_event"))
    assert draft.selection is selection
    view._on_spectrum_button_press(mouse("button_press_event", dblclick=True))
    view._on_spectrum_button_release(mouse("button_release_event"))
    axes = view.spectrum_axes
    assert axes is not None and (axes.get_xlim(), axes.get_ylim()) == reset_limits
    assert view._mask_preview_rectangle is None and view._mask_preview_line is None
    assert draft.selection is selection
    assert (draft.boundary_coordinates, draft.can_undo, draft.can_redo) == before


@pytest.mark.parametrize("label", (False, True))
def test_double_click_on_boundary_handle_or_label_does_not_reset(
    case: Case, label: bool
) -> None:
    window = case.window
    view = window.dataset_view
    view._spectrum_x_limits = (-2.1, 1)
    window.enter_mask_task()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    draft = window._mask_draft
    assert axes is not None and draft is not None
    if label:
        x, y = (
            view._boundary_labels["left"].get_window_extent().get_points().mean(axis=0)
        )
    else:
        x, y = axes.get_xaxis_transform().transform((-2, 0.5))
    for dblclick in (False, True):
        view._on_spectrum_button_press(
            MouseEvent(
                "button_press_event",
                view.canvas,
                x,
                y,
                button=MouseButton.LEFT,
                dblclick=dblclick,
            )
        )
        view._on_spectrum_button_release(
            MouseEvent(
                "button_release_event", view.canvas, x, y, button=MouseButton.LEFT
            )
        )
    assert axes.get_xlim() == (-2.1, 1)
    assert not draft.can_undo and (view._boundary_value_editor is not None) == label


@pytest.mark.parametrize(
    ("side", "limits", "label", "typed"),
    (
        ("left", (-1, 2.1), "◀ -2.00", "-0.6"),
        ("right", (-2.1, 1), "2.00 ▶", "0.6"),
    ),
)
def test_pinned_boundary_label_remains_editable(
    case: Case, side: str, limits: tuple[float, float], label: str, typed: str
) -> None:
    window = case.window
    view = window.dataset_view
    view._spectrum_x_limits = limits
    window.enter_mask_task()
    draft = window._mask_draft
    axes = view.spectrum_axes
    assert draft is not None and axes is not None
    initial = draft.boundary_coordinates
    assert axes.get_xlim() == limits and view._boundary_labels[side].get_text() == label
    _type_boundary(case, side, typed)
    assert view._boundary_labels[side].get_text() == "0.00"
    assert draft.boundary_coordinates[1] == initial[1] and draft.can_undo
    window._undo_mask()
    assert draft.boundary_coordinates == initial and not draft.can_undo
    assert view._boundary_labels[side].get_text() == label
    window._redo_mask()
    assert view._boundary_labels[side].get_text() == "0.00"


@pytest.mark.parametrize("limits", ((3, 4), (-4, -3)))
def test_same_edge_pinned_labels_do_not_overlap_and_reset_restores_them(
    case: Case, limits: tuple[float, float]
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    axes = view.spectrum_axes
    assert axes is not None
    axes.set_xlim(limits)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    left, right = view._boundary_labels.values()
    assert left.xy[0] == right.xy[0] == (0 if limits[0] > 0 else 1)
    assert not left.get_window_extent().overlaps(right.get_window_extent())
    view.reset_view()
    assert view._boundary_labels["left"].get_text() == "-2.00"
    assert view._boundary_labels["right"].get_text() == "2.00"


@pytest.mark.parametrize("dpr", (1, 2))
def test_painted_boundary_boxes_never_intersect_and_edit_the_correct_side(
    case: Case, monkeypatch: pytest.MonkeyPatch, dpr: int
) -> None:
    window = case.window
    view = window.dataset_view
    _set_test_pixel_ratio(case, monkeypatch, dpr)
    view.canvas.setFixedWidth(320)
    window.enter_mask_task()
    axes = view.spectrum_axes
    assert axes is not None
    for limits in (
        (1.99, 4.5),  # Pinned left and a visible right handle, almost coincident.
        (-4.5, -1.99),
        (3.0, 4.0),
        (-4.0, -3.0),
        (-3.0, 3.0),
        (50.0, -45.0),
        (4.5, 1.99),
        (-1.99, -4.5),
    ):
        axes.set_xlim(limits)
        QApplication.processEvents()
        view.canvas.draw()  # type: ignore[no-untyped-call]
        left, right = (
            label.get_bbox_patch() for label in view._boundary_labels.values()
        )
        assert left is not None and right is not None
        assert not left.get_window_extent().overlaps(right.get_window_extent()), limits
        for side in ("left", "right"):
            editor = _boundary_editor(case, side)
            assert editor.text() == ("-2.00" if side == "left" else "2.00")
            QTest.keyClick(editor, Qt.Key.Key_Escape)


@pytest.mark.parametrize("dpr", (1, 2))
def test_boundary_drag_commits_even_below_area_tool_threshold(
    case: Case, monkeypatch: pytest.MonkeyPatch, dpr: int
) -> None:
    window = case.window
    view = window.dataset_view
    _set_test_pixel_ratio(case, monkeypatch, dpr)
    window.enter_mask_task()
    draft = window._mask_draft
    axes = view.spectrum_axes
    assert draft is not None and axes is not None
    view.canvas.draw()  # type: ignore[no-untyped-call]
    # One logical pixel spans 1.5 energy units: enough to snap to the next point.
    half_range = axes.bbox.width / dpr * 0.75
    view._spectrum_x_limits = (-2 - half_range, -2 + half_range)
    axes.set_xlim(view._spectrum_x_limits)
    requests: list[tuple[int, object, float]] = []
    view.mask_boundary_requested.connect(
        lambda group, side, energy: requests.append((group, side, energy))
    )

    def drag(logical_pixels: int) -> None:
        axes = view.spectrum_axes
        assert axes is not None
        view.canvas.draw()  # type: ignore[no-untyped-call]
        x, y = axes.get_xaxis_transform().transform((-2, 0.5))
        view._on_spectrum_button_press(
            MouseEvent("button_press_event", view.canvas, x, y, button=MouseButton.LEFT)
        )
        x += logical_pixels * dpr
        view._on_spectrum_mouse_motion(
            _held_mask_event("motion_notify_event", view, x, y)
        )
        assert view._boundary_handle_positions["left"] == (
            0 if logical_pixels > 0 else -2
        )
        assert draft is not None and draft.boundary_coordinates[0].left_energy == -2
        view._on_spectrum_button_release(
            MouseEvent(
                "button_release_event", view.canvas, x, y, button=MouseButton.LEFT
            )
        )

    drag(1)
    assert requests == [(0, "left", 0)]
    assert draft.boundary_coordinates[0].left_energy == 0 and draft.can_undo
    window._undo_mask()
    assert draft.can_redo and not draft.can_undo
    before = draft.selection
    drag(-1)
    assert requests == [(0, "left", 0)]
    assert draft.selection is before and not draft.can_undo and draft.can_redo
    assert not window._mask_boundary_preview_active
    # Same no-op boundary position after a movement well above the area threshold.
    drag(-12)
    assert requests == [(0, "left", 0)]
    assert draft.selection is before and not draft.can_undo and draft.can_redo
    for tool in ("rectangle", "lasso"):
        _check_area_tool_click_threshold(case, tool)


@pytest.mark.parametrize("snap_back", (False, True))
def test_boundary_release_uses_final_pointer_and_preserves_outside_preview(
    case: Case, snap_back: bool
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    before = draft.selection
    previews: list[float] = []
    requests: list[tuple[int, object, float, float]] = []
    view.mask_boundary_previewed.connect(
        lambda _group, side, _energy: previews.append(
            view._boundary_handle_positions[str(side)]
        )
    )
    view.mask_boundary_requested.connect(
        lambda group, side, energy: requests.append((group, side, energy, previews[-1]))
    )

    def point(name: str, energy: float) -> MouseEvent:
        axes = view.spectrum_axes
        assert axes is not None
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        event = _held_mask_event(name, view, x, y)
        assert event.inaxes is axes and event.xdata is not None
        return event

    def press() -> None:
        view.canvas.draw()  # type: ignore[no-untyped-call]
        view._on_spectrum_button_press(point("button_press_event", -2.0))
        assert view._boundary_drag_side == "left"

    def check_cleared() -> None:
        assert view._mask_press_pixel is None
        assert view._boundary_drag_side is None and view._boundary_drag_start is None
        assert view._boundary_press_x is None and view._boundary_preview_value is None
        assert not window._mask_boundary_preview_active

    view.canvas.draw()  # type: ignore[no-untyped-call]
    press()
    if snap_back:
        view._on_spectrum_mouse_motion(point("motion_notify_event", -0.6))
        assert view._boundary_handle_positions["left"] == 0
        view._on_spectrum_button_release(point("button_release_event", -2.05))
        assert requests == []
        assert previews[-1] == -2.0
        assert draft.selection is before and not draft.can_undo and not draft.can_redo
    else:
        # No motion event between press and release.
        view._on_spectrum_button_release(point("button_release_event", 0))
        assert requests == [(0, "left", 0, 0)]
        assert draft.boundary_coordinates[0].left_energy == 0 and draft.can_undo
        window._undo_mask()
        assert draft.selection is before and not draft.can_undo and draft.can_redo
    check_cleared()

    requests.clear()
    press()
    view._on_spectrum_mouse_motion(point("motion_notify_event", -0.6))
    assert view._boundary_handle_positions["left"] == 0
    outside = MouseEvent(
        "button_release_event", view.canvas, 0, 0, button=MouseButton.LEFT
    )
    assert outside.inaxes is None and outside.xdata is None
    view._on_spectrum_button_release(outside)
    assert requests == [(0, "left", 0, 0)]
    assert draft.boundary_coordinates[0].left_energy == 0 and draft.can_undo
    check_cleared()
    window._undo_mask()
    assert draft.selection is before and not draft.can_undo and draft.can_redo


def _visible_span_extents(axes: Axes) -> list[tuple[float, float]]:
    return [
        (patch.get_x(), patch.get_x() + patch.get_width())
        for patch in axes.patches
        if isinstance(patch, Rectangle)
        and patch.get_visible()
        and patch.get_zorder() == 1
    ]


@pytest.mark.parametrize("scale", ("linear", "log"))
def test_mask_boundary_shading_matches_full_draw_without_remapping(
    case: Case, monkeypatch: pytest.MonkeyPatch, scale: str
) -> None:
    window = case.window
    view = window.dataset_view
    sample = case.sample.dataset
    spectrum = replace(
        sample.spectra[0], intensity=np.array([1.0, -1.0, 3.0, 2.0, 1.0])
    )
    dataset = replace(sample, spectra=(spectrum, *sample.spectra[1:]))
    state = window.workspace.add_dataset(case.project, dataset)
    assert window.open_dataset(case.project, state)
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    assert draft.exclude_points(0, [False, False, False, False, True])
    window._refresh_mask_preview()
    assert view.set_y_scale(scale)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    assert axes is not None
    before = draft.selection
    original = _visible_span_extents(axes)
    assert original == [(2.0, 2.0)]
    points = tuple(axes.collections)
    draw = Mock(wraps=view._draw)
    clear = Mock(wraps=view.canvas.figure.clear)
    monkeypatch.setattr(view, "_draw", draw)
    monkeypatch.setattr(view.canvas.figure, "clear", clear)
    reference = ReducedDatasetView()
    reference.open_dataset(dataset, y_scale=scale)
    reference.set_mask_inspection_mode(True)

    def pointer(name: str, energy: float) -> MouseEvent:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        return _held_mask_event(name, view, x, y)

    view._on_spectrum_button_press(pointer("button_press_event", -2.0))
    mapping = view.canvas.gesture._press
    assert mapping is not None
    for energy in (-1.2, 0.2, -0.6):
        event = pointer("motion_notify_event", energy)
        assert event.xdata is not None
        preview, _ = draft.preview_auto_boundary(
            0, side=BoundarySide.LEFT, energy=event.xdata
        )
        reference.set_selection(preview)
        ref_axes = reference.spectrum_axes
        assert ref_axes is not None
        view._on_spectrum_mouse_motion(event)
        assert _visible_span_extents(axes) == _visible_span_extents(ref_axes)
        view.canvas.draw()  # type: ignore[no-untyped-call]
        assert mapping[0] is axes and mapping[1].matches(
            view.canvas.gesture._mapping(axes)
        )
        assert view._boundary_drag_side == "left" and view.spectrum_axes is axes
        assert tuple(axes.collections) == points and view.selection is before
    assert _visible_span_extents(axes) == [
        (-2.0, -2.0 if scale == "log" else -1.0),
        (2.0, 2.0),
    ]
    draw.assert_not_called()
    clear.assert_not_called()
    QTest.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert _visible_span_extents(axes) == original and draft.selection is before

    view._on_spectrum_button_press(pointer("button_press_event", -2.0))
    view._on_spectrum_mouse_motion(pointer("motion_notify_event", -0.6))
    shown = _visible_span_extents(axes)
    view._on_spectrum_button_release(pointer("button_release_event", -0.55))
    assert view.spectrum_axes is not None
    assert _visible_span_extents(view.spectrum_axes) == shown
    draw.assert_called_once()
    clear.assert_called_once()
    assert draft.can_undo
    window._undo_mask()
    assert draft.selection is before and view.spectrum_axes is not None
    assert _visible_span_extents(view.spectrum_axes) == original
    reference.close()


def test_mask_boundary_drag_only_moves_artists_until_one_commit(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    view = window.dataset_view
    case.fit()
    window.enter_mask_task()
    draft = window._mask_draft
    axes, residual, overview = (
        view.spectrum_axes,
        view.residual_axes,
        view.overview_axes,
    )
    assert draft is not None and axes is not None
    assert residual is not None and overview is not None
    view.canvas.draw()  # type: ignore[no-untyped-call]
    geometry = axes.get_position().bounds
    selection = draft.selection
    assert not np.any(selection.excluded_mask(0))
    gray = tuple(item for item in axes.collections if isinstance(item, PathCollection))
    draw = Mock(wraps=view._draw)
    spectrum_clear = Mock(wraps=view.canvas.figure.clear)
    overview_clear = Mock(wraps=view.overview_canvas.figure.clear)
    publish = Mock(wraps=view.set_selection)
    monkeypatch.setattr(view, "_draw", draw)
    monkeypatch.setattr(view.canvas.figure, "clear", spectrum_clear)
    monkeypatch.setattr(view.overview_canvas.figure, "clear", overview_clear)
    monkeypatch.setattr(view, "set_selection", publish)

    def pointer(name: str, energy: float) -> MouseEvent:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        return _held_mask_event(name, view, x, y)

    view._on_spectrum_button_press(pointer("button_press_event", -2.0))
    assert window._mask_boundary_preview_active
    assert not window.save_mask_task()
    for energy in (-1.2, 0.2, -0.6):
        event = pointer("motion_notify_event", energy)
        assert event.xdata is not None
        _, snapped = draft.preview_auto_boundary(
            0, side=BoundarySide.LEFT, energy=event.xdata
        )
        view._on_spectrum_mouse_motion(event)
        assert (view.spectrum_axes, view.residual_axes, view.overview_axes) == (
            axes,
            residual,
            overview,
        )
        assert view.selection is draft.selection is selection and not draft.can_undo
        assert (
            tuple(item for item in axes.collections if isinstance(item, PathCollection))
            == gray
        )
        coordinate = snapped[0].left_energy
        np.testing.assert_array_equal(
            view._boundary_handle_artists["left"].get_xdata(), [coordinate, coordinate]
        )
        assert view._boundary_labels["left"].get_text() == f"{coordinate:.2f}"
        view.canvas.draw()  # type: ignore[no-untyped-call]
        assert axes.get_position().bounds == pytest.approx(geometry)
    for call in (draw, spectrum_clear, overview_clear, publish):
        call.assert_not_called()

    view._on_spectrum_button_release(pointer("button_release_event", -0.55))
    assert not window._mask_boundary_preview_active
    assert draft.boundary_coordinates[0].left_energy == 0.0
    assert view.selection is draft.selection and draft.can_undo
    for call in (draw, spectrum_clear, overview_clear, publish):
        call.assert_called_once()
    rebuilt = view.spectrum_axes
    assert rebuilt is not None and rebuilt is not axes
    gray_points = [
        item.get_offsets()
        for item in rebuilt.collections
        if isinstance(item, PathCollection)
    ]
    assert len(gray_points) == 1
    np.testing.assert_array_equal(gray_points[0][:, 0], [-2.0, -1.0])
    window._undo_mask()
    assert draft.selection is selection and not draft.can_undo and draft.can_redo


@pytest.mark.parametrize("interruption", ("none", "wheel", "resize"))
def test_mask_boundary_qt_release_before_repaint_uses_the_visible_geometry(
    case: Case,
    interruption: str,
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    QApplication.processEvents()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    draft = window._mask_draft
    assert axes is not None and draft is not None
    ratio = view.canvas.device_pixel_ratio
    assert ratio == view.canvas.devicePixelRatioF()
    repaints: list[object] = []
    view.canvas.mpl_connect("draw_event", repaints.append)
    before = draft.selection

    def position(energy: float) -> QPointF:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        return QPointF(x / ratio, (view.canvas.figure.bbox.height - y) / ratio)

    def send(
        kind: QEvent.Type, pos: QPointF, button: Qt.MouseButton, held: Qt.MouseButton
    ) -> None:
        QApplication.sendEvent(
            view.canvas,
            QMouseEvent(
                kind,
                pos,
                view.canvas.mapToGlobal(pos),
                button,
                held,
                Qt.KeyboardModifier.NoModifier,
            ),
        )

    left = Qt.MouseButton.LeftButton
    none = Qt.MouseButton.NoButton
    # Compute the Qt positions against the painted axes before any event changes it.
    start, motion, release = (position(energy) for energy in (-2.0, -0.15, -0.05))
    send(QEvent.Type.MouseButtonPress, start, left, left)
    send(QEvent.Type.MouseMove, motion, none, left)
    assert view._boundary_handle_positions["left"] == 0.0
    assert view._boundary_labels["left"].get_text() == "0.00"
    if interruption == "wheel":
        limits = axes.get_xlim(), axes.get_ylim()
        QApplication.sendEvent(
            view.canvas,
            QWheelEvent(
                motion,
                view.canvas.mapToGlobal(motion),
                QPoint(),
                QPoint(0, 120),
                left,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.ScrollUpdate,
                False,
            ),
        )
        assert (axes.get_xlim(), axes.get_ylim()) == limits
        assert view._boundary_drag_side == "left"
    elif interruption == "resize":
        assert _visible_span_extents(axes) == [(-2.0, -1.0)]
        size = view.canvas.size()
        view.canvas.resize(size.width() + 80, size.height())
        assert view.canvas.size() != size
    send(QEvent.Type.MouseButtonRelease, release, left, none)
    assert not repaints
    if interruption == "resize":
        assert not _visible_span_extents(axes)
        assert view._boundary_handle_positions["left"] == -2.0
        assert view._boundary_labels["left"].get_text() == "-2.00"
        assert draft.selection is before and not draft.can_undo and not draft.can_redo
        assert not view.canvas.gesture.active
        assert not window._mask_boundary_preview_active
        return
    assert draft.boundary_coordinates[0].left_energy == 0.0 and draft.can_undo
    window._undo_mask()
    assert draft.selection is before and not draft.can_undo and draft.can_redo


def test_mask_boundary_return_to_press_pixel_after_motion_is_not_a_click(
    case: Case,
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    QApplication.processEvents()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    draft = window._mask_draft
    assert axes is not None and draft is not None
    before = draft.selection
    ratio = view.canvas.device_pixel_ratio

    def send(kind: QEvent.Type, energy: float) -> None:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        pos = QPointF(x / ratio, (view.canvas.figure.bbox.height - y) / ratio)
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        QApplication.sendEvent(
            view.canvas,
            QMouseEvent(
                kind,
                pos,
                view.canvas.mapToGlobal(pos),
                none if kind == QEvent.Type.MouseMove else left,
                none if kind == QEvent.Type.MouseButtonRelease else left,
                Qt.KeyboardModifier.NoModifier,
            ),
        )

    send(QEvent.Type.MouseButtonPress, -1.99)
    assert view._boundary_drag_side == "left"
    send(QEvent.Type.MouseButtonRelease, -1.99)
    assert view._boundary_handle_positions["left"] == -2.0
    assert draft.selection is before and not draft.can_undo

    send(QEvent.Type.MouseButtonPress, -1.99)
    send(QEvent.Type.MouseMove, -0.6)
    assert view._boundary_handle_positions["left"] == 0.0
    send(QEvent.Type.MouseMove, -1.99)
    assert view._boundary_handle_positions["left"] == -1.0
    send(QEvent.Type.MouseButtonRelease, -1.99)
    assert draft.boundary_coordinates[0].left_energy == -1.0 and draft.can_undo
    window._undo_mask()
    assert draft.selection is before and not draft.can_undo and draft.can_redo


@pytest.mark.parametrize(
    ("tool", "change", "next_event"),
    (
        ("boundary", "xlim", "motion_notify_event"),
        ("boundary", "ylim", "button_release_event"),
        ("boundary", "bbox", "button_release_event"),
        ("boundary", "dpr", "button_release_event"),
        ("rectangle", "resize", "button_release_event"),
        ("rectangle", "xlim", "motion_notify_event"),
        ("rectangle", "reset", "button_release_event"),
        ("rectangle", "overview", "button_release_event"),
        ("rectangle", "fit-display", "button_release_event"),
        ("lasso", "resize", "motion_notify_event"),
        ("lasso", "ylim", "button_release_event"),
        ("lasso", "appearance", "button_release_event"),
        ("lasso", "scale", "button_release_event"),
        ("lasso", "group", "button_release_event"),
    ),
)
def test_mask_gesture_cancels_on_mapping_change(
    case: Case, monkeypatch: pytest.MonkeyPatch, tool: str, change: str, next_event: str
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    window._set_mask_tool(tool, True)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    draft = window._mask_draft
    assert draft is not None
    before = draft.selection
    requests = Mock()
    view.mask_boundary_requested.connect(requests)
    view.mask_rectangle_requested.connect(requests)
    view.mask_lasso_requested.connect(requests)
    original_appearance = window._appearance_controller.appearance

    def event(name: str, energy: float, height: float) -> MouseEvent:
        axes = view.spectrum_axes
        assert axes is not None
        x, y = axes.get_xaxis_transform().transform((energy, height))
        return _held_mask_event(name, view, x, y)

    view._on_spectrum_button_press(
        event("button_press_event", -2.0 if tool == "boundary" else -1.5, 0.25)
    )
    view._on_spectrum_mouse_motion(event("motion_notify_event", -0.6, 0.5))
    view._on_spectrum_mouse_motion(event("motion_notify_event", -0.1, 0.65))
    axes = view.spectrum_axes
    assert axes is not None
    if tool == "boundary":
        assert view._boundary_handle_positions["left"] == 0.0
    else:
        assert (
            view._mask_preview_rectangle is not None
            or view._mask_preview_line is not None
        )

    if change == "xlim":
        axes.set_xlim(-2.1, 2.4)
    elif change == "ylim":
        axes.set_ylim(0.5, 4.0)
    elif change == "bbox":
        axes.set_position((0.2, 0.2, 0.7, 0.7))
    elif change == "dpr":
        ratio = view.canvas.devicePixelRatioF()
        monkeypatch.setattr(view.canvas, "devicePixelRatioF", lambda: ratio + 1)
    elif change == "resize":
        view.canvas.resize(view.canvas.width() + 80, view.canvas.height())
    elif change == "reset":
        view.reset_view()
    elif change == "overview":
        view.set_overview_visible(not view.overview_visible)
    elif change == "fit-display":
        view.set_manual_display_state(None, None)
    elif change == "appearance":
        controller = window._appearance_controller
        controller.set_appearance(
            Appearance.DARK
            if controller.appearance != Appearance.DARK
            else Appearance.LIGHT
        )
    elif change == "scale":
        view.set_y_scale("log")
    else:
        view.set_current_group(1)

    pointer = event(next_event, 0.7, 0.8)
    if next_event == "motion_notify_event":
        view._on_spectrum_mouse_motion(pointer)
    else:
        view._on_spectrum_button_release(pointer)
    assert view._boundary_drag_side is None and not window._mask_boundary_preview_active
    assert view._mask_preview_rectangle is None and view._mask_preview_line is None
    assert view._boundary_labels["left"].get_text() == "-2.00"
    view._on_spectrum_button_release(event("button_release_event", 0.7, 0.8))
    requests.assert_not_called()
    assert draft.selection is before and not draft.can_undo and not draft.can_redo
    assert not view.canvas.gesture.active and view._mask_press_pixel is None
    if change == "appearance":
        window._appearance_controller.set_appearance(original_appearance)


@pytest.mark.parametrize("tool", ("rectangle", "lasso"))
def test_mask_area_drag_ignores_wheel(case: Case, tool: str) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    window._set_mask_tool(tool, True)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    assert axes is not None
    limits = axes.get_xlim(), axes.get_ylim()
    x, y = axes.transAxes.transform((0.25, 0.25))
    view._on_spectrum_button_press(
        MouseEvent("button_press_event", view.canvas, x, y, button=MouseButton.LEFT)
    )
    view._on_scroll(MouseEvent("scroll_event", view.canvas, x, y, button="up"))
    assert (axes.get_xlim(), axes.get_ylim()) == limits
    assert (
        view._mask_preview_rectangle is not None or view._mask_preview_line is not None
    )
    view._cancel_mask_gesture()
    view._on_scroll(MouseEvent("scroll_event", view.canvas, x, y, button="up"))
    assert (axes.get_xlim(), axes.get_ylim()) != limits


@pytest.mark.parametrize("valid_preview", (True, False))
def test_mask_boundary_rejected_release_keeps_last_shown_value(
    case: Case, monkeypatch: pytest.MonkeyPatch, valid_preview: bool
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    setup = window._mask_draft
    assert setup is not None
    assert setup.set_auto_boundary(0, side=BoundarySide.RIGHT, energy=1.0)
    window._refresh_mask_preview()
    assert window.save_mask_task()
    draft = window._mask_draft
    assert draft is not None and not draft.can_undo and not draft.can_redo
    before = draft.selection
    assert draft.boundary_coordinates[0].right_energy == 1.0
    axes = view.spectrum_axes
    assert axes is not None
    # Explicit user zoom keeps the rejected release inside the canvas. Mask
    # handles no longer enlarge the measured-data extent for this gesture test.
    axes.set_xlim(-2.2, 2.2)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    draw = Mock(wraps=view._draw)
    monkeypatch.setattr(view, "_draw", draw)
    requests = Mock()
    view.mask_boundary_requested.connect(requests)

    def pointer(name: str, energy: float) -> MouseEvent:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        event = _held_mask_event(name, view, x, y)
        assert event.inaxes is axes and event.xdata is not None
        return event

    view._on_spectrum_button_press(pointer("button_press_event", -2.0))
    assert view._boundary_drag_side == "left"
    if valid_preview:
        view._on_spectrum_mouse_motion(pointer("motion_notify_event", -0.6))
    spans = _visible_span_extents(axes)
    shown = 0.0 if valid_preview else -2.0
    paint = Mock(wraps=view.canvas.draw_idle)
    with monkeypatch.context() as patch:
        patch.setattr(view.canvas, "draw_idle", paint)
        view._on_spectrum_mouse_motion(pointer("motion_notify_event", 1.8))
        paint.assert_not_called()
    assert _visible_span_extents(axes) == spans
    assert view._boundary_labels["left"].get_text() == f"{shown:.2f}"
    np.testing.assert_array_equal(
        view._boundary_handle_artists["left"].get_xdata(), [shown, shown]
    )
    assert draft.selection is before and not draft.can_undo
    draw.assert_not_called()

    view._on_spectrum_button_release(pointer("button_release_event", 1.8))
    assert not window._mask_boundary_preview_active
    assert view._boundary_drag_side is None
    assert draft.boundary_coordinates[0].left_energy == shown
    assert view._boundary_labels["left"].get_text() == f"{shown:.2f}"
    if valid_preview:
        assert view.spectrum_axes is not None
        assert _visible_span_extents(view.spectrum_axes) == spans
        requests.assert_called_once_with(0, "left", 0.0)
        draw.assert_called_once()
        assert draft.can_undo
        window._undo_mask()
        assert draft.boundary_coordinates[0].left_energy == -2.0
        assert view._boundary_labels["left"].get_text() == "-2.00"
        assert draft.selection is before and not draft.can_undo and draft.can_redo
    else:
        requests.assert_not_called()
        draw.assert_not_called()
        assert draft.selection is before and not draft.can_undo and not draft.can_redo


@pytest.mark.parametrize(
    "finish", ("no-op", "escape", "group", "redraw", "leave", "dataset")
)
def test_mask_boundary_drag_discards_without_edit(case: Case, finish: str) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    draft = window._mask_draft
    assert draft is not None
    before = draft.selection, draft.boundary_coordinates, draft.can_undo, draft.can_redo
    view.canvas.draw()  # type: ignore[no-untyped-call]
    axes = view.spectrum_axes
    assert axes is not None
    original_spans = _visible_span_extents(axes)

    def pointer(name: str, energy: float) -> MouseEvent:
        x, y = axes.get_xaxis_transform().transform((energy, 0.5))
        return _held_mask_event(name, view, x, y)

    view._on_spectrum_button_press(pointer("button_press_event", -2.0))
    view._on_spectrum_mouse_motion(pointer("motion_notify_event", -0.6))
    assert view.spectrum_axes is axes and view.selection is before[0]
    assert view._boundary_labels["left"].get_text() == "0.00"
    assert _visible_span_extents(axes) == [(-2.0, -1.0)]
    requests = Mock()
    view.mask_boundary_requested.connect(requests)
    if finish == "no-op":
        view._on_spectrum_button_release(pointer("button_release_event", -2.05))
    elif finish == "escape":
        QTest.keyClick(view.canvas, Qt.Key.Key_Escape)
    elif finish == "group":
        view.set_current_group(1)
        assert view.current_group_index == 1
    elif finish == "redraw":
        view.reset_view()
        assert view.spectrum_axes is not axes
    elif finish == "leave":
        assert window.close_mask_task("discard")
    else:
        assert window.open_dataset(case.project, case.resolution)
    assert not window._mask_boundary_preview_active
    assert view._boundary_drag_side is None
    assert view.spectrum_axes is not None
    assert _visible_span_extents(view.spectrum_axes) == original_spans
    if finish not in {"leave", "dataset"}:
        assert view._boundary_labels["left"].get_text() == "-2.00"
        np.testing.assert_array_equal(
            view._boundary_handle_artists["left"].get_xdata(), [-2.0, -2.0]
        )
    if finish in {"no-op", "escape"}:
        assert view.spectrum_axes is axes
    # A release after a cancellation cannot commit the old gesture.
    if view.spectrum_axes is axes:
        view._on_spectrum_button_release(pointer("button_release_event", 0.0))
    requests.assert_not_called()
    assert (
        draft.selection,
        draft.boundary_coordinates,
        draft.can_undo,
        draft.can_redo,
    ) == before


_LEFT = Qt.MouseButton.LeftButton
_NONE = Qt.MouseButton.NoButton


def _send_mask_mouse(
    view: ReducedDatasetView,
    kind: QEvent.Type,
    point: tuple[float, float],
    button: Qt.MouseButton,
    held: Qt.MouseButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    axes = view.spectrum_axes
    assert axes is not None
    ratio = view.canvas.device_pixel_ratio
    x, y = axes.get_xaxis_transform().transform(point)
    pos = QPointF(x / ratio, (view.canvas.figure.bbox.height - y) / ratio)
    QApplication.sendEvent(
        view.canvas,
        QMouseEvent(kind, pos, view.canvas.mapToGlobal(pos), button, held, modifiers),
    )


@pytest.mark.parametrize("tool", ("boundary", "rectangle", "lasso"))
@pytest.mark.parametrize(
    "secondary", (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton)
)
def test_mask_drag_ignores_non_owner_button(
    case: Case, tool: str, secondary: Qt.MouseButton
) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    window._set_mask_tool(tool, True)
    QApplication.processEvents()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    draft = window._mask_draft
    assert draft is not None
    before = draft.selection
    signals = Mock()
    for signal in (
        view.mask_boundary_requested,
        view.mask_rectangle_requested,
        view.mask_lasso_requested,
    ):
        signal.connect(signals)
    start = (-2.0, 0.5) if tool == "boundary" else (-1.8, 0.1)
    end = (-0.6, 0.5) if tool == "boundary" else (1.8, 0.9)
    _send_mask_mouse(view, QEvent.Type.MouseButtonPress, start, _LEFT, _LEFT)
    _send_mask_mouse(view, QEvent.Type.MouseMove, (end[0], start[1]), _NONE, _LEFT)
    _send_mask_mouse(view, QEvent.Type.MouseMove, end, _NONE, _LEFT)
    _send_mask_mouse(
        view, QEvent.Type.MouseButtonPress, end, secondary, _LEFT | secondary
    )
    _send_mask_mouse(
        view, QEvent.Type.MouseButtonDblClick, end, secondary, _LEFT | secondary
    )
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, end, secondary, _LEFT)
    signals.assert_not_called()
    assert draft.selection is before and not draft.can_undo
    assert view.canvas.gesture.active
    release = (-1.8, 0.9) if tool == "lasso" else end
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, release, _LEFT, _NONE)
    signals.assert_called_once()
    assert draft.can_undo
    assert not view.canvas.gesture.active
    assert not window._mask_boundary_preview_active
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, release, _LEFT, _NONE)
    signals.assert_called_once()
    window._undo_mask()
    assert draft.selection is before and not draft.can_undo


def _start_mask_boundary_gesture(case: Case) -> None:
    view = case.window.dataset_view
    case.window.enter_mask_task()
    QApplication.processEvents()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    _send_mask_mouse(view, QEvent.Type.MouseButtonPress, (-2.0, 0.5), _LEFT, _LEFT)
    _send_mask_mouse(view, QEvent.Type.MouseMove, (-0.6, 0.5), _NONE, _LEFT)
    assert case.window._mask_boundary_preview_active
    assert _visible_span_extents(view.spectrum_axes) == [(-2.0, -1.0)]  # type: ignore[arg-type]


def test_mask_drag_blocks_all_spectrum_menu_routes(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = case.window.dataset_view
    _start_mask_boundary_gesture(case)
    menu = Mock()
    monkeypatch.setattr(view, "_build_spectrum_context_menu", lambda: menu)
    point = QPoint(50, 50)
    for reason in (QContextMenuEvent.Reason.Mouse, QContextMenuEvent.Reason.Keyboard):
        QApplication.sendEvent(
            view.canvas,
            QContextMenuEvent(reason, point, view.canvas.mapToGlobal(point)),
        )
    view.canvas.customContextMenuRequested.emit(point)
    menu.exec.assert_not_called()
    assert case.window._mask_boundary_preview_active
    QTest.keyClick(view.canvas, Qt.Key.Key_Escape)
    QApplication.sendEvent(
        view.canvas,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, point, view.canvas.mapToGlobal(point)
        ),
    )
    menu.exec.assert_called_once()


def test_mask_drag_ignores_mac_control_click(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ezqens.gui.scientific_canvas as scientific_canvas

    monkeypatch.setattr(scientific_canvas, "platform", "darwin")
    _start_mask_boundary_gesture(case)
    view = case.window.dataset_view
    control = Qt.KeyboardModifier.MetaModifier
    _send_mask_mouse(
        view, QEvent.Type.MouseButtonPress, (-0.6, 0.5), _LEFT, _LEFT, control
    )
    _send_mask_mouse(
        view, QEvent.Type.MouseButtonRelease, (-0.6, 0.5), _LEFT, _LEFT, control
    )
    draft = case.window._mask_draft
    assert draft is not None and not draft.can_undo
    assert case.window._mask_boundary_preview_active
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, (-0.6, 0.5), _LEFT, _NONE)
    assert draft.can_undo and not case.window._mask_boundary_preview_active


@pytest.mark.parametrize(
    "loss",
    (
        "ungrab",
        "deactivate",
        "blocked",
        "modal-block",
        "menubar",
        "hide",
        "close",
        "missed-release",
        "stale-press",
    ),
)
def test_mask_lost_gesture_cancels_before_late_release(case: Case, loss: str) -> None:
    window = case.window
    view = window.dataset_view
    _start_mask_boundary_gesture(case)
    draft = window._mask_draft
    assert draft is not None
    before = draft.selection
    requests = Mock()
    view.mask_boundary_requested.connect(requests)
    if loss == "ungrab":
        QApplication.sendEvent(view.canvas, QEvent(QEvent.Type.UngrabMouse))
    elif loss == "deactivate":
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
    elif loss == "blocked":
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowBlocked))
    elif loss == "modal-block":
        dialog = QDialog(window)
        dialog.setModal(True)
        dialog.show()
        QApplication.processEvents()
        dialog.close()
    elif loss == "menubar":
        file_menu = window.menuBar().actions()[0].menu()
        assert isinstance(file_menu, QMenu)
        file_menu.aboutToShow.emit()
    elif loss == "hide":
        view.canvas.hide()
    elif loss == "close":
        view.canvas.close()
    elif loss == "missed-release":
        _send_mask_mouse(view, QEvent.Type.MouseMove, (-0.1, 0.5), _NONE, _NONE)
    else:
        _send_mask_mouse(view, QEvent.Type.MouseButtonPress, (-2.0, 0.5), _LEFT, _LEFT)
        assert view.canvas.gesture.active
        assert view._boundary_handle_positions["left"] == -2.0
        _send_mask_mouse(
            view, QEvent.Type.MouseButtonRelease, (-2.0, 0.5), _LEFT, _NONE
        )
    assert not window._mask_boundary_preview_active
    assert view._boundary_handle_positions["left"] == -2.0
    assert view.spectrum_axes is not None and not _visible_span_extents(
        view.spectrum_axes
    )
    assert not view.canvas.gesture.active
    assert view.canvas.cursor().shape() == Qt.CursorShape.ArrowCursor
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, (-0.6, 0.5), _LEFT, _NONE)
    requests.assert_not_called()
    assert draft.selection is before and not draft.can_undo


def test_mask_press_does_not_finish_pending_manual_edit(case: Case) -> None:
    window = case.window
    view = window.dataset_view
    case.fit()
    window.enter_mask_task()
    edit = next(iter(window.manual_fit_editor.parameter_controls.values())).current
    edit.setFocus()
    edit.selectAll()
    QTest.keyClicks(edit, "2.75")
    finished = Mock()
    edit.editingFinished.connect(finished)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    assert edit.hasFocus()
    _send_mask_mouse(view, QEvent.Type.MouseButtonPress, (-2.0, 0.5), _LEFT, _LEFT)
    assert edit.hasFocus() and edit.text() == "2.75"
    finished.assert_not_called()
    _send_mask_mouse(view, QEvent.Type.MouseMove, (-0.15, 0.5), _NONE, _LEFT)
    assert view._boundary_handle_positions["left"] == 0.0
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, (-0.05, 0.5), _LEFT, _NONE)
    draft = window._mask_draft
    assert draft is not None and draft.boundary_coordinates[0].left_energy == 0.0


@pytest.mark.parametrize("change", ("rebuild", "limits"))
def test_mask_press_ignores_unpainted_mapping(case: Case, change: str) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    if change == "rebuild":
        view.reset_view()
    else:
        axes = view.spectrum_axes
        assert axes is not None
        axes.set_xlim(-2.4, 2.4)
    _send_mask_mouse(view, QEvent.Type.MouseButtonPress, (-2.0, 0.5), _LEFT, _LEFT)
    assert not view.canvas.gesture.active
    assert not window._mask_boundary_preview_active
    view.canvas.draw()  # type: ignore[no-untyped-call]
    _send_mask_mouse(view, QEvent.Type.MouseButtonPress, (-2.0, 0.5), _LEFT, _LEFT)
    assert window._mask_boundary_preview_active


@pytest.mark.parametrize("failure", ("motion", "preview", "release-preview"))
def test_mask_preview_exception_cleans_up_and_propagates(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    qt_slot_errors: list[BaseException],
    failure: str,
) -> None:
    _start_mask_boundary_gesture(case)
    window = case.window
    view = window.dataset_view
    draft = window._mask_draft
    assert draft is not None
    error = RuntimeError("preview failed")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    if failure == "motion":
        monkeypatch.setattr(view, "_move_boundary_preview", fail)
        axes = view.spectrum_axes
        assert axes is not None
        x, y = axes.transAxes.transform((0.5, 0.5))
        with pytest.raises(RuntimeError) as raised:
            view._on_spectrum_mouse_motion(
                _held_mask_event("motion_notify_event", view, x, y)
            )
        assert raised.value is error
    else:
        monkeypatch.setattr(type(draft), "preview_auto_boundary", fail)
        if failure == "release-preview":
            _send_mask_mouse(
                view, QEvent.Type.MouseButtonRelease, (-0.1, 0.5), _LEFT, _NONE
            )
        else:
            _send_mask_mouse(view, QEvent.Type.MouseMove, (-0.1, 0.5), _NONE, _LEFT)
        assert qt_slot_errors == [error]
        qt_slot_errors.clear()
    assert not window._mask_boundary_preview_active and not view.canvas.gesture.active
    assert view._boundary_handle_positions["left"] == -2.0
    _send_mask_mouse(view, QEvent.Type.MouseButtonRelease, (-0.6, 0.5), _LEFT, _NONE)
    assert not draft.can_undo


def test_mask_gesture_destroyed_view_has_no_fitting_guard(case: Case) -> None:
    _start_mask_boundary_gesture(case)
    window = case.window
    view = window.dataset_view
    delete(view)
    assert not window._mask_boundary_preview_active


def test_mask_drag_leaves_unrelated_keys_and_focus_alone(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: list[int] = []

    class KeySink(QLineEdit):
        def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
            keys.append(event.key())

    window = case.window
    edit = KeySink(window)
    edit.show()
    edit.setFocus()
    app = QApplication.instance()
    assert app is not None
    install = Mock(wraps=app.installEventFilter)
    monkeypatch.setattr(app, "installEventFilter", install)
    _start_mask_boundary_gesture(case)
    assert edit.hasFocus()
    install.assert_not_called()
    QTest.keyClick(edit, Qt.Key.Key_Menu)
    QTest.keyClick(edit, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    assert Qt.Key.Key_Menu in keys and Qt.Key.Key_F10 in keys
    assert window._mask_boundary_preview_active
    QTest.keyClick(edit, Qt.Key.Key_Escape)
    assert not window._mask_boundary_preview_active
    assert edit.hasFocus()
    edit.close()


def _check_area_tool_click_threshold(case: Case, tool: str) -> None:
    window = case.window
    view = window.dataset_view
    window._set_mask_tool(tool, True)
    draft = window._mask_draft
    axes = view.spectrum_axes
    assert draft is not None and axes is not None
    view.canvas.draw()  # type: ignore[no-untyped-call]
    before = draft.selection
    x, y = axes.transAxes.transform((0.48, 0.48))
    requests: list[object] = []
    view.mask_rectangle_requested.connect(lambda *args: requests.append(args))
    view.mask_lasso_requested.connect(lambda *args: requests.append(args))
    view._on_spectrum_button_press(
        MouseEvent("button_press_event", view.canvas, x, y, button=MouseButton.LEFT)
    )
    view._on_spectrum_mouse_motion(
        _held_mask_event("motion_notify_event", view, x + 1, y)
    )
    view._on_spectrum_mouse_motion(
        _held_mask_event("motion_notify_event", view, x + 1, y + 1)
    )
    view._on_spectrum_button_release(
        MouseEvent(
            "button_release_event", view.canvas, x, y + 1, button=MouseButton.LEFT
        )
    )
    assert requests == []
    assert draft.selection is before and not draft.can_undo
    assert view._mask_preview_rectangle is None and view._mask_preview_line is None


def test_boundary_editor_closes_without_submitting_when_view_changes(
    case: Case,
) -> None:
    for change in (
        "scroll-y",
        "reset",
        "xlim",
        "resize",
        "group",
        "redraw",
        "leave",
        "dataset",
    ):
        _check_boundary_editor_closes(case, change)


def _check_boundary_editor_closes(case: Case, change: str) -> None:
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    draft = window._mask_draft
    axes = view.spectrum_axes
    assert draft is not None and axes is not None
    selection, coordinates = draft.selection, draft.boundary_coordinates
    editor = _boundary_editor(case, "left")
    editor.setText("0")
    requests: list[object] = []

    def record(*args: object) -> None:
        requests.append(args)

    view.mask_boundary_value_requested.connect(record)
    if change == "scroll-y":
        x, y = axes.transAxes.transform((-0.02, 0.5))
        x_limits, y_limits = axes.get_xlim(), axes.get_ylim()
        view._zoom_spectrum(MouseEvent("scroll_event", view.canvas, x, y, button="up"))
        assert axes.get_xlim() == x_limits and axes.get_ylim() != y_limits
    elif change == "reset":
        _action(view._build_spectrum_context_menu(), "Reset View").trigger()
    elif change == "xlim":
        axes.set_xlim(-1, 2)
    elif change == "resize":
        view.canvas.resize(view.canvas.width() + 24, view.canvas.height())
    elif change == "group":
        view.set_current_group(1)
    elif change == "redraw":
        view.set_selection(view.selection)
    elif change == "leave":
        assert window.close_mask_task("discard")
    elif change == "dataset":
        assert window.open_dataset(case.project, case.resolution)
    view.mask_boundary_value_requested.disconnect(record)
    assert view._boundary_value_editor is None, change
    assert not requests and not draft.can_undo and not draft.can_redo
    assert draft.selection is selection and draft.boundary_coordinates == coordinates


def test_mask_keeps_scroll_zoom_and_updates_labels_on_scroll_and_group_change(
    case: Case,
) -> None:
    window = case.window
    view = window.dataset_view

    def scroll(direction: Literal["up", "down"]) -> None:
        axes = view.spectrum_axes
        assert axes is not None
        x, y = axes.transAxes.transform((0.5, 0.5))
        view._zoom_spectrum(
            MouseEvent("scroll_event", view.canvas, x, y, button=direction)
        )

    for _ in range(4):
        scroll("up")
    assert view.spectrum_axes is not None
    limits = view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()
    window.enter_mask_task()
    assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == limits
    assert view._boundary_labels["left"].get_text().startswith("◀ ")
    view.set_current_group(1)
    assert view._boundary_labels["right"].get_text().endswith(" ▶")
    for _ in range(6):
        scroll("down")
    assert view._boundary_labels["left"].get_text() == "-2.00"
    assert view._boundary_labels["right"].get_text() == "2.00"
