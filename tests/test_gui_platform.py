"""Platform shortcuts, roles, save panels, and display scaling."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QPushButton,
)
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_project_files import _dirty_mask

import ezqens.gui.dialogs as dialogs
import ezqens.gui.export_gui as exports
import ezqens.gui.main_window as gui
from ezqens.gui.dialogs import confirm_dialog, show_message_dialog
from ezqens.gui.export_gui import (
    ExportFile,
    ExportTarget,
    choose_destinations,
    save_figure,
)
from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.scientific_canvas import ScientificCanvas
from ezqens.gui.theme import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    DesignTokens,
    application_stylesheet,
)


def test_mask_history_shortcuts_preserve_text_undo(case: Case) -> None:
    window = case.window
    undo = window.undo_mask_action
    redo = window.redo_mask_action
    canvas = window.dataset_view.canvas
    assert not undo.isEnabled() and not redo.isEnabled()
    QTest.keySequence(canvas, undo.shortcut())
    assert window._mask_draft is None

    _dirty_mask(window)
    draft = window._mask_draft
    assert draft is not None
    edited = draft.selection
    assert undo.isEnabled() and not redo.isEnabled()

    field = QLineEdit(window)
    field.show()
    field.setFocus()
    QTest.keyClicks(field, "typed")
    QTest.keySequence(field, undo.shortcut())
    assert field.text() == "" and draft.selection is edited
    QTest.keySequence(field, redo.shortcut())
    assert field.text() == "typed" and draft.selection is edited

    canvas.setFocus()
    QTest.keySequence(canvas, undo.shortcut())
    assert not undo.isEnabled() and redo.isEnabled() and draft.selection is not edited
    QTest.keySequence(canvas, redo.shortcut())
    assert undo.isEnabled() and not redo.isEnabled() and draft.can_undo
    assert window.save_mask_task()
    assert not undo.isEnabled() and not redo.isEnabled()


def test_platform_standard_keys(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    window = case.window
    keys = QKeySequence.StandardKey
    for action, key in (
        (window.new_project_action, keys.New),
        (window.open_project_action, keys.Open),
        (window.close_project_action, keys.Close),
        (window.save_project_action, keys.Save),
        (window.undo_mask_action, keys.Undo),
        (window.redo_mask_action, keys.Redo),
        (window.quit_action, keys.Quit),
    ):
        assert action.shortcuts() == QKeySequence.keyBindings(key)
    assert window.quit_action.text() == (
        "Exit" if sys.platform == "win32" else "Quit ezQENS"
    )
    bindings = QKeySequence.keyBindings
    assert window.save_project_as_action.shortcuts() == (
        bindings(keys.SaveAs)
        or ([QKeySequence("Ctrl+Shift+S")] if sys.platform == "win32" else [])
    )

    monkeypatch.setattr(gui, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        QKeySequence,
        "keyBindings",
        lambda key: [] if key == keys.SaveAs else bindings(key),
    )
    windows = gui.MainWindow()
    assert windows.quit_action.text() == "Exit"
    assert windows.save_project_as_action.shortcuts() == [QKeySequence("Ctrl+Shift+S")]


@pytest.mark.parametrize("kind", ["project", "confirm", "message"])
def test_prompt_button_roles_and_escape(case: Case, kind: str) -> None:
    window = case.window
    role = QDialogButtonBox.ButtonRole
    seen: list[tuple[dict[str, QDialogButtonBox.ButtonRole], list[str]]] = []
    expected = {
        "project": {
            "Save": role.AcceptRole,
            "Don't Save": role.DestructiveRole,
            "Cancel": role.RejectRole,
        },
        "confirm": {"Remove": role.AcceptRole, "Cancel": role.RejectRole},
        "message": {"OK": role.AcceptRole},
    }[kind]

    def inspect() -> None:
        dialog = QApplication.activeModalWidget()
        assert dialog is not None
        box = dialog.findChild(QDialogButtonBox)
        if box is None:
            seen.append(({}, []))
        else:
            buttons = {
                button.text(): box.buttonRole(button) for button in box.buttons()
            }
            defaults = [
                button.text()
                for button in box.buttons()
                if isinstance(button, QPushButton) and button.isDefault()
            ]
            seen.append((buttons, defaults))
        QTest.keyClick(dialog, Qt.Key.Key_Escape)

    QTimer.singleShot(0, inspect)
    if kind == "project":
        assert not window._maybe_save_project(case.project)
    elif kind == "confirm":
        assert not confirm_dialog(
            window, "Remove", "Remove?", accept_text="Remove", destructive=True
        )
    else:
        show_message_dialog(window, "Information", "Example")
    assert seen == [(expected, [next(iter(expected))])]


@pytest.mark.parametrize("kind", ["export", "png", "pdf", "svg", "project"])
@pytest.mark.parametrize(
    "name_style", ["dotted", "dotted-existing", "suffixed", "bare"]
)
def test_save_panels_complete_the_filename_and_confirm_replacement(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    name_style: str,
) -> None:
    window = case.window
    suffix = {"export": "dat", "project": "ezqens"}.get(kind, kind)
    dotted = name_style.startswith("dotted")
    existing_typed_path = name_style == "dotted-existing"
    if dotted:
        typed = "scan.2026"
        target = tmp_path / f"{typed}.{suffix}"
    elif name_style == "suffixed":
        typed = f"scan.{suffix.upper()}"
        target = tmp_path / typed
    else:
        typed = "scan"
        target = tmp_path / f"{typed}.{suffix}"
    prompts: list[tuple[str, str]] = []
    errors: list[str] = []
    accept = False

    actual_exec = QFileDialog.exec

    def execute(dialog: QFileDialog) -> int:
        assert dialog.acceptMode() == QFileDialog.AcceptMode.AcceptSave
        assert type(dialog) is QFileDialog
        assert not dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
        assert not dialog.testOption(QFileDialog.Option.DontConfirmOverwrite)
        if kind in {"png", "pdf", "svg"}:
            selected = next(f for f in dialog.nameFilters() if f"*.{suffix}" in f)
            dialog.selectNameFilter(selected)
            dialog.filterSelected.emit(selected)
        assert dialog.defaultSuffix() == suffix
        dialog.setDirectory(str(tmp_path))
        dialog.selectFile(typed)

        def answer() -> None:
            prompt = QApplication.activeModalWidget()
            if isinstance(prompt, QMessageBox):
                prompts.append(("panel", prompt.text()))
                button = (
                    QMessageBox.StandardButton.Yes
                    if accept
                    else QMessageBox.StandardButton.No
                )
                prompt.button(button).click()

        def click_save() -> None:
            box = dialog.findChild(QDialogButtonBox)
            if box is None:
                errors.append("missing save buttons")
                dialog.reject()
                return
            save_button = box.button(QDialogButtonBox.StandardButton.Save)
            # If Qt opens a confirmation, answer it inside its modal loop.
            timer = QTimer(dialog)
            timer.setSingleShot(True)
            timer.timeout.connect(answer)
            timer.start(0)
            save_button.click()
            timer.stop()
            if dialog.isVisible():
                dialog.reject()

        QTimer.singleShot(0, click_save)
        return actual_exec(dialog)

    def confirm(_owner: object, title: str, message: str, **_kwargs: object) -> bool:
        assert title == "Replace File"
        prompts.append(("app", message))
        return accept

    monkeypatch.setattr(QFileDialog, "exec", execute)
    monkeypatch.setattr(dialogs, "confirm_dialog", confirm)
    monkeypatch.setattr(
        exports, "show_message_dialog", lambda *_args: errors.append("export")
    )
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda *_args: errors.append("project")
    )

    def save() -> bool:
        if kind == "export":
            files = (ExportFile(ExportTarget(case.project, case.sample), False),)
            destinations = choose_destinations(window, files, case.settings)
            if destinations is None:
                return False
            assert destinations == (target,)
            window._write_export(files[0], destinations[0])
            return True
        if kind == "project":
            return window.save_project(case.project, save_as=True)
        save_figure(
            window,
            Figure(),
            "test",
            None,
            case.settings,
            view_is_current=lambda: True,
            fallback_parent=window,
        )
        return target.exists() and target.read_bytes() != b"old"

    if dotted:
        assert save() and target.is_file()
        assert prompts == []
    target.write_bytes(b"old")
    if existing_typed_path:
        (tmp_path / typed).write_bytes(b"unrelated file")
    assert not save()
    assert target.read_bytes() == b"old"
    assert len(prompts) == 1
    first_source = "app" if dotted and not existing_typed_path else "panel"
    first_name = typed if existing_typed_path else target.name
    assert prompts[0][0] == first_source and first_name in prompts[0][1]
    accept = True
    assert save() and target.read_bytes() != b"old"
    if existing_typed_path:
        assert prompts[:2] == prompts[:1] * 2
        assert len(prompts) == 3
        assert prompts[2][0] == "app" and target.name in prompts[2][1]
        assert (tmp_path / typed).read_bytes() == b"unrelated file"
    else:
        assert prompts == prompts[:1] * 2
    assert not errors

    if kind == "project":
        assert window.remove_project(case.project)
        opened = window.open_project(target)
        assert opened is not None and opened.name == case.project.name


@pytest.mark.parametrize("tokens", [LIGHT_TOKENS, DARK_TOKENS], ids=["light", "dark"])
def test_themed_control_glyphs_have_at_least_three_to_one_contrast(
    tokens: DesignTokens,
) -> None:
    def luminance(color: str) -> float:
        rgb = QColor(color)
        assert rgb.isValid()
        channels = (rgb.redF(), rgb.greenF(), rgb.blueF())
        linear = [
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            for c in channels
        ]
        return sum(a * b for a, b in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

    glyphs = {
        Path(path)
        for path in re.findall(
            r'image: url\("([^"]+\.svg)"\)', application_stylesheet(tokens)
        )
    }
    assert {glyph.stem for glyph in glyphs} == {"up", "down", "check", "mixed", "right"}
    backgrounds = (
        tokens.surface,
        tokens.surface_input,
        tokens.surface_hover,
        tokens.surface_selected,
        tokens.surface_sidebar,
        tokens.surface_central,
        tokens.surface_inspector,
    )
    for glyph in glyphs:
        stroke = ElementTree.parse(glyph).getroot().find("{*}path")
        assert stroke is not None
        ink = stroke.attrib["stroke"]
        for background in backgrounds:
            low, high = sorted((luminance(ink), luminance(background)))
            assert (high + 0.05) / (low + 0.05) >= 3, (glyph.name, ink, background)
        assert ink == tokens.text_secondary


def test_selected_workspace_sample_retains_its_disclosure(case: Case) -> None:
    tree = case.window.workspace.tree
    case.fit()
    case.save_as("Saved Result")
    sample = case.row(case.sample)
    sample.setExpanded(False)
    tree.doItemsLayout()
    row = tree.visualItemRect(sample)
    x = row.left() - tree.indentation() // 2
    branch_rect = row.translated(-tree.indentation(), 0)
    branch_rect.setWidth(tree.indentation())
    tree.clearSelection()
    without_selection = tree.viewport().grab(branch_rect).toImage()

    tree.setCurrentItem(sample)
    selected = tree.viewport().grab(branch_rect).toImage()
    ink = tree.palette().text().color()
    assert any(
        abs(selected.pixelColor(x, y).lightness() - ink.lightness()) < 50
        for x in range(selected.width())
        for y in range(selected.height())
    )

    background = selected.pixelColor(1, selected.height() // 2).lightness()
    assert any(
        without_selection.pixelColor(x, y).alpha() > 130
        and abs(selected.pixelColor(x, y).lightness() - background) > 60
        for x in range(selected.width())
        for y in range(2, selected.height() - 2)
    )
    QTest.mouseClick(
        tree.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(x, row.center().y())
    )
    assert sample.isExpanded()


@pytest.mark.parametrize(
    ("dpr", "raster_size"), [(1.0, 18), (1.25, 23), (1.5, 27), (2.0, 36)]
)
def test_icons_and_display_distances_scale_at_fractional_dpr(
    case: Case, dpr: float, raster_size: int
) -> None:
    pixmap = load_icon(IconName.UNDO, "#292928").pixmap(QSize(18, 18), dpr)
    assert pixmap.devicePixelRatio() == dpr
    assert pixmap.size() == QSize(raster_size, raster_size)
    assert (
        max(
            pixmap.toImage().pixelColor(x, y).alpha()
            for x in range(raster_size)
            for y in range(raster_size)
        )
        == 255
    )

    canvas = ScientificCanvas()
    canvas._set_device_pixel_ratio(dpr)
    assert canvas.display_pixels(9) == 9 * dpr
    canvas.deleteLater()


def test_icon_uses_screen_device_pixel_ratio(case: Case) -> None:
    handle = case.window.windowHandle()
    assert handle is not None
    dpr = handle.devicePixelRatio()
    pixmap = load_icon(IconName.UNDO, "#292928").pixmap(QSize(16, 16), dpr)
    assert pixmap.devicePixelRatio() == dpr
    assert pixmap.size() == QSize(round(16 * dpr), round(16 * dpr))
