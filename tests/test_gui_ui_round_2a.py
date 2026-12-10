"""Workspace, Inspector and Parameter Viewer desktop presentation."""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QDir, QEvent, QPoint, QRect, QSettings, QSize, Qt
from PySide6.QtGui import QColor, QHelpEvent, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QLabel,
    QStyle,
    QStyleOptionToolButton,
    QStyleOptionViewItem,
    QToolButton,
    QToolTip,
    QTreeWidgetItem,
)
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_project_files import _dirty_mask
from test_gui_slice3_manual_fit import _set_runnable_background, _transfer_metadata

from ezqens.domain import DiagnosticSeverity, SourceMetadata
from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    BackgroundModel,
    ManualParameterIntent,
    ParameterFamily,
)
from ezqens.gui import MainWindow, create_application, path_display
from ezqens.gui import main_window as gui
from ezqens.gui import workspace as workspace_module
from ezqens.gui.manual_fit import ManualFitLifecycle
from ezqens.gui.manual_fit_all_q import FitAllQTransferDialog
from ezqens.gui.theme import (
    DARK_TOKENS,
    DEFAULT_LAYOUT_TOKENS,
    LIGHT_TOKENS,
    Appearance,
    DesignTokens,
    application_stylesheet,
    tokens_for,
)
from ezqens.workflow import (
    ManualLorentzianState,
    ManualModelState,
    ManualWorkflowReadiness,
    SavedFitResult,
    WorkflowDiagnostic,
    WorkflowDiagnosticCode,
)


@pytest.mark.parametrize(
    ("lifecycle", "codes", "text"),
    (
        (ManualFitLifecycle.READY, (), "Not fitted"),
        (ManualFitLifecycle.FITTING, (), "Fitting…"),
        (ManualFitLifecycle.CURRENT, (), "Fitted"),
        (ManualFitLifecycle.NEEDS_FIT, (), "Refit needed"),
        (
            ManualFitLifecycle.READY,
            (WorkflowDiagnosticCode.Q_BINS_REQUIRED,),
            "Blocked · 1 issue",
        ),
        (
            ManualFitLifecycle.READY,
            (
                WorkflowDiagnosticCode.Q_BINS_REQUIRED,
                WorkflowDiagnosticCode.INVALID_GROUP,
            ),
            "Blocked · 2 issues",
        ),
        (
            ManualFitLifecycle.READY,
            (WorkflowDiagnosticCode.NO_APPLIED_RESOLUTION,),
            "Blocked · Resolution required",
        ),
    ),
)
def test_fitting_header_fit_lifecycle(
    case: Case,
    lifecycle: ManualFitLifecycle,
    codes: tuple[WorkflowDiagnosticCode, ...],
    text: str,
) -> None:
    editor = case.window.manual_fit_editor
    diagnostics = tuple(
        WorkflowDiagnostic(code, DiagnosticSeverity.ERROR, f"Detail {index}")
        for index, code in enumerate(codes, start=1)
    )
    readiness = ManualWorkflowReadiness(not codes, None, diagnostics)
    editor.set_state(None, (), readiness, lifecycle)
    assert editor.status_label.text() == text
    details = "\n".join(item.message for item in diagnostics)
    assert editor.status_label.toolTip() == details
    assert editor.diagnostics_label.text() == (details or "No diagnostics")


@pytest.mark.parametrize(
    ("current", "associated", "modified", "text"),
    (
        (False, False, False, "No result"),
        (True, False, False, "Unsaved"),
        (True, True, True, "Unsaved changes"),
        (True, True, False, "Saved"),
    ),
)
def test_fitting_header_result_state(
    case: Case, current: bool, associated: bool, modified: bool, text: str
) -> None:
    editor = case.window.manual_fit_editor
    editor.set_result_actions(
        has_current_result=current,
        associated=associated,
        modified=modified,
        fit_all_q_enabled=False,
        running=False,
    )
    assert editor.result_state_label.text() == text


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_fitting_header_labels_and_values_align_with_the_actions(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        case.fit()
        editor = window.manual_fit_editor
        QApplication.processEvents()
        labels = {
            label.text(): label
            for label in editor.body.findChildren(QLabel)
            if label.property("manualHeaderStatus") and label.property("secondary")
        }
        assert tuple(labels) == ("Model", "Fit", "Result")
        assert editor.model_label.text() == "B0"
        tokens = tokens_for(controller.current_scheme)
        sizes: set[int] = set()
        for name, value, button in (
            ("Model", editor.model_label, editor.clear_model_button),
            ("Fit", editor.status_label, editor.fit_all_q_button),
            ("Result", editor.result_state_label, editor.save_result_as_button),
        ):
            label = labels[name]
            sizes.update(widget.fontMetrics().height() for widget in (label, value))
            assert label.palette().color(label.foregroundRole()) == QColor(
                tokens.text_secondary
            )
            assert value.palette().color(value.foregroundRole()) == QColor(
                tokens.text_primary
            )
            assert label.geometry().right() < value.x() < button.x()
            assert (
                label.geometry().center().y()
                == value.geometry().center().y()
                == button.geometry().center().y()
            )
        assert len(sizes) == 1
        assert len({label.x() for label in labels.values()}) == 1
        assert (
            editor.model_label.x()
            == editor.status_label.x()
            == editor.result_state_label.x()
        )
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_window_layout_round_trips_in_injected_settings(tmp_path: Path) -> None:
    app = create_application()
    settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    window = MainWindow(export_settings=settings)
    window.show()
    app.processEvents()
    assert window.workspace.width() == 260
    assert window._last_inspector_width == 420

    window.resize(1440, 900)
    window.set_inspector_visible(True)
    window.splitter.setSizes([280, 644, 500])
    app.processEvents()
    assert window.inspector.width() == 500
    window.set_inspector_visible(False)
    screen = window.screen().availableGeometry()
    window.resize(min(780, screen.width()), min(600, screen.height()))
    window.move(screen.left(), screen.top())
    window.splitter.setSizes([295, window.width() - 303, 0])
    app.processEvents()
    expected = window.geometry().size(), window.workspace.width()
    assert window.close()

    restored = MainWindow(export_settings=settings)
    restored.show()
    app.processEvents()
    assert (restored.geometry().size(), restored.workspace.width()) == expected
    assert restored._last_inspector_width == 500
    restored.resize(1440, 900)
    restored.set_inspector_visible(True)
    app.processEvents()
    assert restored.inspector.width() == 500


def test_window_restore_fits_available_screen(tmp_path: Path) -> None:
    app = create_application()
    settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    window = MainWindow(export_settings=settings)
    screen = window.screen().availableGeometry()
    window.setGeometry(
        screen.left() + screen.width() * 2,
        screen.top() + screen.height() * 2,
        screen.width() + 200,
        screen.height() + 200,
    )
    settings.setValue("window/geometry", window.saveGeometry())
    restored = MainWindow(export_settings=settings)
    restored.show()
    app.processEvents()
    assert restored.screen().availableGeometry().contains(restored.frameGeometry())


@pytest.mark.parametrize(
    "state", [Qt.WindowState.WindowMaximized, Qt.WindowState.WindowFullScreen]
)
def test_window_restore_keeps_special_window_state(
    tmp_path: Path, state: Qt.WindowState
) -> None:
    app = create_application()
    settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    window = MainWindow(export_settings=settings)
    window.setWindowState(state)
    window.show()
    app.processEvents()
    settings.setValue("window/geometry", window.saveGeometry())
    restored = MainWindow(export_settings=settings)
    restored.show()
    app.processEvents()
    assert restored.windowState() & state


def test_workspace_project_and_data_rows(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = case.window.workspace
    tree = workspace.tree
    sample = workspace.rename_dataset(
        case.project,
        case.sample,
        "Sample with a long identification and a useful run suffix",
    )
    sample_row = case.row(sample)
    resolution_row = case.row(case.resolution)
    assert sample_row.icon(0).isNull() and resolution_row.icon(0).isNull()
    assert resolution_row.text(1) == "Resolution"
    assert not sample_row.icon(1).isNull() and not resolution_row.icon(1).isNull()
    assert tree.textElideMode() is Qt.TextElideMode.ElideMiddle
    assert sample.name in sample_row.toolTip(0)

    project_name = "Oversized Project Name with Useful Suffix " * 4
    workspace.rename_project(case.project, project_name)
    project = tree.topLevelItem(0)
    assert project is not None
    assert project.text(1) == "Edited"
    assert project.foreground(1).color() == workspace._edited_color
    assert project.toolTip(1) == "Unsaved changes"

    tree.scrollToItem(project)
    QApplication.processEvents()
    point = tree.visualItemRect(project).topLeft() + QPoint(8, 8)
    show = Mock()
    monkeypatch.setattr(QToolTip, "showText", show)
    event = QHelpEvent(QEvent.Type.ToolTip, point, tree.viewport().mapToGlobal(point))
    QApplication.sendEvent(tree.viewport(), event)
    assert project_name.strip() in show.call_args.args[1]

    assert tree.geometry().right() == workspace.rect().right()
    assert (
        workspace.new_project_button.height() == workspace.import_data_button.height()
    )


def test_inspector_resolution_and_fit_all_q_labels(case: Case) -> None:
    window = case.window
    source = replace(
        case.sample.dataset,
        source_metadata=SourceMetadata(source_filename="sample.dat"),
    )
    sample = window.workspace.add_dataset(case.project, source)
    assert window.open_dataset(case.project, sample)
    assert window.apply_resolution_for_sample(case.project, sample, case.resolution)
    case = Case(window, case.project, sample, case.resolution, case.settings)
    case.fit()
    editor = window.manual_fit_editor
    assert editor.fit_all_q_button.text() == "Fit to All Q…"
    assert window.inspector_resolution_title.font().bold()
    assert window.inspector_resolution_button.text() == "Replace Resolution…"
    assert (
        window.inspector_resolution_button.height()
        == DEFAULT_LAYOUT_TOKENS.control_height
    )
    heading = window.inspector_resolution_title
    replace_button = window.inspector_resolution_button
    assert (
        abs(heading.geometry().center().y() - replace_button.geometry().center().y())
        <= 1
    )

    editor.result_toggle_button.setChecked(True)
    editor.diagnostics_button.setChecked(True)
    window.inspector_dataset_toggle.setChecked(True)
    window.inspector_source_toggle.setChecked(True)
    QApplication.processEvents()
    for toggle, content in (
        (editor.result_toggle_button, editor.result_summary_label),
        (editor.diagnostics_button, editor.diagnostics_label),
        (window.inspector_dataset_toggle, window.inspector_context_label),
        (window.inspector_source_toggle, window.inspector_source_metadata_label),
    ):
        body = window.inspector_scroll_body
        assert content.isVisible()
        assert (
            toggle.mapTo(body, QPoint()).x()
            + DEFAULT_LAYOUT_TOKENS.inspector_disclosure_inset
            == content.mapTo(body, QPoint(content.contentsMargins().left(), 0)).x()
        )

    session = case.session
    model = session.draft.setup(0).model
    assert model is not None
    dialog = FitAllQTransferDialog(model, window, metadata=_transfer_metadata(model))
    assert dialog.windowTitle() == "Fit to All Q"
    assert dialog.execute_button.text() == "Fit to All Q"


def test_parameter_viewer_log_ticks_use_plain_labels_in_display_range(
    case: Case,
) -> None:
    case.fit()
    case.window.show_parameter_viewer()
    viewer = case.window.parameter_viewer
    assert viewer is not None
    axes = viewer.axes["tau"]
    axes.set_ylim(5.5, 25.0)
    labels = {label.get_text() for label in axes.get_yticklabels(which="both")}
    assert {"6", "8", "10", "20"} <= labels
    major = axes.yaxis.get_major_formatter()
    assert major(10.0) == "10"
    assert "10^{-" in major(1e-4)
    assert viewer.axes["fwhm"].get_yscale() == "linear"


def test_workspace_child_text_and_trailing_labels_fit_minimum_width(case: Case) -> None:
    workspace = case.window.workspace
    case.fit()
    entry = case.save_as("Saved Result — full run")
    sample = workspace.rename_dataset(
        case.project, case.sample, "A long Sample name with the important run suffix"
    )
    sample_row = case.row(sample)
    result_row = case.row(entry)
    resolution_row = case.row(case.resolution)
    result_row.setText(1, "12/12 Q")
    sample_row.setExpanded(True)

    tree = workspace.tree
    tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    workspace.setFixedWidth(workspace.minimumWidth())
    tree.doItemsLayout()
    QApplication.processEvents()
    assert workspace.width() == workspace.minimumWidth()

    def text_geometry(row: QTreeWidgetItem, column: int) -> tuple[QRect, int]:
        index = tree.indexFromItem(row, column)
        option = QStyleOptionViewItem()
        option.initFrom(tree)
        option.widget = tree
        option.rect = tree.visualRect(index)
        workspace.item_delegate.initStyleOption(option, index)
        rect = tree.style().subElementRect(
            QStyle.SubElement.SE_ItemViewItemText, option, tree
        )
        return rect, option.fontMetrics.horizontalAdvance(option.text)

    parent_rect, parent_name_width = text_geometry(sample_row, 0)
    child_rect, _ = text_geometry(result_row, 0)
    assert child_rect.left() > parent_rect.left()
    assert parent_name_width > parent_rect.width()
    assert resolution_row.text(1) == "Resolution"
    for row in (resolution_row, result_row):
        text_rect, text_width = text_geometry(row, 1)
        assert tree.viewport().rect().contains(text_rect)
        assert text_rect.width() >= text_width > 0


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_resolution_icon_uses_sample_readiness_colors(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    workspace = window.workspace
    controller = window._appearance_controller

    def ink(row: QTreeWidgetItem) -> str:
        image = row.icon(1).pixmap(QSize(14, 14)).toImage()
        pixels = (
            image.pixelColor(x, y)
            for x in range(image.width())
            for y in range(image.height())
        )
        return max(pixels, key=lambda pixel: pixel.alpha()).name()

    try:
        controller.set_appearance(appearance)
        for incomplete in (False, True):
            sample = case.sample
            resolution = case.resolution
            if incomplete:
                sample = workspace.add_dataset(
                    case.project, replace(sample.dataset, q_bins=None)
                )
                resolution = workspace.add_dataset(
                    case.project, replace(resolution.dataset, q_bins=None)
                )
            assert ink(case.row(resolution)) == ink(case.row(sample))
            assert (
                ink(case.row(resolution))
                == workspace._analysis_state_colors[
                    workspace_module.DatasetAnalysisState.REQUIRED
                    if incomplete
                    else workspace_module.DatasetAnalysisState.READY
                ]
            )
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_workspace_commands_share_one_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_application()
    window = MainWindow(
        export_settings=QSettings(
            str(tmp_path / "layout.ini"), QSettings.Format.IniFormat
        )
    )
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    workspace = window.workspace
    paint = Mock(wraps=workspace_module._paint_centered_action_content)
    monkeypatch.setattr(workspace_module, "_paint_centered_action_content", paint)
    empty = workspace.new_project_button
    empty_geometry = empty.geometry()
    empty.grab()
    empty_action = paint.call_args
    paint.reset_mock()

    workspace.new_project()
    app.processEvents()
    populated = workspace.import_data_button
    populated.grab()
    import_action = paint.call_args
    assert empty.isHidden() and populated.isVisible()
    assert populated.geometry() == empty_geometry
    workspace.export_button.show()
    app.processEvents()
    assert populated.geometry() == empty_geometry
    assert workspace.export_button.height() == empty_geometry.height()
    assert empty_geometry.height() == 38
    # The shared painter uses this rectangle for its icon anchor and text center.
    assert empty_action.args[2] == import_action.args[2]
    assert empty.iconSize() == populated.iconSize()


def test_dataset_header_elides_and_keeps_full_title(case: Case) -> None:
    window = case.window
    dataset = window.workspace.rename_dataset(
        case.project, case.sample, "A very long Dataset name " * 12
    )
    assert window.open_dataset(case.project, dataset)
    window.resize(1280, 800)
    QApplication.processEvents()
    label = window.project_context_label
    title = f"{case.project.name} · {dataset.name}"
    assert label.text() == label.toolTip() == title
    displayed = label.display_text()
    assert displayed != title and displayed.endswith("…")
    assert label.fontMetrics().horizontalAdvance(displayed) <= label.width()
    assert label.geometry().right() < window.inspector_button.geometry().left()


@pytest.mark.parametrize("dpr", (1, 2))
@pytest.mark.parametrize("populated", (False, True), ids=("project", "import"))
def test_workspace_leading_icon_ink_is_centered(
    tmp_path: Path, dpr: int, populated: bool
) -> None:
    app = create_application()
    window = MainWindow(
        export_settings=QSettings(
            str(tmp_path / "layout.ini"), QSettings.Format.IniFormat
        )
    )
    window._appearance_controller.set_appearance(Appearance.LIGHT)
    try:
        if populated:
            window.workspace.new_project()
        window.show()
        app.processEvents()
        button = (
            window.workspace.import_data_button
            if populated
            else window.workspace.new_project_button
        )
        pixmap = QPixmap(button.size() * dpr)
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        button.render(pixmap)
        image = pixmap.toImage()
        background = image.pixelColor(32 * dpr, image.height() // 2).lightness()
        ys = [
            y
            for y in range(3 * dpr, image.height() - 3 * dpr)
            if any(
                abs(image.pixelColor(x, y).lightness() - background) > 20
                for x in range(8 * dpr, 28 * dpr)
            )
        ]
        assert ys
        ink_center = (min(ys) + max(ys) + 1) / (2 * dpr)
        assert abs(ink_center - button.height() / 2) <= 0.5
    finally:
        window._appearance_controller.set_appearance(Appearance.SYSTEM)


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_workspace_result_selection_uses_a_visible_neutral_layer(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        case.fit()
        first = case.save_as("First")
        second = case.save_as("Second")
        loaded = case.save_as("Loaded")
        case.click(loaded)
        case.click(first, Qt.KeyboardModifier.ControlModifier)
        case.click(second, Qt.KeyboardModifier.ControlModifier)
        tree = window.workspace.tree
        image = tree.viewport().grab().toImage()

        def row_color(entry: SavedFitResult) -> QColor:
            row = case.row(entry)
            assert row.isSelected()
            y = tree.visualItemRect(row).center().y()
            return image.pixelColor(4, y)

        selection = row_color(first)
        assert row_color(second) == selection
        assert row_color(loaded) == tree.active_background
        assert selection == tree.selection_background
        assert selection.red() == selection.green() == selection.blue()
        tokens = tokens_for(controller.current_scheme)
        assert (
            abs(selection.lightness() - QColor(tokens.surface_sidebar).lightness())
            >= 20
        )
        assert (
            abs(selection.lightness() - QColor(tokens.surface_hover).lightness()) >= 14
        )
        assert selection != tree.active_background
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_workspace_best_star_uses_the_disclosure_gutter(case: Case) -> None:
    window = case.window
    case.fit()
    first = case.save_as("Fit A")
    second = case.save_as("Fit B")
    window._best_saved_result(case.project, case.sample, first)
    best = case.session.result_workspace.best_saved_result
    assert best is not None
    case.click(best, Qt.KeyboardModifier.ControlModifier)
    case.click(second, Qt.KeyboardModifier.ControlModifier)
    tree = window.workspace.tree
    best_row, other_row = case.row(best), case.row(second)
    assert best_row.text(0) == "Fit A"
    assert "Best" in best_row.toolTip(0)
    image = tree.viewport().grab().toImage()

    def ink(row: QTreeWidgetItem) -> tuple[bool, int]:
        rect = tree.visualRect(tree.indexFromItem(row))
        y = rect.center().y()
        background = image.pixelColor(rect.x() + 55, y).lightness()
        columns = [
            x
            for x in range(rect.x() - tree.indentation(), rect.x() + 50)
            if any(
                abs(image.pixelColor(x, line).lightness() - background) > 40
                for line in range(y - 6, y + 7)
            )
        ]
        return columns[0] < rect.x(), next(x for x in columns if x >= rect.x())

    star, best_name_x = ink(best_row)
    unstarred, other_name_x = ink(other_row)
    assert star and not unstarred and best_name_x == other_name_x


def test_inspector_top_level_headings_are_bold(case: Case) -> None:
    case.fit()
    window = case.window
    editor = window.manual_fit_editor
    for heading in (
        editor.result_toggle_button,
        editor.diagnostics_button,
        window.inspector_resolution_title,
        window.inspector_dataset_toggle,
        window.inspector_source_toggle,
        window.inspector_source_title,
    ):
        heading.ensurePolished()
        assert heading.font().bold(), heading.objectName()
    assert not editor.result_diagnostics_button.font().bold()


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_inspector_disclosure_uses_only_a_pill_on_hover_or_press(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        case.fit()
        button = window.manual_fit_editor.diagnostics_button
        button.setChecked(True)
        QTest.mouseMove(window.workspace.tree)
        QApplication.processEvents()
        point = QPoint(2, button.height() // 2)
        idle = button.grab().toImage().pixelColor(point)
        assert idle.alpha() == 0
        content = window.manual_fit_editor.diagnostics_label
        assert button.mapTo(window, point).x() < content.mapTo(window, QPoint()).x()
        QTest.mouseMove(button, button.rect().center())
        QApplication.processEvents()
        hovered = button.grab().toImage().pixelColor(point)
        assert hovered != idle
        QTest.mousePress(button, Qt.MouseButton.LeftButton, pos=button.rect().center())
        try:
            pressed = button.grab().toImage().pixelColor(point)
            assert pressed not in (idle, hovered)
        finally:
            QTest.mouseRelease(
                button, Qt.MouseButton.LeftButton, pos=button.rect().center()
            )
    finally:
        controller.set_appearance(Appearance.SYSTEM)


@pytest.mark.parametrize(
    ("filename", "display_name"),
    [
        ("Beam line resolution reference run 0042.dat",) * 2,
        ("Beam_line_resolution_reference_run_0042.dat",) * 2,
        (
            "Beam\tline\r\nresolution\nreference run 0042.dat",
            "Beam line resolution reference run 0042.dat",
        ),
    ],
    ids=("spaces", "underscores", "line-breaks-and-tabs"),
)
def test_inspector_resolution_filename_elides_in_the_real_layout(
    case: Case, tmp_path: Path, filename: str, display_name: str
) -> None:
    window = case.window
    window.resize(1440, 900)
    source_path = tmp_path / filename
    resolution = window.workspace.add_dataset(
        case.project, case.resolution.dataset, source_path=source_path
    )
    sample = window.workspace.add_dataset(case.project, case.sample.dataset)
    assert window.open_dataset(case.project, sample)
    assert window.apply_resolution_for_sample(case.project, sample, resolution)
    window.inspector_button.setChecked(True)
    heading = window.inspector_resolution_title
    name = window.inspector_resolution_label
    button = window.inspector_resolution_button
    for width in (550, 335, 550):
        sizes = window.splitter.sizes()
        window.splitter.setSizes([sizes[0], sum(sizes[1:]) - width, width])
        QApplication.processEvents()
        assert name.isVisible()
        assert (
            abs(heading.geometry().center().y() - button.geometry().center().y()) <= 1
        )
        assert abs(name.geometry().center().y() - heading.geometry().center().y()) <= 1
        assert heading.geometry().right() < name.x() < button.x()
        assert name.height() == name.fontMetrics().height()
        expected = name.fontMetrics().elidedText(
            display_name, Qt.TextElideMode.ElideMiddle, name.contentsRect().width()
        )
        assert name.text() == expected
        if width == 335:
            prefix, suffix = name.text().split("…")
            assert prefix and display_name.startswith(prefix)
            assert suffix and display_name.endswith(suffix)
        else:
            assert name.text() == display_name
        assert name.accessibleName() == filename
        assert name.toolTip() == (
            str(source_path).replace("/", "\\") if sys.platform == "win32" else filename
        )
        parent = button.parentWidget()
        assert parent is not None
        assert button.geometry().right() == parent.rect().right()


def test_open_inspector_keeps_resolution_name_and_button_at_splitter_minimum(
    case: Case, tmp_path: Path
) -> None:
    window = case.window
    window.resize(1440, 900)
    filename = "sample_resolution_reference_measurement_run_0042.dat"
    source_path = tmp_path / filename
    resolution = window.workspace.add_dataset(
        case.project, case.resolution.dataset, source_path=source_path
    )
    sample = window.workspace.add_dataset(case.project, case.sample.dataset)
    assert window.open_dataset(case.project, sample)
    window.inspector_button.setChecked(True)
    QApplication.processEvents()
    assert window.inspector_resolution_button.text() == "Apply Resolution…"
    assert window.inspector_resolution_label.isVisible()
    assert window.apply_resolution_for_sample(case.project, sample, resolution)
    QApplication.processEvents()

    _drag_inspector_to_minimum(window)

    name = window.inspector_resolution_label
    button = window.inspector_resolution_button
    assert button.text() == "Replace Resolution…"
    viewport = window.inspector_scroll_area.viewport()
    for widget in (name, button):
        assert viewport.rect().contains(
            QRect(widget.mapTo(viewport, QPoint()), widget.size())
        )
    assert len(name.text().replace("…", "")) >= 3 and "…" in name.text()
    assert name.accessibleName() == filename
    assert name.toolTip() == (
        str(source_path).replace("/", "\\") if sys.platform == "win32" else filename
    )


@pytest.mark.parametrize(
    ("platform", "windows_source"),
    [
        ("win32", True),
        ("win32", False),
        ("darwin", False),
        ("linux", False),
        ("darwin", True),
        ("linux", True),
    ],
)
def test_inspector_source_and_resolution_show_filenames(
    case: Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    windows_source: bool,
) -> None:
    monkeypatch.setattr(gui, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(path_display, "platform", platform)
    directory = "experiment" * 12
    if platform == "win32":
        monkeypatch.setattr(
            QDir, "toNativeSeparators", lambda path: path.replace("/", "\\")
        )
    if windows_source:
        sample_path = Path(f"C:\\{directory}\\sample.dat")
        resolution_path = Path(f"C:\\{directory}\\resolution.dat")
    elif platform == "win32":
        sample_path = Path(f"/Synthetic/{directory}/sample.dat")
        resolution_path = Path(f"/Synthetic/{directory}/resolution.dat")
    else:
        sample_path = tmp_path / directory / "sample.dat"
        resolution_path = tmp_path / directory / "resolution.dat"

    window = case.window
    window.resize(1440, 900)
    sample = window.workspace.add_dataset(
        case.project, case.sample.dataset, source_path=sample_path
    )
    resolution = window.workspace.add_dataset(
        case.project, case.resolution.dataset, source_path=resolution_path
    )
    assert window.open_dataset(case.project, sample)
    window.inspector_button.setChecked(True)
    assert window.apply_resolution_for_sample(case.project, sample, resolution)
    QApplication.processEvents()

    source = window.inspector_context_label
    name = window.inspector_resolution_label
    assert source.isVisible() and name.isVisible()
    assert source.minimumSizeHint().width() <= window.inspector.width()
    assert source.text().splitlines()[2] == "Source: sample.dat"
    assert name.text() == "resolution.dat"
    if platform == "win32" and not windows_source:
        assert source.toolTip() == rf"Source: \Synthetic\{directory}\sample.dat"
        assert name.toolTip() == rf"\Synthetic\{directory}\resolution.dat"
    elif platform == "win32":
        assert source.toolTip() == "Source: " + str(sample_path).replace("/", "\\")
        assert name.toolTip() == str(resolution_path).replace("/", "\\")
    else:
        assert source.toolTip() == f"Source: {sample_path}"
        assert name.toolTip() == "resolution.dat"


def test_windows_display_preserves_posix_path_without_adding_drive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(path_display, "platform", "win32")
    monkeypatch.setattr(
        QDir, "toNativeSeparators", lambda path: path.replace("/", "\\")
    )
    # Model the drive that Windows Path.absolute() would otherwise insert.
    monkeypatch.setattr(
        path_display,
        "Path",
        lambda path: SimpleNamespace(absolute=lambda: f"C:{path}"),
    )
    assert (
        path_display.display_path("/Users/Synthetic/Beam Time/sample.dat")
        == r"\Users\Synthetic\Beam Time\sample.dat"
    )


def _drag_inspector_to_minimum(window: MainWindow) -> None:
    handle = window.splitter.handle(2)
    assert handle is not None
    end = handle.mapFrom(window, QPoint(window.width() - 1, window.height() // 2))
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
    QTest.mouseMove(handle, end)
    QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
    QApplication.processEvents()

    assert window.inspector.width() == window.inspector.minimumWidth()


@pytest.mark.parametrize("with_resolution", [False, True])
def test_manual_fit_inspector_fits_its_viewport_at_splitter_minimum(
    case: Case, with_resolution: bool
) -> None:
    window = case.window
    window.resize(1440, 900)
    sample = window.workspace.add_dataset(case.project, case.sample.dataset)
    assert window.open_dataset(case.project, sample)
    if with_resolution:
        assert window.apply_resolution_for_sample(case.project, sample, case.resolution)
    window.show_manual_fit(case.project, sample)
    QApplication.processEvents()

    _drag_inspector_to_minimum(window)

    editor = window.manual_fit_editor
    scroll = window.inspector_scroll_area
    viewport = scroll.viewport()
    resolution_button = window.inspector_resolution_button
    expected = "Replace Resolution…" if with_resolution else "Apply Resolution…"
    assert resolution_button.text() == expected
    assert editor.apply_resolution_button.isVisible() is not with_resolution
    assert scroll.horizontalScrollBar().maximum() == 0
    assert not scroll.horizontalScrollBar().isVisible()
    assert editor.width() <= viewport.width()
    for widget in (
        resolution_button,
        *(
            button
            for button in editor.findChildren(QAbstractButton)
            if button.isVisible()
        ),
    ):
        assert viewport.rect().contains(
            QRect(widget.mapTo(viewport, QPoint()), widget.size())
        ), widget.objectName()


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_inspector_fit_commands_share_width_in_each_column(
    case: Case, appearance: Appearance
) -> None:
    controller = case.window._appearance_controller
    controller.set_appearance(appearance)
    try:
        case.fit()
        editor = case.window.manual_fit_editor
        QApplication.processEvents()
        add_remove_slot = editor.add_button.parentWidget()
        assert add_remove_slot is not None
        for column in (
            (add_remove_slot, editor.run_button, editor.save_result_button),
            (
                editor.clear_model_button,
                editor.fit_all_q_button,
                editor.save_result_as_button,
            ),
        ):
            assert len({(button.x(), button.width()) for button in column}) == 1
            assert column[0].width() == max(
                button.sizeHint().width() for button in column
            )
        buttons = (
            editor.add_button,
            editor.remove_button,
            editor.clear_model_button,
            editor.run_button,
            editor.fit_all_q_button,
            editor.save_result_button,
            editor.save_result_as_button,
        )
        assert len({button.height() for button in buttons}) == 1
        assert editor.add_button.size() == editor.remove_button.size()
        assert editor.add_button.y() == editor.remove_button.y()
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_inspector_add_component_has_no_menu_arrow(case: Case) -> None:
    case.fit()
    button = case.window.manual_fit_editor.add_button
    assert not button.icon().isNull() and button.text() == ""
    _assert_no_menu_indicator(button)


def _assert_no_menu_indicator(button: QToolButton) -> None:
    assert button.menu() is not None
    option = QStyleOptionToolButton()
    option.initFrom(button)
    option.features |= QStyleOptionToolButton.ToolButtonFeature.HasMenu
    assert (
        button.style().pixelMetric(
            QStyle.PixelMetric.PM_MenuButtonIndicator, option, button
        )
        == 0
    )


def test_fitting_parameters_title_toggles_the_section(case: Case) -> None:
    window = case.window
    case.fit()
    editor = window.manual_fit_editor
    header = editor.collapse_button
    assert header.text() == "Fitting Parameters"
    assert header.isChecked() and editor.body.isVisible()
    assert header.toolButtonStyle() is Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    assert header.layoutDirection() is Qt.LayoutDirection.RightToLeft
    point = QPoint(12, header.height() // 2)
    QTest.mouseClick(header, Qt.MouseButton.LeftButton, pos=point)
    assert not editor.body.isVisible()
    QTest.mouseClick(header, Qt.MouseButton.LeftButton, pos=point)
    assert editor.body.isVisible()


def test_component_minus_removes_the_chosen_component_and_reuses_the_slot(
    case: Case,
) -> None:
    window = case.window
    window.resize(1440, 900)
    window.show_manual_fit(case.project, case.sample)
    editor = window.manual_fit_editor
    assert not editor.remove_button.isEnabled()
    assert editor.remove_button.toolTip() == "No fitting functions to remove"
    add = editor.findChild(QToolButton, "addBackgroundButton")
    add_elastic = editor.findChild(QToolButton, "addElasticButton")
    assert add is not None and add_elastic is not None
    QApplication.processEvents()
    add_rect = QRect(add.mapTo(editor, QPoint()), add.size())
    add_elastic_rect = QRect(add_elastic.mapTo(editor, QPoint()), add_elastic.size())
    plus_icon_size = add.iconSize()
    plus_icon_key = add.icon().cacheKey()
    reference = _set_runnable_background(window)
    QApplication.processEvents()
    remove = editor.findChild(QToolButton, "removeBackgroundButton")
    assert remove is not None
    assert QRect(remove.mapTo(editor, QPoint()), remove.size()) == add_rect
    assert remove.iconSize() == plus_icon_size
    field = editor.parameter_controls[reference].current
    assert remove.width() == remove.height() == field.height()
    section_menu = remove.menu()
    assert section_menu is not None
    assert [action.text() for action in section_menu.actions()] == ["Remove Background"]
    _assert_no_menu_indicator(remove)
    assert remove.icon().cacheKey() != plus_icon_key

    draft = window._manual_draft
    assert draft is not None
    setup = draft.setup(0)
    assert setup.model is not None
    model = replace(
        setup.model,
        energy_shift=ManualParameterIntent(0.0),
        elastic_area=ManualParameterIntent(1.0),
        lorentzians=tuple(
            ManualLorentzianState(
                ManualParameterIntent(1.0),
                ManualParameterIntent(0.5),
                center=ManualParameterIntent(0.0),
            )
            for _ in range(2)
        ),
    )
    window._manual_draft = draft.with_model(0, model)
    window._refresh_manual_fit()
    QApplication.processEvents()
    remove_elastic = editor.findChild(QToolButton, "removeElasticButton")
    assert remove_elastic is not None
    assert (
        QRect(remove_elastic.mapTo(editor, QPoint()), remove_elastic.size())
        == add_elastic_rect
    )
    assert remove_elastic.iconSize() == plus_icon_size
    assert editor.lorentzian_add_button.size() == remove_elastic.size()
    button = editor.remove_button
    _assert_no_menu_indicator(button)
    assert button.isEnabled() and button.text() == ""
    menu = button.menu()
    assert menu is not None
    menu.popup(button.mapToGlobal(QPoint(0, button.height())))
    QApplication.processEvents()
    assert [action.text() for action in menu.actions()] == [
        "Remove Elastic",
        "Remove L1",
        "Remove L2",
        "Remove Background",
    ]
    chosen = menu.actions()[2]
    menu.hide()
    chosen.trigger()
    assert window._manual_draft is not None
    updated = window._manual_draft.setup(0).model
    assert updated is not None and updated.background is BackgroundModel.LINEAR
    assert updated.lorentzians == model.lorentzians[:1]
    assert reference.component == BACKGROUND_COMPONENT


def test_application_corner_radii_come_from_tokens() -> None:
    gui_package = Path(workspace_module.__file__).parent
    for source in gui_package.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert not re.search(r"border-radius:\s*\d", text), source
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "drawRoundedRect"
            ):
                assert not any(isinstance(arg, ast.Constant) for arg in node.args[-2:])
    css = application_stylesheet(LIGHT_TOKENS)
    assert DEFAULT_LAYOUT_TOKENS.control_radius == 8
    assert DEFAULT_LAYOUT_TOKENS.panel_radius == 12
    assert "border-radius: 8px" in css
    assert "border-radius: 12px" in css


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_primary_control_contrast_in_manual_fit_and_mask(
    case: Case, appearance: Appearance
) -> None:
    def luminance(color: QColor) -> float:
        def linear(channel: float) -> float:
            return (
                channel / 12.92
                if channel <= 0.04045
                else ((channel + 0.055) / 1.055) ** 2.4
            )

        return (
            0.2126 * linear(color.redF())
            + 0.7152 * linear(color.greenF())
            + 0.0722 * linear(color.blueF())
        )

    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        window.show_manual_fit(case.project, case.sample)
        _set_runnable_background(window)
        manual_button = window.manual_fit_editor.run_button
        tokens = tokens_for(controller.current_scheme)
        for button in (manual_button, window.mask_save_button):
            if button is window.mask_save_button:
                _dirty_mask(window)
                assert manual_button.property("primary") is False
            assert button.isVisible() and button.isEnabled()
            assert button.property("primary") is True
            QTest.mouseMove(window.workspace.tree)
            QApplication.processEvents()
            image = button.grab().toImage()
            assert image.pixelColor(10, button.height() // 2) == QColor(
                tokens.primary_fill
            )
        css = application_stylesheet(tokens)
        colors = re.findall(
            r'QToolButton\[primary="true"\][^\n]*\{\s*background: (#[a-f0-9]+);',
            css,
        )
        assert len(colors) == 3
        assert (
            luminance(QColor(colors[0]))
            > luminance(QColor(colors[1]))
            > luminance(QColor(colors[2]))
        )
        for color in colors:
            low, high = sorted(
                (luminance(QColor(color)), luminance(QColor(tokens.primary_text)))
            )
            assert (high + 0.05) / (low + 0.05) >= 4.5
        assert window.close_mask_task("discard")
        assert manual_button.property("primary") is True
    finally:
        window.close_mask_task("discard")
        controller.set_appearance(Appearance.SYSTEM)


@pytest.mark.parametrize("tokens", (LIGHT_TOKENS, DARK_TOKENS), ids=("light", "dark"))
def test_checked_toggles_have_no_border_and_keep_distinct_hover(
    tokens: DesignTokens,
) -> None:
    css = application_stylesheet(tokens)
    rule = re.search(
        r"QPushButton:checked, QToolButton:checked \{\s*background: (#[a-f0-9]+);\s*"
        r"border-color: transparent;",
        css,
    )
    assert rule is not None
    checked = QColor(rule[1])
    if tokens is LIGHT_TOKENS:
        assert checked.red() == checked.green() == checked.blue()
    else:
        assert checked.name() == "#3f474d"
    hover = re.search(
        r"QPushButton:checked:hover:enabled:!pressed,[^{}]*\{\s*"
        r"background: (#[a-f0-9]+);",
        css,
    )
    assert hover is not None and QColor(hover[1]) != checked


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
def test_parameter_grid_lock_tie_and_bounds_are_equal_squares(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    try:
        window.show_manual_fit(case.project, case.sample)
        draft = window._manual_draft
        assert draft is not None
        model = ManualModelState(
            lorentzians=tuple(
                ManualLorentzianState(
                    ManualParameterIntent(1.0),
                    ManualParameterIntent(0.5),
                    center=ManualParameterIntent(0.0, -0.5, 0.5),
                )
                for _ in range(2)
            )
        )
        window._manual_draft = draft.with_model(0, model)
        window._refresh_manual_fit()
        editor = window.manual_fit_editor
        centers = [
            ref
            for ref in model.parameter_references()
            if ref.family is ParameterFamily.CENTER
        ]
        for reference in centers:
            chain = editor.parameter_controls[reference].chain
            assert chain is not None
            chain.click()
        controls = editor.parameter_controls[centers[0]]
        tie, lock, bounds = controls.chain, controls.fixed, controls.bounds_enabled
        assert tie is not None
        QTest.mouseMove(window.workspace.tree)
        window.workspace.tree.setFocus()
        QApplication.processEvents()
        assert tie.isChecked() and bounds.isChecked() and not lock.isChecked()
        size = controls.current.height()
        assert tie.size() == lock.size() == bounds.size() == QSize(size, size)
        assert tie.x() == bounds.x() and tie.y() == lock.y()
        point = QPoint(2, size // 2)
        assert tie.grab().toImage().pixelColor(
            point
        ) == bounds.grab().toImage().pixelColor(point)
        assert tie.grab().toImage().pixelColor(point).alpha() == 255
        assert lock.grab().toImage().pixelColor(point).alpha() == 0
    finally:
        controller.set_appearance(Appearance.SYSTEM)
