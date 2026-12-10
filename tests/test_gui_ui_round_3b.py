"""Owner-facing Round 3b checks for plot rendering, navigation and copy."""

from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib import rcParams
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection, PathCollection
from matplotlib.colors import LogNorm, to_hex, to_rgb, to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage, QPainter, QTextDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
)
from test_gui_canvas_gestures import _move, _paint, _position, _press, _release
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_manual_fit import _transfer_metadata

from ezqens.domain import DiagnosticSeverity, ImportDiagnostic
from ezqens.gui import path_display, project_menu
from ezqens.gui.dataset_view import _draw_mask_overlay_column
from ezqens.gui.icons import IconName
from ezqens.gui.main_window import MainWindow
from ezqens.gui.manual_fit_all_q import FitAllQTransferDialog, TransferDefaultsStore
from ezqens.gui.q_dependence import ParameterViewer
from ezqens.gui.scientific_canvas import (
    SCIENTIFIC_BACKGROUND_COLOR,
    SCIENTIFIC_TOTAL_FIT_COLOR,
)
from ezqens.gui.theme import Appearance, tokens_for
from ezqens.workflow import ManualComponentKind, run_single_q_auto_fit


def _check_fit_artists(axes: Axes) -> None:
    dpi = axes.figure.dpi / axes.figure.canvas.device_pixel_ratio
    measured = next(
        item for item in axes.containers if isinstance(item, ErrorbarContainer)
    )
    data, caps, bars = measured.lines
    assert data.get_color() == "#3a3a38"
    assert data.get_alpha() == 0.5
    assert data.get_markersize() * dpi / 72 == pytest.approx(5)
    assert all(
        np.array_equal(np.asarray(bar.get_colors())[0], to_rgba("#3a3a38", 0.5))
        for bar in bars
    )
    fit = next(
        line for line in axes.lines if line.get_color() == SCIENTIFIC_TOTAL_FIT_COLOR
    )
    assert fit.get_zorder() > data.get_zorder()
    assert fit.get_linewidth() * dpi / 72 == pytest.approx(2.0)
    assert fit.get_linestyle() == "-"
    components = [
        line
        for line in axes.lines
        if line.get_linestyle() == "--" and line.get_transform() is axes.transData
    ]
    assert components
    grid = max(axes.xaxis.get_zorder(), axes.yaxis.get_zorder())
    assert all(
        grid < artist.get_zorder() < data.get_zorder() for artist in (*caps, *bars)
    )
    assert all(
        data.get_zorder() < line.get_zorder() < fit.get_zorder() for line in components
    )
    assert all(
        line.get_linewidth() * dpi / 72 == pytest.approx(1.8) for line in components
    )


def test_mask_data_is_above_shading_and_below_curves(case: Case) -> None:
    case.fit()
    window = case.window
    view = window.dataset_view
    window.enter_mask_task()
    view.mask_boundary_value_requested.emit(0, "left", "-1")
    axes = view.spectrum_axes
    assert axes is not None
    _check_fit_artists(axes)
    (excluded,) = [
        artist for artist in axes.collections if isinstance(artist, PathCollection)
    ]
    assert view._mask_inspection_spans
    assert all(
        span.get_zorder() < excluded.get_zorder()
        for span in view._mask_inspection_spans
    )
    assert axes.xaxis.get_zorder() < excluded.get_zorder()
    (measured,) = [
        item for item in axes.containers if isinstance(item, ErrorbarContainer)
    ]
    assert all(excluded.get_zorder() < bar.get_zorder() for bar in measured.lines[2])
    fit = next(
        line for line in axes.lines if line.get_color() == SCIENTIFIC_TOTAL_FIT_COLOR
    )
    assert view._boundary_handle_artists
    assert all(
        handle.get_zorder() > fit.get_zorder()
        for handle in view._boundary_handle_artists.values()
    )
    for tool, preview_name in (
        (window.mask_rectangle_button, "_mask_preview_rectangle"),
        (window.mask_lasso_button, "_mask_preview_line"),
    ):
        tool.click()
        _paint(view.canvas)
        axes = view.spectrum_axes
        assert axes is not None
        start = _position(view.canvas, axes, 0.6, 0.6)
        _press(view.canvas, start)
        try:
            preview = getattr(view, preview_name)
            assert preview is not None and preview.get_zorder() > fit.get_zorder()
        finally:
            _release(view.canvas, start)


@pytest.mark.parametrize("figure_dpi", [100, 125])
def test_fitted_styles_shared_with_autofit_and_svg(
    case: Case, tmp_path: Path, figure_dpi: int
) -> None:
    window = case.window
    view = window.dataset_view
    view.canvas.figure.set_dpi(figure_dpi)
    case.fit()
    assert view.canvas.figure.dpi == figure_dpi
    assert view.spectrum_axes is not None
    _check_fit_artists(view.spectrum_axes)
    assert view.standardized_residual_line is not None
    assert view.standardized_residual_line.get_color() == "#3a3a38"

    destination = tmp_path / "spectrum.svg"
    with patch("ezqens.gui.export_gui.choose_save_path", return_value=destination):
        window._save_displayed_figure("spectrum")
    svg = destination.read_text(encoding="utf-8")
    assert SCIENTIFIC_TOTAL_FIT_COLOR in svg and "#3a3a38" in svg
    assert (
        svg.index("stroke: #e8e8e8")
        < svg.index("stroke: #3a3a38")
        < svg.index(f"stroke: {SCIENTIFIC_BACKGROUND_COLOR}")
        < svg.index(f"stroke: {SCIENTIFIC_TOTAL_FIT_COLOR}")
    )
    points = 72 / figure_dpi
    assert (
        f"stroke: {SCIENTIFIC_TOTAL_FIT_COLOR}; stroke-width: {2.0 * points:g}" in svg
    )
    assert f"stroke-width: {1.8 * points:g}" in svg
    assert f"stroke: #3a3a38; stroke-width: {1.5 * points:g}" in svg
    guide_styles = [line for line in svg.splitlines() if "stroke: #bdbdba" in line]
    assert len(guide_styles) == 2
    assert all(
        f"stroke-dasharray: {6 * points:g},{4 * points:g};" in line
        and f"stroke-width: {0.9 * points:g}" in line
        for line in guide_styles
    )

    project = window._workflow_project_for(case.project)
    outcome = run_single_q_auto_fit(project, case.session.draft, 0)
    dialog = window._create_auto_fit_dialog(
        case.project, case.sample, project, case.session.draft, outcome
    )
    try:
        table = {widget.text() for widget in dialog.findChildren(QLabel)}
        assert "No notes for this candidate." in table or any(
            text.startswith("Calculated: ") for text in table
        )
        _check_fit_artists(next(iter(dialog.spectrum_axes_by_candidate.values())))
    finally:
        dialog.reject()
        dialog.deleteLater()


@pytest.mark.parametrize("view_name", ["dataset", "autofit"])
def test_standardized_residual_style(case: Case, view_name: str) -> None:
    dialog = None
    window = case.window
    case.fit()
    if view_name == "dataset":
        axes = window.dataset_view.residual_axes
        residual = window.dataset_view.standardized_residual_line
    else:
        project = window._workflow_project_for(case.project)
        outcome = run_single_q_auto_fit(project, case.session.draft, 0)
        dialog = window._create_auto_fit_dialog(
            case.project, case.sample, project, case.session.draft, outcome
        )
        axes = next(iter(dialog.residual_axes_by_candidate.values()))
        residual = next(
            line for line in axes.lines if line.get_label() == "Std. residual"
        )
    try:
        assert axes is not None and residual is not None
        assert residual.get_color() == "#3a3a38"
        assert residual.get_alpha() == 1.0
        assert residual.get_marker() == "None"
        assert residual.get_linestyle() == "-"
        dpi = axes.figure.dpi / axes.figure.canvas.device_pixel_ratio
        assert residual.get_linewidth() * dpi / 72 == pytest.approx(1.5)
        guides = {
            float(np.asarray(line.get_ydata())[0]): line
            for line in axes.lines
            if line is not residual
        }
        assert set(guides) == {-1.0, 0.0, 1.0}
        zero = guides[0.0]
        assert zero.get_linestyle() == "-"
        grid = axes.get_ygridlines()
        assert grid and all(line.get_visible() for line in grid)

        def darkness(line: Line2D) -> float:
            red, green, blue, alpha = to_rgba(line.get_color(), line.get_alpha())
            white = 1 - alpha
            on_white = (
                white + alpha * red,
                white + alpha * green,
                white + alpha * blue,
            )
            return 1 - _luminance(to_hex(on_white))

        for guide in (guides[-1.0], guides[1.0]):
            assert guide.get_linestyle() == "--"
            assert guide.get_linewidth() * dpi / 72 == pytest.approx(0.9)
            assert residual.get_zorder() > zero.get_zorder() > guide.get_zorder()
            assert (
                darkness(residual)
                > darkness(zero)
                > darkness(guide)
                > max(darkness(line) for line in grid)
            )
    finally:
        if dialog is not None:
            dialog.reject()
            dialog.deleteLater()


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_heatmap_mask_hatching_and_colorbar_follow_mode(
    case: Case, appearance: Appearance, scale: str
) -> None:
    window = case.window
    window._appearance_controller.set_appearance(appearance)
    window.enter_mask_task()
    view = window.dataset_view
    window._exclude_rectangle(0, -0.5, 0.5, 2.5, 3.5, "exclude")
    view.set_heatmap_scale(scale)
    QApplication.processEvents()
    assert view.overview_axes is not None
    (overlay,) = (
        artist
        for artist in view.overview_axes.collections
        if isinstance(artist, PatchCollection)
    )
    assert overlay.get_hatch() == "///"
    np.testing.assert_array_equal(overlay.get_facecolor()[0], to_rgba("#e7e7e3", 0.65))
    np.testing.assert_array_equal(overlay.get_edgecolor()[0], to_rgba("#9c9c96"))
    (colorbar,) = [
        ax for ax in view.overview_canvas.figure.axes if ax is not view.overview_axes
    ]
    assert colorbar.get_yscale() == scale
    assert all(
        isinstance(mesh.norm, LogNorm) is (scale == "log")
        and mesh.get_cmap().name == "jet"
        for mesh in view.overview_meshes
    )
    assert window.save_mask_task()
    assert window.close_mask_task("discard")
    assert view.overview_axes is not None
    (overlay,) = (
        artist
        for artist in view.overview_axes.collections
        if isinstance(artist, PatchCollection)
    )
    assert overlay.get_hatch() == "///"
    np.testing.assert_array_equal(overlay.get_facecolor()[0], to_rgba("#dcdcd8", 0.65))
    np.testing.assert_array_equal(overlay.get_edgecolor()[0], to_rgba("#9c9c96"))


def test_heatmap_mask_composites_fill_and_hatch_separately() -> None:
    figure = Figure(figsize=(3, 1), dpi=144)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    colors = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]])
    axes.imshow(colors, extent=(0, 3, 0, 1), interpolation="nearest")
    axes.set_axis_off()
    _draw_mask_overlay_column(
        axes, (0.0, 3.0), np.array([0.0, 1.0]), np.array([True, True]), color="#dcdcd8"
    )
    canvas.draw()  # type: ignore[no-untyped-call]

    rgba = canvas.buffer_rgba()  # type: ignore[no-untyped-call]
    image = np.asarray(rgba)[:, :, :3].astype(int)
    fill = np.array([220, 220, 216])
    hatch = np.array([156, 156, 150])
    for column, color in enumerate(colors[0]):
        pixels = image[10:-10, column * 144 + 10 : (column + 1) * 144 - 10]
        blended = 0.65 * fill + 0.35 * color
        assert np.any(np.all(np.abs(pixels - blended) <= 1, axis=-1))
        assert np.any(np.all(pixels == hatch, axis=-1))


def _luminance(color: str) -> float:
    return sum(
        weight
        * (
            channel / 12.92
            if channel <= 0.04045
            else ((channel + 0.055) / 1.055) ** 2.4
        )
        for channel, weight in zip(to_rgb(color), (0.2126, 0.7152, 0.0722), strict=True)
    )


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
def test_warning_header_and_stage_actions(case: Case, appearance: Appearance) -> None:
    window = case.window
    controller = window._appearance_controller
    controller.set_appearance(appearance)
    source = case.sample.dataset
    warning = ImportDiagnostic(
        "synthetic", DiagnosticSeverity.WARNING, "Synthetic note"
    )
    warned = replace(source, diagnostics=(warning,))
    missing = replace(
        warned,
        q_bins=None,
        spectra=tuple(
            replace(spectrum, energy_unit="unknown") for spectrum in warned.spectra
        ),
    )
    for complete, dataset in ((False, missing), (True, warned)):
        row = window.workspace.add_dataset(case.project, dataset)
        assert window.open_dataset(case.project, row)
        QApplication.processEvents()
        view = window.dataset_view
        label = view.metadata_status_label
        assert label.text() == "1 warning"
        assert label.y() >= view.navigation_widget.geometry().bottom()
        assert view.overview_toggle_button.width() == view.navigation_widget.width()
        assert window.assign_q_button.isVisible() is not complete
        assert window.set_units_button.isVisible() is not complete
        assert (window.assign_q_button.x() < window.set_units_button.x()) or complete
        tokens = tokens_for(controller.current_scheme)
        expected = tokens.metadata_warning if complete else tokens.danger
        from PySide6.QtGui import QPalette

        assert label.palette().color(QPalette.ColorRole.WindowText).name() == expected
        low, high = sorted((_luminance(expected), _luminance(tokens.surface_central)))
        assert (high + 0.05) / (low + 0.05) >= 4.5
        if not complete:
            window.assign_q_button.click()
            assert view.q_editor.isVisible()
            window.set_units_button.click()
            from ezqens.gui.units_editor import SourceUnitsDialog

            dialog = window.findChild(SourceUnitsDialog)
            assert dialog is not None and dialog.isVisible()
            dialog.reject()


def test_empty_workspace_switches_from_welcome_to_import_line(case: Case) -> None:
    window = MainWindow(export_settings=case.settings)
    window.show()
    try:
        QApplication.processEvents()
        assert window.empty_welcome.isVisible()
        assert window.inspector_button.isVisible() and window.inspector.isHidden()
        assert (
            window.central_header.width() - window.inspector_button.geometry().right()
            <= 12
        )
        (wordmark,) = window.empty_welcome.findChildren(QLabel)
        assert wordmark.accessibleName() == "ezQENS v1.0"
        document = QTextDocument()
        document.setHtml(wordmark.text())
        assert document.blockCount() == 1
        fragments = document.begin().begin()
        sizes: dict[str, int] = {}
        while not fragments.atEnd():
            fragment = fragments.fragment()
            if text := fragment.text().strip():
                font = fragment.charFormat().font()
                assert font.bold()
                sizes[text] = font.pixelSize()
            fragments += 1
        assert sizes == {"ezQENS": 28, "v1.0": 16}
        window.workspace.new_project()
        assert not window.empty_welcome.isVisible()
        assert window.empty_dataset_message.isVisible()
        assert window.empty_dataset_message.text() == (
            "Import data or select a dataset in the Workspace"
        )
    finally:
        window.close()


@pytest.mark.parametrize(
    ("appearance", "color"),
    [(Appearance.LIGHT, "#d6d6d1"), (Appearance.DARK, "#3f3f3c")],
)
def test_welcome_wordmark_renders_both_parts_in_watermark_color(
    case: Case, appearance: Appearance, color: str
) -> None:
    case.window.hide()
    window = MainWindow(export_settings=case.settings)
    window._appearance_controller.set_appearance(appearance)
    window.show()
    try:
        QApplication.processEvents()
        wordmark = window.findChild(QLabel, "welcomeWordmark")
        assert wordmark is not None and wordmark.isVisible()
        assert wordmark.palette().windowText().color().name() == color
        image = wordmark.grab().toImage()
        # The wordmark begins at the left and the version is at the right edge.
        for columns in (
            range(image.width() // 2),
            range(3 * image.width() // 4, image.width()),
        ):
            assert any(
                image.pixelColor(x, y).name() == color
                for x in columns
                for y in range(image.height())
            )
    finally:
        window.close()


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
def test_welcome_entries_are_compact_visible_links(
    case: Case, appearance: Appearance
) -> None:
    case.window.hide()
    case.settings.setValue("project/recent", ["/synthetic/recent.ezqens"])
    window = MainWindow(export_settings=case.settings)
    window._appearance_controller.set_appearance(appearance)
    window.resize(780, 560)
    window.move(0, 0)
    window.show()
    window.activateWindow()
    try:
        QApplication.processEvents()
        open_button, recent = window.empty_welcome.findChildren(QToolButton)
        assert open_button.text() == "Open Project…"
        assert recent.text() == "Open Recent"
        assert getattr(open_button, "leading_icon", None) is IconName.FOLDER_OPEN
        assert getattr(recent, "leading_icon", None) is IconName.CLOCK
        assert getattr(recent, "trailing_icon", None) is IconName.CHEVRON_DOWN
        group = open_button.parentWidget()
        assert group is not None and group is recent.parentWidget()
        (wordmark,) = window.empty_welcome.findChildren(QLabel)
        assert group.y() - wordmark.geometry().bottom() - 1 == 24
        assert (
            abs(group.geometry().center().x() - wordmark.geometry().center().x()) <= 1
        )
        assert open_button.x() == recent.x()
        assert recent.y() - open_button.geometry().bottom() - 1 == 6
        assert open_button.size() == recent.size()
        assert recent.width() == max(
            open_button.sizeHint().width(), recent.sizeHint().width()
        )
        assert recent.cursor().shape() is Qt.CursorShape.PointingHandCursor
        recent.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        idle = recent.grab().toImage()
        recent.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
        hover = recent.grab().toImage()
        assert hover != idle
        tokens = tokens_for(window._appearance_controller.current_scheme)
        gap = QPoint(20, idle.height() // 2)
        assert hover.pixelColor(gap).name() == tokens.workspace_hover
        assert idle.pixelColor(gap).name() != tokens.workspace_hover
        assert hover.pixelColor(0, 0) == idle.pixelColor(0, 0)
        recent.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        open_button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(open_button, Qt.Key.Key_Tab)
        assert recent.hasFocus()
        assert recent.grab().toImage() != idle
    finally:
        window.close()


def test_welcome_inline_recent_preserves_geometry_and_keyboard_navigation(
    case: Case,
) -> None:
    case.window.hide()
    paths = ["/A.ezqens", "/B.ezqens"]
    case.settings.setValue("project/recent", paths)
    window = MainWindow(export_settings=case.settings)
    window.move(0, 0)
    window.show()
    try:
        entry = window.empty_recent_button
        recent = window.empty_recent_list
        frame = recent.parentWidget()
        assert frame is not None
        group = window.empty_welcome
        central = window.empty_workspace
        (wordmark,) = group.findChildren(QLabel)
        open_button, _ = group.findChildren(QToolButton)

        for window_size in ((780, 560), (1280, 800)):
            window.resize(*window_size)
            QApplication.processEvents()
            origin = group.mapTo(central, QPoint())
            centre = origin.y() + group.height() / 2
            assert centre / central.height() == pytest.approx(0.38, abs=0.005)
            assert not recent.isVisible()
            assert entry.menu() is None

            entry.setFocus(Qt.FocusReason.TabFocusReason)
            QTest.keyClick(entry, Qt.Key.Key_Return)
            QApplication.processEvents()
            assert entry.isChecked() and recent.isVisible()
            assert group.mapTo(central, QPoint()) == origin
            wordmark_bottom = wordmark.mapTo(central, QPoint(0, wordmark.height())).y()
            entry_top = open_button.mapTo(central, QPoint()).y()
            recent_top = frame.mapTo(central, QPoint()).y()
            entry_bottom = entry.mapTo(central, QPoint(0, entry.height())).y()
            assert recent_top - entry_bottom == entry_top - wordmark_bottom == 24
            assert (
                abs(frame.geometry().center().x() - group.geometry().center().x()) <= 1
            )
            assert frame.sizeHint().width() < entry.width() == frame.width()
            assert frame.rect().contains(recent.geometry())
            assert recent.geometry().left() > 0
            assert recent.visualItemRect(recent.item(0)).height() == entry.height()

            QTest.keyClick(entry, Qt.Key.Key_Down)
            assert recent.hasFocus() and recent.currentRow() == 0
            QTest.keyClick(recent, Qt.Key.Key_Down)
            assert recent.currentRow() == 1
            QTest.keyClick(recent, Qt.Key.Key_Up)
            assert recent.currentRow() == 0
            with patch.object(window, "open_project") as open_project:
                QTest.keyClick(recent, Qt.Key.Key_Return)
                open_project.assert_called_once_with(Path(paths[0]), recent=True)
            QTest.keyClick(recent, Qt.Key.Key_Escape)
            assert not entry.isChecked() and not recent.isVisible()
            assert entry.hasFocus()
            assert group.mapTo(central, QPoint()) == origin
            QTest.keyClick(entry, Qt.Key.Key_Space)
            assert recent.isVisible()
            QTest.keyClick(entry, Qt.Key.Key_Space)
            assert not recent.isVisible()
    finally:
        window.close()


@pytest.mark.parametrize("platform_name", ["darwin", "linux", "win32"])
def test_recent_uses_platform_home_display_and_full_tooltips(
    case: Case, monkeypatch: pytest.MonkeyPatch, platform_name: str
) -> None:
    monkeypatch.setattr(path_display, "platform", platform_name)
    home = Path("/Synthetic/home").absolute()
    monkeypatch.setattr(Path, "home", lambda: home)
    path = str(home / "Beam & Time" / "Result.ezqens")
    outside = str(home.with_name("home-other") / "Other.ezqens")
    case.settings.setValue("project/recent", [path, outside])
    window = case.window
    window._refresh_recent_projects()
    actions = [
        action
        for action in window.open_recent_menu.actions()
        if not action.isSeparator()
    ]
    display = path if platform_name == "win32" else "~/Beam & Time/Result.ezqens"
    assert actions[0].text() == display.replace("&", "&&")
    assert actions[1].text() == outside
    assert actions[0].toolTip() == path
    assert window.open_recent_menu.toolTipsVisible()
    recent = window.empty_recent_list
    assert recent.item(0).text() == display
    assert recent.item(0).toolTip() == path
    with patch.object(window, "open_project") as open_project:
        actions[0].trigger()
        open_project.assert_called_once_with(Path(path), recent=True)


@pytest.mark.parametrize(
    ("appearance", "width", "filename_color"),
    [(Appearance.LIGHT, 780, "#5f5e5a"), (Appearance.DARK, 1280, "#b4b4ae")],
)
def test_inline_recent_caps_width_preserves_name_and_paints_two_tones(
    case: Case, appearance: Appearance, width: int, filename_color: str
) -> None:
    case.window.hide()
    name = "Final spectrum.ezqens"
    long_path = "/Synthetic/" + "Long sample directory/" * 12 + name
    short_path = "/Synthetic/Sample.ezqens"
    case.settings.setValue("project/recent", [long_path, short_path])
    window = MainWindow(export_settings=case.settings)
    window._appearance_controller.set_appearance(appearance)
    window.resize(width, 560)
    window.move(0, 0)
    window.show()
    try:
        QApplication.processEvents()
        entry = window.empty_recent_button
        recent = window.empty_recent_list
        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert recent.isVisible()
        frame = recent.parentWidget()
        assert frame is not None
        assert frame.width() == min(560, int(0.7 * window.central_workspace.width()))
        assert recent.width() < frame.width()
        window.resize(980 if width == 780 else 780, 560)
        QApplication.processEvents()
        assert frame.width() == min(560, int(0.7 * window.central_workspace.width()))
        border = frame.grab().toImage()
        assert (
            border.pixelColor(border.width() // 2, 0).name()
            == tokens_for(window._appearance_controller.current_scheme).border_subtle
        )
        long_row = recent.item(0)
        expected_tooltip = (
            str(Path(long_path).absolute()) if sys.platform == "win32" else long_path
        )
        assert long_row.toolTip() == expected_tooltip
        rect = recent.visualItemRect(long_row)
        folder, filename = project_menu.recent_row_parts(
            long_row.text(), recent.fontMetrics(), rect.width() - 12
        )
        assert "…" in folder and filename == name
        assert (
            recent.fontMetrics().horizontalAdvance(folder + filename)
            <= rect.width() - 12
        )
        image = recent.viewport().grab(rect).toImage()
        pixels = {
            image.pixelColor(x, y).name()
            for x in range(image.width())
            for y in range(image.height())
        }
        assert {
            filename_color,
            tokens_for(window._appearance_controller.current_scheme).text_muted,
        } <= pixels
        assert recent.item(2).text() == "Clear Menu"

        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        assert not recent.isVisible()
        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        QTest.mouseClick(
            recent.viewport(),
            Qt.MouseButton.LeftButton,
            pos=recent.visualItemRect(recent.item(2)).center(),
        )
        assert not entry.isEnabled() and not recent.isVisible()
        assert window._recent_projects() == []
    finally:
        window.close()


def test_recent_entry_clears_the_keyboard_ring_on_mouse_click(case: Case) -> None:
    case.window.hide()
    case.settings.setValue("project/recent", ["/synthetic/Example.ezqens"])
    window = MainWindow(export_settings=case.settings)
    window.show()
    try:
        QApplication.processEvents()
        open_button, entry = window.empty_welcome.findChildren(QToolButton)
        open_button.setFocus(Qt.FocusReason.TabFocusReason)
        entry.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        idle = entry.grab().toImage()
        QTest.keyClick(open_button, Qt.Key.Key_Tab)
        assert entry.hasFocus()
        assert entry.grab().toImage() != idle
        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        assert window.empty_recent_list.isVisible()
        QTest.mouseClick(entry, Qt.MouseButton.LeftButton)
        assert not window.empty_recent_list.isVisible()
        QApplication.processEvents()
        entry.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        assert entry.grab().toImage() == idle
    finally:
        window.close()


def test_inspector_toggle_survives_close_project(case: Case) -> None:
    window = case.window
    assert window.inspector.isHidden()
    window.inspector_button.click()
    assert window.inspector.isVisible()
    with patch.object(window, "_maybe_save_project", return_value=True):
        window.close_project_action.trigger()
    assert not window.workspace.projects
    assert window.inspector.isHidden()
    assert window.inspector_button.isVisible() and window.inspector_button.isEnabled()
    window.inspector_button.click()
    assert window.inspector.isVisible()
    project = window.workspace.new_project()
    sample = window.workspace.add_dataset(project, case.sample.dataset)
    assert window.open_dataset(project, sample)
    assert window.inspector.isVisible()
    window.inspector_button.click()
    assert window.inspector.isHidden()
    assert window.open_dataset(project, sample)
    assert window.inspector.isHidden()


def test_marker_key_is_hidden_without_points(case: Case) -> None:
    viewer = ParameterViewer(case.window)
    viewer.show()
    try:
        viewer._draw()
        assert viewer.flagged_marker_legend.isHidden()
        assert viewer.uncertainty_marker_legend.isHidden()
    finally:
        viewer.close()
        viewer.deleteLater()


def test_transfer_dialog_separates_units_and_uses_copy_terms(case: Case) -> None:
    case.fit()
    model = case.session.draft.setup(0).model
    assert model is not None
    dialog = FitAllQTransferDialog(
        model,
        case.window,
        metadata=_transfer_metadata(model),
        defaults=TransferDefaultsStore(case.settings),
    )
    try:
        labels = {widget.text() for widget in dialog.findChildren(QLabel)}
        assert {"Settings to Copy", "Unit", "Chain", "None"} <= labels
        assert "Copy All" == dialog.transfer_all_button.text()
        assert "Save as Default" == dialog.save_defaults_button.text()
        for row in dialog.rows.values():
            assert "meV" not in row.fixed.text() + row.bounds.text()
            assert "counts" not in row.fixed.text() + row.bounds.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_provisional_lorentzian_uses_light_gray_during_drag(case: Case) -> None:
    case.fit()
    window = case.window
    view = window.dataset_view
    window._begin_manual_component_interaction(ManualComponentKind.LORENTZIAN)
    _paint(view.canvas)
    axes = view.spectrum_axes
    assert axes is not None
    _press(view.canvas, _position(view.canvas, axes, 0.53, 0.65))
    _paint(view.canvas)
    axes = view.spectrum_axes
    assert axes is not None
    _move(view.canvas, _position(view.canvas, axes, 0.72, 0.56))
    assert view._manual_pending_evaluation is not None
    axes = view.spectrum_axes
    assert axes is not None
    gray = [line for line in axes.lines if line.get_color() == "#b0b0ad"]
    assert {line.get_linestyle() for line in gray} == {"-", "--"}
    QTest.keyClick(view.canvas, Qt.Key.Key_Escape)


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
def test_method_keyboard_focus_has_one_selection_pill(
    case: Case,
    appearance: Appearance,
) -> None:
    window = case.window
    window._appearance_controller.set_appearance(appearance)
    tree = window.workspace.tree
    bins = case.sample.dataset.q_bins
    assert bins is not None
    method = window.workspace.save_q_method(case.project, bins, name="Synthetic Method")
    (row,) = tree.findItems(
        method.name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive
    )
    tree.setCurrentItem(row)
    row.setSelected(True)
    tree.scrollToItem(row)
    tree.setFocus()
    QApplication.processEvents()
    assert tree.hasFocus()
    rect = tree.visualItemRect(row)
    image = tree.viewport().grab().toImage()
    ratio = image.devicePixelRatio()

    def sample(x: int, y: int) -> str:
        return image.pixelColor(round(x * ratio), round(y * ratio)).name()

    left = rect.top() + rect.height() // 2
    assert sample(3, left) == tree.selection_background.name()
    # The viewport's transparent edge must not pick up a second selected shape.
    edge = image.pixelColor(0, round(left * ratio))
    assert edge.alpha() == 0 or edge.name() != tree.selection_background.name()


def test_workspace_keeps_pressed_and_focus_state_out_of_native_paint(
    case: Case,
) -> None:
    tree = case.window.workspace.tree
    index = tree.indexFromItem(case.row(case.sample))
    option = QStyleOptionViewItem()
    option.state = (
        QStyle.StateFlag.State_Sunken
        | QStyle.StateFlag.State_HasFocus
        | QStyle.StateFlag.State_KeyboardFocusChange
    )
    image = QImage(tree.viewport().size(), QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    try:
        with patch.object(QTreeWidget, "drawRow") as draw_row:
            tree.drawRow(painter, option, index)
        with patch.object(QStyledItemDelegate, "paint") as draw_item:
            case.window.workspace.item_delegate.paint(painter, option, index)
    finally:
        painter.end()
    assert not draw_row.call_args.args[1].state & option.state
    assert not draw_item.call_args.args[1].state & option.state


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
def test_workspace_row_states_and_mouse_press(
    case: Case, appearance: Appearance
) -> None:
    window = case.window
    window._appearance_controller.set_appearance(appearance)
    tree = window.workspace.tree
    other = window.workspace.add_dataset(case.project, case.sample.dataset)
    bins = case.sample.dataset.q_bins
    assert bins is not None
    method = window.workspace.save_q_method(case.project, bins, name="Selected Method")
    (selected,) = tree.findItems(
        method.name, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive
    )
    loaded = case.row(case.sample)
    hovered = case.row(other)
    tree.setCurrentItem(selected)
    tree.setFocus()

    def row_color(item: QTreeWidgetItem) -> str:
        rect = tree.visualItemRect(item)
        pixmap = tree.viewport().grab()
        ratio = pixmap.devicePixelRatio()
        return (
            pixmap.toImage()
            .pixelColor(round(4 * ratio), round(rect.center().y() * ratio))
            .name()
        )

    def move_to(item: QTreeWidgetItem) -> None:
        QTest.mouseMove(tree.viewport(), tree.visualItemRect(item).center())
        QApplication.processEvents()

    idle_color = row_color(hovered)
    move_to(hovered)
    hover_color = row_color(hovered)
    expected_hover = "#e3e3df" if appearance is Appearance.LIGHT else "#373735"
    assert hover_color == expected_hover
    tokens = tokens_for(window._appearance_controller.current_scheme)
    assert hover_color != tokens.surface_sidebar
    if appearance is Appearance.LIGHT:
        assert _luminance(hover_color) > _luminance(tree.selection_background.name())
    assert (
        len(
            {
                idle_color,
                hover_color,
                tree.selection_background.name(),
                tree.active_background.name(),
            }
        )
        == 4
    )
    move_to(loaded)
    assert row_color(loaded) == tree.active_background.name()
    move_to(selected)
    assert row_color(selected) == tree.selection_background.name()
    rect = tree.visualItemRect(selected)
    before = tree.viewport().grab().toImage()
    QTest.mousePress(tree.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    try:
        QApplication.processEvents()
        assert tree.viewport().grab().toImage() == before
    finally:
        QTest.mouseRelease(
            tree.viewport(), Qt.MouseButton.LeftButton, pos=rect.center()
        )
    tree.setCurrentItem(loaded)
    move_to(loaded)
    assert row_color(loaded) == tree.active_background.name()


def test_heatmap_units_can_render_cjk_with_installed_plot_fallback(case: Case) -> None:
    families = rcParams["font.family"]
    assert list(families[:3]) == ["Arial", "Helvetica", "DejaVu Sans"]
    if len(families) <= 3:
        pytest.skip("No CJK font in the Matplotlib fallback list")
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    figure.add_subplot().set_ylabel("Intensity (日本語)")
    with warnings.catch_warnings(record=True) as seen:
        canvas.draw()  # type: ignore[no-untyped-call]
    assert not [item for item in seen if "missing from font" in str(item.message)]
