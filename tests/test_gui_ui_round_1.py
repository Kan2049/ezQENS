"""Desktop appearance, fitting presentation, and synchronous action feedback."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from conftest import mock_save_panel
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap, QRegion
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QStyle,
    QStyleOptionButton,
    QStyleOptionFrame,
    QStyleOptionToolButton,
    QToolButton,
    QWidget,
)
from test_gui_autofit_result_lifecycle import LifecycleProblem, _dialog
from test_gui_autofit_result_lifecycle import lifecycle_source as lifecycle_source
from test_gui_autofit_result_lifecycle import problem as problem
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_manual_fit import (
    _resolution,
    _sample,
    _transfer_metadata,
    _transfer_model,
)

import ezqens.gui.export_gui as exports
import ezqens.gui.main_window as gui
import ezqens.gui.scientific_canvas as canvas_style
from ezqens.domain import QBins, SourceMetadata
from ezqens.fitting import ELASTIC_COMPONENT, ComponentCurve, ModelEvaluation
from ezqens.gui import MainWindow, create_application
from ezqens.gui.auto_fit import AutoFitCandidateDialog
from ezqens.gui.dataset_view import ReducedDatasetView
from ezqens.gui.dialogs import show_message_dialog
from ezqens.gui.export_gui import ExportFile, ExportTarget, save_figure, write_exports
from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.manual_fit import CompactNumberEdit
from ezqens.gui.manual_fit_all_q import (
    FitAllQTransferDialog,
    TransferDefaultsStore,
    _bounds_text,
    _fixed_text,
    _TransferConflictDialog,
)
from ezqens.gui.q_editor import _range_preview
from ezqens.gui.q_rebin import QRebinDialog
from ezqens.gui.scientific_canvas import (
    SCIENTIFIC_MEASURED_COLOR,
    SCIENTIFIC_TOTAL_FIT_COLOR,
)
from ezqens.gui.theme import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    Appearance,
    ColorScheme,
    DesignTokens,
    application_stylesheet,
)
from ezqens.gui.units_editor import SourceUnitsDialog
from ezqens.workflow import (
    TransferCategory,
    TransferConflict,
    TransferConflictTarget,
    TransferItemKey,
    open_project,
    run_and_adopt_manual_fit,
    save_project,
)


@pytest.mark.parametrize("os_scheme", [Qt.ColorScheme.Light, Qt.ColorScheme.Dark])
def test_appearance_requests_qt_scheme_and_restores_system(
    case: Case, monkeypatch: pytest.MonkeyPatch, os_scheme: Qt.ColorScheme
) -> None:
    controller = case.window._appearance_controller
    hints = controller.application.styleHints()
    applied: list[ColorScheme] = []
    calls: list[Qt.ColorScheme] = []
    original = hints.setColorScheme

    def request(scheme: Qt.ColorScheme) -> None:
        calls.append(scheme)
        original(scheme)
        hints.colorSchemeChanged.emit(os_scheme)

    controller.theme_changed.connect(applied.append)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(hints, "setColorScheme", request)
            patch.setattr(hints, "colorScheme", lambda: os_scheme)
            for appearance, tokens in (
                (Appearance.LIGHT, LIGHT_TOKENS),
                (Appearance.DARK, DARK_TOKENS),
            ):
                controller.set_appearance(appearance)
                colors: list[tuple[str, str]] = []

                def inspect(result: list[tuple[str, str]] = colors) -> None:
                    prompt = QApplication.activeModalWidget()
                    assert prompt is not None
                    label = prompt.findChild(QLabel, "ezqensDialogMessage")
                    assert label is not None
                    result.append(
                        (
                            prompt.palette().color(QPalette.ColorRole.Window).name(),
                            label.palette().color(QPalette.ColorRole.WindowText).name(),
                        )
                    )
                    prompt.close()

                QTimer.singleShot(0, inspect)
                show_message_dialog(case.window, "Project", "Save changes?")
                assert colors == [(tokens.surface, tokens.text_secondary)]
            controller.set_appearance(Appearance.SYSTEM)
            assert calls == [
                Qt.ColorScheme.Light,
                Qt.ColorScheme.Dark,
                Qt.ColorScheme.Unknown,
            ]
            assert applied == [
                ColorScheme.LIGHT,
                ColorScheme.DARK,
                ColorScheme.DARK
                if os_scheme is Qt.ColorScheme.Dark
                else ColorScheme.LIGHT,
            ]
    finally:
        controller.theme_changed.disconnect(applied.append)
        controller.set_appearance(Appearance.SYSTEM)


@pytest.mark.parametrize("tokens", [LIGHT_TOKENS, DARK_TOKENS])
def test_control_state_layers_are_distinct(tokens: DesignTokens) -> None:
    stylesheet = application_stylesheet(tokens)
    colors = []
    for state in ("hover", "pressed", "checked"):
        rule = re.search(
            rf"QPushButton:{state}, QToolButton:{state} \{{\s*"
            r"background: (#[a-f0-9]+);",
            stylesheet,
        )
        assert rule
        colors.append(rule[1])
    assert len({*colors, tokens.surface}) == 4


@pytest.mark.parametrize("value", [-1.2345e-05, 0.0058, 1e-06, 123456.7])
def test_inspector_number_has_room_for_its_formatted_value(
    case: Case, value: float
) -> None:
    field = CompactNumberEdit(value)
    field.setParent(case.window.inspector)
    field.setStyleSheet("padding: 2px 3px; border: 1px solid gray")
    field.resize(field.minimumWidth(), field.sizeHint().height())
    option = QStyleOptionFrame()
    field.initStyleOption(option)
    drawable = field.style().subElementRect(
        QStyle.SubElement.SE_LineEditContents, option, field
    )
    assert field.precise_value() == value
    assert drawable.width() >= field.fontMetrics().horizontalAdvance(field.text()) + 4


def test_header_tracks_sample_stage_and_opens_parameters(tmp_path: Path) -> None:
    app = create_application()
    window = MainWindow(
        export_settings=QSettings(
            str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat
        )
    )
    window.show()

    def visible() -> tuple[bool, ...]:
        return tuple(
            not button.isHidden()
            for button in (
                window.apply_resolution_button,
                window.auto_fit_button,
                window.inspector_button,
                window.parameter_viewer_button,
            )
        )

    assert visible() == (False, False, True, False)
    project = window.workspace.new_project()
    sample = window.workspace.add_dataset(project, _sample())
    assert window.open_dataset(project, sample)
    assert visible() == (True, False, True, False)
    assert (
        not window.apply_resolution_button.isEnabled()
        and window.apply_resolution_button.toolTip()
    )
    resolution = window.workspace.add_dataset(project, _resolution(sample.dataset))
    assert window.apply_resolution_button.isEnabled()
    assert window.apply_resolution_for_sample(project, sample, resolution)
    assert visible() == (False, True, True, False)
    window.inspector_button.click()
    assert window.inspector.isVisible() and window.manual_fit_editor.isVisible()
    Case(window, project, sample, resolution, window._export_settings).fit()
    assert visible() == (False, True, True, True)
    window.close()
    app.processEvents()


def test_manual_and_autofit_use_shared_measured_and_fit_style(
    problem: LifecycleProblem,
) -> None:
    dialog = _dialog(problem, (problem.candidates[1],))
    candidate = problem.candidates[1]
    assert candidate.fit is not None
    spectrum = next(
        ax
        for ax in dialog.preview_canvas.figure.axes
        if any(line.get_label() == "Total fit" for line in ax.lines)
    )
    preview = {line.get_label(): line for line in spectrum.lines}
    measured = next(
        item for item in spectrum.containers if isinstance(item, ErrorbarContainer)
    )
    assert measured.lines[0].get_color() == SCIENTIFIC_MEASURED_COLOR
    assert measured.lines[0].get_linestyle() == "None"
    assert measured.has_yerr
    fit = preview["Total fit"]
    assert fit.get_color() == SCIENTIFIC_TOTAL_FIT_COLOR
    assert all(
        line.get_linewidth() == canvas_style.plot_points(spectrum, 1.8)
        for line in preview.values()
        if line.get_linestyle() == "--"
    )
    view = problem.window.dataset_view
    view.set_manual_fit_result(candidate.fit)
    view.canvas.draw()  # type: ignore[no-untyped-call]
    assert view.spectrum_axes is not None
    lines = view.spectrum_axes.lines
    assert any(line.get_color() == SCIENTIFIC_MEASURED_COLOR for line in lines)
    model = [
        line
        for line in lines
        if line.get_color() == SCIENTIFIC_TOTAL_FIT_COLOR
        or line.get_linestyle() == "--"
    ]
    assert len(model) > 1
    assert all(
        line.get_linewidth() == canvas_style.plot_points(view.spectrum_axes, 1.8)
        for line in model
        if line.get_linestyle() == "--"
    )
    assert fit.get_linewidth() == canvas_style.plot_points(spectrum, 2.0)


def test_energy_tooltip_is_only_set_at_the_label(case: Case) -> None:
    view = case.window.dataset_view
    canvas = view.canvas
    canvas.draw()  # type: ignore[no-untyped-call]
    assert view.spectrum_axes is not None
    label = view.spectrum_axes.xaxis.label.get_window_extent(canvas.get_renderer())  # type: ignore[no-untyped-call]
    assert not canvas.toolTip()
    event = MouseEvent("motion_notify_event", canvas, *label.get_points().mean(axis=0))
    canvas.callbacks.process(event.name, event)
    assert "Double-click the Energy label" in canvas.toolTip()
    bounds = view.spectrum_axes.bbox
    event = MouseEvent("motion_notify_event", canvas, *bounds.get_points().mean(axis=0))
    canvas.callbacks.process(event.name, event)
    assert not canvas.toolTip()


def _assert_busy(window: MainWindow, message: str) -> None:
    cursor = QApplication.overrideCursor()
    assert cursor is not None and cursor.shape() is Qt.CursorShape.WaitCursor
    assert any(
        label.isVisible() and label.text() == message
        for label in window.findChildren(QLabel, "busyFeedback")
    )


def test_wait_cursor_and_label_during_fit_project_and_export(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    observed: list[str] = []

    def fit_busy(*args: object, **kwargs: object) -> object:
        _assert_busy(window, "Fitting…")
        observed.append("fit")
        return run_and_adopt_manual_fit(*args, **kwargs)  # type: ignore[arg-type]

    def save_busy(*args: object, **kwargs: object) -> object:
        _assert_busy(window, "Saving Project…")
        observed.append("save")
        return save_project(*args, **kwargs)  # type: ignore[arg-type]

    def open_busy(*args: object, **kwargs: object) -> object:
        _assert_busy(window, "Opening Project…")
        observed.append("open")
        return open_project(*args, **kwargs)  # type: ignore[arg-type]

    def export_busy(_file: ExportFile, _path: Path) -> None:
        _assert_busy(window, "Exporting…")
        observed.append("export")

    monkeypatch.setattr(gui, "run_and_adopt_manual_fit", fit_busy)
    monkeypatch.setattr(gui, "save_project", save_busy)
    monkeypatch.setattr(gui, "open_project", open_busy)
    path = tmp_path / "roundtrip.ezqens"
    monkeypatch.setattr(window, "_choose_project_destination", lambda _project: path)
    case.fit()
    assert window.save_project(case.project)
    assert window.remove_project(case.project)
    assert window.open_project(path) is not None
    file = ExportFile(ExportTarget(case.project, case.sample), False)
    write_exports(window, (file,), (tmp_path / "sample.dat",), export_busy)
    assert observed == ["fit", "save", "open", "export"]
    assert QApplication.overrideCursor() is None
    assert not any(
        label.isVisible() for label in window.findChildren(QLabel, "busyFeedback")
    )


def test_figure_accepts_dot_png_and_shows_busy_feedback(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".png"
    mock_save_panel(monkeypatch, lambda *_: (str(path), "PNG image (*.png)"))
    errors: list[str] = []
    monkeypatch.setattr(
        exports,
        "show_message_dialog",
        lambda _owner, _title, detail: errors.append(detail),
    )
    figure = Figure()
    original = figure.savefig

    def save_busy(*args: object, **kwargs: object) -> None:
        _assert_busy(case.window, "Saving Figure…")
        original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(figure, "savefig", save_busy)
    save_figure(
        case.window,
        figure,
        "test",
        None,
        case.settings,
        view_is_current=lambda: True,
        fallback_parent=case.window,
    )
    assert not errors
    assert path.read_bytes().startswith(b"\x89PNG")
    assert QApplication.overrideCursor() is None


def test_spectrum_and_mask_draw_discrete_measured_points(case: Case) -> None:
    for mask in (False, True):
        if mask:
            case.window.enter_mask_task()
        axes = case.window.dataset_view.spectrum_axes
        assert axes is not None
        measured = next(
            line for line in axes.lines if line.get_color() == SCIENTIFIC_MEASURED_COLOR
        )
        assert measured.get_linestyle() == "None"
        assert measured.get_marker() != "None"
        assert any(
            isinstance(item, ErrorbarContainer) and item.has_yerr
            for item in axes.containers
        )


@pytest.mark.parametrize("scale", ["linear", "symlog", "log"])
@pytest.mark.parametrize("positive_count", [5, 12])
def test_reset_includes_fitted_curves_in_measured_extent(
    case: Case, scale: str, positive_count: int
) -> None:
    case.fit()
    result = case.session.result_workspace.current_result
    assert result is not None
    fit = result.point(0).fit_result
    assert fit is not None

    measured = np.r_[[-3.0, -2.0], 1e-12, np.arange(10.0, 9.0 + positive_count)]
    energy = np.arange(measured.size, dtype=float)
    spectrum = replace(
        case.sample.dataset.spectra[0],
        energy=energy,
        intensity=measured,
        uncertainty=np.full_like(measured, 4.0),
    )
    view = ReducedDatasetView()
    view.open_dataset(replace(case.sample.dataset, spectra=(spectrum,), q_bins=None))
    view.set_y_scale(scale)
    assert view.spectrum_axes is not None
    before = view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()

    # Two out-of-domain samples lie inside the autoscale padding but outside
    # measured support. Their extrema cannot set the presented range.
    model_x = np.r_[-0.2, energy, energy[-1] + 0.2]
    elastic = np.full(model_x.size, 2e-14)
    elastic[0], elastic[-1] = -1e8, 1e8
    elastic[3], elastic[4] = -50, 180
    total = np.zeros_like(elastic) + 35
    evaluation = ModelEvaluation(
        model_x,
        total,
        elastic,
        (),
        np.zeros_like(elastic),
        (ComponentCurve(ELASTIC_COMPONENT, elastic),),
    )
    fit = replace(
        fit,
        evaluation=evaluation,
        raw_residuals=np.zeros_like(total),
        standardized_residuals=np.zeros_like(total),
    )
    view.set_manual_fit_result(fit)
    assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == before

    view.reset_view()
    assert view.spectrum_axes.get_xlim() == before[0]
    low, high = view.spectrum_axes.get_ylim()
    assert 180 <= high < 1e8
    if scale == "log":
        unmargined = 0.101 if positive_count == 12 else 0.04
        margins = view.spectrum_axes.margins()
        assert margins is not None
        margin = margins[1]
        expected = unmargined * (180 / unmargined) ** -margin
        assert low == pytest.approx(expected, rel=1e-12, abs=1e-20)
    else:
        assert -1e8 < low <= -50

    computed = view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()
    preview_curve = elastic * 5
    view.set_manual_pending_preview(
        replace(
            evaluation,
            component_curves=(ComponentCurve(ELASTIC_COMPONENT, preview_curve),),
        )
    )
    assert (view.spectrum_axes.get_xlim(), view.spectrum_axes.get_ylim()) == computed


def test_non_square_icon_keeps_centered_square_glyph(case: Case) -> None:
    icon = load_icon(IconName.INSPECTOR_SHOW, "#292928")
    square = icon.pixmap(QSize(18, 18), 2.0).toImage()
    wide = icon.pixmap(QSize(30, 18), 2.0).toImage()
    assert wide.size() == QSize(60, 36)
    assert wide.copy(12, 0, 36, 36) == square
    assert all(
        wide.pixelColor(x, y).alpha() == 0
        for x in (*range(12), *range(48, 60))
        for y in range(36)
    )


def test_light_checked_layer_is_neutral_and_dark_keeps_its_colors() -> None:
    def layers(tokens: DesignTokens) -> tuple[str, ...]:
        css = application_stylesheet(tokens)
        return tuple(
            re.search(
                rf"QPushButton:{state}, QToolButton:{state} \{{\s*"
                r"background: (#[a-f0-9]+);",
                css,
            )[1]  # type: ignore[index]
            for state in ("hover", "pressed", "checked", "checked:pressed")
        )

    hover, pressed, checked, held = map(QColor, layers(LIGHT_TOKENS))
    assert checked.red() == checked.green() == checked.blue()
    assert (
        held.lightness() < pressed.lightness() < checked.lightness() < hover.lightness()
    )
    assert layers(DARK_TOKENS) == ("#3a3a38", "#464644", "#3f474d", "#464644")


def test_log_floor_uses_positives_in_view_and_covers_measured_error_bars(
    case: Case,
) -> None:
    view = ReducedDatasetView()
    original = case.sample.dataset
    spectrum = replace(
        original.spectra[0],
        energy=np.arange(4.0),
        intensity=np.array([-3.0, 1e-12, 4.0, 8.0]),
        uncertainty=np.array([1.0, 1.0, 1.0, 120.0]),
    )
    view.open_dataset(replace(original, spectra=(spectrum,), q_bins=None))
    assert view.spectrum_axes is not None
    view.spectrum_axes.set_xlim(1.9, 3.1)
    view._store_spectrum_view()
    view.set_y_scale("log")
    assert view.spectrum_axes is not None
    low, high = view.spectrum_axes.get_ylim()
    assert low == pytest.approx(0.044 * (128 / 0.044) ** -0.05)
    assert high >= 128.0


@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
@pytest.mark.parametrize("size", [(1280, 800), (1440, 900)])
def test_header_controls_are_inside_visible_parent_area(
    case: Case, appearance: Appearance, size: tuple[int, int]
) -> None:
    window = case.window
    view = window.dataset_view
    controller = window._appearance_controller

    def assert_visible_frames(*controls: QWidget) -> None:
        QApplication.processEvents()
        for control in controls:
            assert control.isVisible(), control.objectName()
            frame = control.frameGeometry()
            parent = control.parentWidget()
            while parent is not None:
                assert QRegion(frame).subtracted(parent.visibleRegion()).isEmpty(), (
                    control.objectName(),
                    frame,
                    parent.objectName(),
                    parent.visibleRegion().boundingRect(),
                )
                if parent is window:
                    break
                frame.translate(parent.pos())
                parent = parent.parentWidget()

    def audit_dataset_controls() -> None:
        for expanded in (False, True):
            view.set_overview_visible(expanded)
            view.metadata_status_label.setText("12 warnings")
            view.metadata_status_label.show()
            assert_visible_frames(
                view.previous_button,
                view.group_navigation_label,
                view.group_spinbox,
                view.next_button,
                view.overview_toggle_button,
                view.metadata_status_label,
            )

    try:
        controller.set_appearance(appearance)
        window.resize(*size)
        assert window.size() == QSize(*size)
        unfitted = window.workspace.add_dataset(case.project, _sample())
        assert window.open_dataset(case.project, unfitted)
        assert_visible_frames(window.apply_resolution_button, window.inspector_button)
        audit_dataset_controls()
        assert window.open_dataset(case.project, case.sample)
        case.fit()
        assert_visible_frames(
            window.auto_fit_button,
            window.parameter_viewer_button,
            window.inspector_button,
        )
        audit_dataset_controls()
        window.inspector_button.click()
        assert_visible_frames(
            window.auto_fit_button,
            window.parameter_viewer_button,
            window.inspector_button,
        )
    finally:
        controller.set_appearance(Appearance.SYSTEM)


def test_inspector_toggle_draws_fourteen_pixel_icon_in_both_states(case: Case) -> None:
    button = case.window.inspector_button
    sentinel = QColor("#ff00ff")
    icon = QPixmap(14, 14)
    icon.fill(sentinel)
    for expanded in (False, True):
        case.window._sync_inspector_controls(expanded)
        assert button.iconSize() == QSize(14, 14)
        button.setIcon(QIcon(icon))
        QApplication.processEvents()
        rendered = button.grab().toImage()
        pixels = [
            (x, y)
            for x in range(rendered.width())
            for y in range(rendered.height())
            if rendered.pixelColor(x, y) == sentinel
        ]
        dpr = rendered.devicePixelRatio()
        assert len(pixels) == round(14 * dpr) ** 2


def test_arbitrary_unit_label_preserves_declared_units_in_project_and_export(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = case.window
    declared = "arbitrary units"
    source = _sample()
    dataset = replace(
        source,
        spectra=tuple(
            replace(spectrum, intensity_unit=declared, uncertainty_unit=declared)
            for spectrum in source.spectra
        ),
    )
    state = window.workspace.add_dataset(case.project, dataset)
    assert window.open_dataset(case.project, state)
    view = window.dataset_view
    assert view.spectrum_axes is not None
    assert view.spectrum_axes.get_ylabel() == "Intensity (arb. units)"
    dialog = SourceUnitsDialog(dataset, window)
    assert dialog.intensity_unit_edit.text() == "arb. units"
    applied: list[tuple[str, str]] = []
    dialog.units_applied.connect(lambda energy, unit: applied.append((energy, unit)))
    assert dialog.apply()
    assert applied == [("meV", declared)]

    export = tmp_path / "sample.dat"
    window._write_export(ExportFile(ExportTarget(case.project, state), False), export)
    assert f"I ({declared})" in export.read_text(encoding="utf-8")
    assert state.dataset.intensity_unit == declared

    path = tmp_path / "units.ezqens"
    monkeypatch.setattr(window, "_choose_project_destination", lambda _project: path)
    assert window.save_project(case.project)
    saved = open_project(path)
    assert any(
        item.dataset.intensity_unit == declared for item in saved.project.datasets
    )


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (4.0005, "4"),
        (2.625e-08, "2.62e-8"),
        (-3.99, "-3.99"),
        (123456.7, "1.23e5"),
        (0.0, "0"),
    ],
)
def test_shared_number_format_in_fit_and_q_displays(
    case: Case, problem: LifecycleProblem, value: float, shown: str
) -> None:
    field = CompactNumberEdit(value)
    field.setParent(case.window.inspector)
    assert field.text() == shown
    assert field.precise_value() == value

    candidate = problem.candidates[1]
    result = candidate.fit
    assert result is not None
    fit = replace(
        result,
        statistics=replace(result.statistics, aicc=value, reduced_chi_square=value),
        provenance=replace(result.provenance, q_value=value),
        parameters=tuple(replace(item, value=value) for item in result.parameters),
    )
    candidate = replace(candidate, fit=fit)
    assert f"AICc {shown}  ·" in AutoFitCandidateDialog._candidate_statistics_text(
        candidate
    )
    assert AutoFitCandidateDialog._candidate_reduced_chi_square_text(candidate) == (
        f"χ²/ν {shown}"
    )
    case.fit()
    current = case.session.result_workspace.current_result
    assert current is not None
    manual_result = current.point(0).fit_result
    assert manual_result is not None
    manual_result = replace(
        manual_result,
        statistics=fit.statistics,
        provenance=replace(manual_result.provenance, q_value=value),
        parameters=tuple(
            replace(item, value=value) for item in manual_result.parameters
        ),
    )
    editor = case.window.manual_fit_editor
    editor._render_fit_result(manual_result, (), None, None)
    assert editor.result_summary_label.text().endswith(f"Q = {shown}")
    assert editor.result_statistics["reduced_chi_square"].text() == shown
    assert editor._result_rows
    assert all(row.value.text() == shown for row in editor._result_rows.values())

    assert _bounds_text(value, None, "arbitrary units") == f"{shown} – ∞ arb. units"
    assert _fixed_text(value, "arbitrary units") == f"{shown} arb. units"
    assert _range_preview("Centers", np.array([value])) == f"Centers: {shown}"

    source = _sample(group_count=1, q_values=(value,))
    metadata = SourceMetadata(
        source_filename="synthetic.dat",
        temperature_kelvin=value if value >= 0 else None,
        wavelength_angstrom=value if value > 0 else None,
    )
    source = replace(
        source,
        q_bins=QBins(q_values=np.array([value]), edges=np.array([value, value + 1])),
        source_metadata=metadata,
    )
    state = case.window.workspace.add_dataset(case.project, source)
    assert case.window.open_dataset(case.project, state)
    view = case.window.dataset_view
    assert view.spectrum_axes is not None
    assert view.spectrum_axes.get_title(loc="left") == f"Q = {shown} Å⁻¹"
    assert f"Q = {shown} Å⁻¹" in view.current_group_description
    view.set_overview_visible(True)
    assert view.overview_q_axis is not None
    q_axis = cast(Axes, view.overview_q_axis)
    assert shown in [label.get_text() for label in q_axis.get_xticklabels()]
    assert f"edges {shown} …" in QRebinDialog._grid_text(source)
    hint = case.window.inspector_source_metadata_label.text()
    if metadata.temperature_kelvin is not None:
        assert f"Temperature: {shown} K" in hint
    if metadata.wavelength_angstrom is not None:
        assert f"Wavelength: {shown} Å" in hint

    model = _transfer_model()
    dialog = FitAllQTransferDialog(
        model,
        case.window,
        metadata=_transfer_metadata(model),
        defaults=TransferDefaultsStore(case.settings),
    )
    reference = next(iter(dialog.rows))
    key = TransferItemKey(TransferCategory.FIXED, reference)
    popup = _TransferConflictDialog(
        (TransferConflict(key, value, (TransferConflictTarget(0, value),)),),
        (value,),
        dialog._conflict_label,
        dialog._conflict_state_text,
        dialog,
    )
    label = dialog._conflict_state_text(key, value)
    assert label.split()[0] == shown
    assert f"Q = {shown}: {label}" in [
        widget.text() for widget in popup.findChildren(QLabel)
    ]


def test_fit_to_all_q_checkbox_spacing_matches_tie(case: Case) -> None:
    model = _transfer_model()
    dialog = FitAllQTransferDialog(
        model,
        case.window,
        metadata=_transfer_metadata(model),
        defaults=TransferDefaultsStore(case.settings),
    )
    row = next(row for row in dialog.rows.values() if row.tie is not None)
    gaps = []
    for checkbox in (row.bounds, row.fixed, row.tie):
        assert checkbox is not None and checkbox.text()
        option = QStyleOptionButton()
        checkbox.initStyleOption(option)
        style = checkbox.style()
        indicator = style.subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, option, checkbox
        )
        content = style.subElementRect(
            QStyle.SubElement.SE_CheckBoxContents, option, checkbox
        )
        gaps.append(content.left() - indicator.right() - 1)
    assert gaps[0] == gaps[1] == gaps[2]


def test_log_floor_interpolates_five_positive_measurements(case: Case) -> None:
    view = ReducedDatasetView(case.window)
    source = case.sample.dataset
    spectrum = replace(
        source.spectra[0],
        intensity=np.array([1e-12, 10.0, 11.0, 12.0, 13.0]),
        uncertainty=np.ones(5),
    )
    view.open_dataset(replace(source, spectra=(spectrum,), q_bins=None), y_scale="log")
    assert view.spectrum_axes is not None
    low, high = view.spectrum_axes.get_ylim()
    # P10 lies 40% of the way from 1e-12 to 10, before the /100 clamp.
    floor = 0.04
    factor = (14 / floor) ** 0.05
    assert (low, high) == pytest.approx((floor / factor, 14 * factor))


@pytest.mark.parametrize("appearance", (Appearance.LIGHT, Appearance.DARK))
@pytest.mark.parametrize("name", ("generic", "overviewToggleButton"))
def test_checked_button_hover_has_distinct_fill(
    case: Case, appearance: Appearance, name: str
) -> None:
    controller = case.window._appearance_controller
    button = QToolButton(case.window)
    button.setObjectName(name)
    button.setCheckable(True)
    button.setChecked(True)
    button.resize(90, 32)
    try:
        controller.set_appearance(appearance)
        button.ensurePolished()
        option = QStyleOptionToolButton()
        button.initStyleOption(option)
        pixels = []
        for hovered in (False, True):
            if hovered:
                option.state |= QStyle.StateFlag.State_MouseOver
            else:
                option.state &= ~QStyle.StateFlag.State_MouseOver
            pixmap = QPixmap(button.size())
            pixmap.fill(Qt.GlobalColor.transparent)
            with QPainter(pixmap) as painter:
                button.style().drawComplexControl(
                    QStyle.ComplexControl.CC_ToolButton, option, painter, button
                )
            pixels.append(pixmap.toImage().pixelColor(button.rect().center()))
        checked, hovered_color = pixels
        assert checked != hovered_color
        if appearance is Appearance.LIGHT:
            assert hovered_color.lightness() < checked.lightness()
    finally:
        controller.set_appearance(Appearance.SYSTEM)
