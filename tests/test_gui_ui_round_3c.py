"""Canvas framing and platform layout checks for the Round 3c review fixes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import ErrorbarContainer
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyleFactory, QWidget
from test_gui_canvas_gestures import _move, _paint, _position, _press, _release
from test_gui_export import Case
from test_gui_slice3_auto_fit import (
    _autofit_sample,
    _resolution,
    _select_only,
    _wait_until,
)

from ezqens.fitting import BACKGROUND_COMPONENT, BackgroundModel, ManualParameterIntent
from ezqens.gui import MainWindow, create_application
from ezqens.gui.auto_fit import AutoFitCandidateDialog
from ezqens.gui.theme import Appearance, tokens_for
from ezqens.workflow import (
    ManualModelState,
    MultiQConstraintTransferPolicy,
    run_single_q_auto_fit,
)


@pytest.fixture
def spectrum_case(
    tmp_path: Path, qt_slot_errors: list[BaseException]
) -> Iterator[Case]:
    app = create_application(["gui-framing-tests"])
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    window = MainWindow(export_settings=settings)
    project = window.workspace.new_project()
    data = _autofit_sample()
    sample = window.workspace.add_dataset(
        project,
        replace(
            data,
            spectra=tuple(
                replace(spectrum, intensity=spectrum.intensity + 1.0 + index)
                for index, spectrum in enumerate(data.spectra)
            ),
        ),
    )
    resolution = window.workspace.add_dataset(project, _resolution(data))
    assert window.open_dataset(project, sample)
    window.resize(1280, 800)
    window.show()
    app.processEvents()
    yield Case(window, project, sample, resolution, settings)
    window.close()
    app.processEvents()
    assert not qt_slot_errors


def _apply_resolution(case: Case) -> None:
    assert case.window.apply_resolution_for_sample(
        case.project, case.sample, case.resolution
    )


def _prepare_model(case: Case, *, group: int = 0) -> None:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    session = case.session
    session.draft = session.draft.with_model(
        group,
        ManualModelState(
            energy_shift=ManualParameterIntent(0.0, free=False),
            elastic_area=ManualParameterIntent(1.0),
            background=BackgroundModel.CONSTANT,
            b0=ManualParameterIntent(0.9),
        ),
    )
    window._refresh_manual_fit()


def _open_autofit(case: Case) -> AutoFitCandidateDialog:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    workflow = window._workflow_project_for(case.project)
    draft = case.session.draft
    outcome = run_single_q_auto_fit(workflow, draft, 0)
    # Keep the real candidate curves and exercise signed measurements at the
    # ends of the measured support in the comparison renderer.
    measured = outcome.measured_intensity.copy()
    measured[:5] = measured[-5:] = -1.0
    outcome = replace(outcome, measured_intensity=measured)
    dialog = window._create_auto_fit_dialog(
        case.project, case.sample, workflow, draft, outcome
    )
    _select_elastic_candidate(dialog)
    return dialog


def _select_elastic_candidate(dialog: AutoFitCandidateDialog) -> None:
    chosen = next(
        item
        for item in dialog.outcome.recommendation.candidate_results
        if item.success
        and item.candidate.background is BackgroundModel.CONSTANT
        and item.candidate.lorentzian_count == 0
    )
    _select_only(dialog, (chosen,))


def _apply_autofit(case: Case) -> None:
    def apply_candidate() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, AutoFitCandidateDialog)
        try:
            _select_elastic_candidate(dialog)
            assert dialog.primary_button.text() == "Apply"
            dialog.primary_button.click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, apply_candidate)
    case.window.auto_fit_button.click()


def _assert_framed_artists(
    axes: Axes, *, support: tuple[float, float] | None = None
) -> None:
    """Read plotted vertices and the axes directly, allowing the Log floor."""
    (errorbar,) = [
        item for item in axes.containers if isinstance(item, ErrorbarContainer)
    ]
    measured = [np.asarray(errorbar.lines[0].get_xydata())]
    for collection in axes.collections:
        if isinstance(collection, PathCollection) and collection.get_visible():
            measured.append(np.ma.filled(collection.get_offsets(), np.nan))
    points = np.concatenate(measured)
    points = points[np.isfinite(points).all(axis=1)]
    assert len(points)
    energies, intensities = points.T
    if support is None:
        support = energies.min(), energies.max()
    left, right = sorted(axes.get_xlim())
    bottom, top = sorted(axes.get_ylim())
    log = axes.get_yscale() == "log"
    visible_positive = intensities[
        (intensities > 0) & (energies >= left) & (energies <= right)
    ]
    floor = (
        float(np.percentile(visible_positive, 10)) / 100
        if log and visible_positive.size
        else 0.0
    )

    vertices = [
        (line.get_label(), np.asarray(line.get_xydata()))
        for line in axes.lines
        if line.get_visible() and line.get_transform() is axes.transData
    ]
    for collection in axes.collections:
        if isinstance(collection, LineCollection) and collection.get_visible():
            vertices.extend(
                ("error bar", np.asarray(segment))
                for segment in collection.get_segments()
            )
    vertices.extend(("measured markers", layer) for layer in measured)
    for label, xy in vertices:
        if not len(xy):
            continue
        x, y = xy.T
        included = (
            np.isfinite(x) & np.isfinite(y) & (x >= support[0]) & (x <= support[1])
        )
        if log:
            included &= (y > 0) & (y >= floor)
        assert np.all((x[included] >= left) & (x[included] <= right)), label
        assert np.all((y[included] >= bottom) & (y[included] <= top)), (
            label,
            (bottom, top),
            xy[included][(y[included] < bottom) | (y[included] > top)][:5],
        )


def _check_dataset_axes(case: Case, *, curve: bool) -> None:
    axes = case.window.dataset_view.spectrum_axes
    assert axes is not None
    has_curve = any(
        line.get_linestyle() == "--" and line.get_transform() is axes.transData
        for line in axes.lines
    )
    assert has_curve is curve
    _assert_framed_artists(axes)


def _assert_reset_in_each_scale(case: Case, *, curve: bool) -> None:
    view = case.window.dataset_view
    for scale in ("linear", "log", "symlog"):
        view.set_y_scale(scale)
        axes = view.spectrum_axes
        assert axes is not None and axes.get_yscale() == scale
        axes.set_ylim(2, 4)
        view.reset_view_button.click()
        _check_dataset_axes(case, curve=curve)


@pytest.mark.parametrize(
    "state",
    [
        "no-fit",
        "run-fit",
        "preview",
        "autofit-apply",
        "autofit-applied-preview",
        "saved-result",
        "fit-all-q",
        "reopen",
        "mask",
    ],
)
def test_reset_view_contains_the_artists_drawn_in_each_state(
    spectrum_case: Case, tmp_path: Path, state: str
) -> None:
    case = spectrum_case
    window = case.window
    view = window.dataset_view
    if state == "mask":
        window.enter_mask_task()
        window._exclude_rectangle(0, -0.5, 0.5, 14.0, 30.0, "exclude")
        axes = view.spectrum_axes
        assert axes is not None
        assert any(isinstance(item, PathCollection) for item in axes.collections)
    if state not in {"no-fit", "mask"}:
        _apply_resolution(case)
        if state.startswith("autofit-"):
            _apply_autofit(case)
            assert case.session.fit_result is not None
            if state == "autofit-applied-preview":
                window._remove_manual_component(BACKGROUND_COMPONENT)
                assert case.session.fit_result is None
        else:
            _prepare_model(case)
            if state != "preview":
                window.manual_fit_editor.run_button.click()
                assert case.session.fit_result is not None
            else:
                assert case.session.fit_result is None
        if state == "saved-result":
            result = case.save_as("Synthetic Result")
            case.click(result)
        if state == "fit-all-q":
            session = case.session
            fit = session.fit_result
            model = session.draft.setup(0).model
            assert fit is not None and model is not None
            window._start_fit_all_q(session, fit, MultiQConstraintTransferPolicy(model))
            app = QApplication.instance()
            assert isinstance(app, QApplication)
            _wait_until(app, lambda: window._fit_all_q_thread is None, timeout=15)
            assert view.current_group_index == 0
            assert session.fit_result is not None
        if state == "reopen":
            result = case.save_as("Synthetic Result")
            path = tmp_path / "Synthetic.ezqens"
            with patch.object(window, "_choose_project_destination", return_value=path):
                assert window.save_project(case.project)
            assert window.remove_project(case.project)
            project = window.open_project(path)
            assert project is not None
            sample = next(
                row
                for row in project.datasets
                if row.workflow_dataset_id == case.sample.workflow_dataset_id
            )
            window._open_workspace_dataset(project, sample)
            restored_session = window._active_manual_session
            assert restored_session is not None
            restored_result = restored_session.result_workspace.saved_results[0]
            assert restored_result.name == result.name
    _assert_reset_in_each_scale(case, curve=state not in {"no-fit", "mask"})
    if state == "fit-all-q":
        view.next_group()
        assert view.current_group_index == 1
        assert case.session.fit_result is not None
        _assert_reset_in_each_scale(case, curve=True)


def test_log_reframes_drawn_artists_at_each_view_trigger(spectrum_case: Case) -> None:
    case = spectrum_case
    window = case.window
    view = window.dataset_view
    _apply_resolution(case)
    _prepare_model(case)
    _prepare_model(case, group=1)
    view.set_y_scale("log")
    _check_dataset_axes(case, curve=True)

    assert window.open_dataset(case.project, case.sample)
    _check_dataset_axes(case, curve=True)
    view.next_group()
    assert view.current_group_index == 1
    _check_dataset_axes(case, curve=True)

    overview = view.overview_canvas
    _paint(overview)
    axes = view.overview_axes if view.overview_visible else view.navigator_axes
    assert axes is not None
    end = _position(overview, axes, 0.1, 0.5)
    _press(overview, _position(overview, axes, 0.9, 0.5))
    _move(overview, end)
    assert view.current_group_index == 0 and overview.pointer_capture_active
    _release(overview, end)
    assert not overview.pointer_capture_active
    _check_dataset_axes(case, curve=True)

    axes = view.spectrum_axes
    assert axes is not None
    axes.set_ylim(2, 4)
    _paint(view.canvas)
    point = _position(view.canvas, axes, 0.6, 0.5)
    QTest.mouseDClick(view.canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())
    _check_dataset_axes(case, curve=True)


def test_autofit_reset_frames_all_displayed_candidates(spectrum_case: Case) -> None:
    _apply_resolution(spectrum_case)
    dialog = _open_autofit(spectrum_case)
    chosen = dialog.checked_candidates[0]
    other = next(
        item
        for item in dialog.outcome.recommendation.candidate_results
        if item.success and item is not chosen
    )
    _select_only(dialog, (chosen, other))
    try:
        measured = dialog.spectrum_axes_by_candidate[chosen.candidate].containers[0]
        assert isinstance(measured, ErrorbarContainer)
        energy = np.asarray(measured.lines[0].get_xydata())[:, 0]
        support = float(energy.min()), float(energy.max())
        for scale in ("linear", "log", "symlog"):
            dialog.set_y_scale(scale)
            assert len(dialog.spectrum_axes_by_candidate) == 2
            for axes in dialog.spectrum_axes_by_candidate.values():
                axes.set_ylim(2, 4)
            dialog.reset_view()
            limits = set()
            for axes in dialog.spectrum_axes_by_candidate.values():
                assert axes.get_yscale() == scale
                assert any(line.get_label() == "Total fit" for line in axes.lines)
                _assert_framed_artists(axes, support=support)
                limits.add(axes.get_ylim())
            assert len(limits) == 1
    finally:
        dialog.reject()
        dialog.deleteLater()


def test_autofit_whole_button_replaces_apply_resolution_at_the_same_width(
    spectrum_case: Case,
) -> None:
    window = spectrum_case.window
    apply = window.apply_resolution_button
    auto = window.auto_fit_button
    assert apply.isVisible() and not auto.isVisible()
    geometry = apply.geometry()
    _apply_resolution(spectrum_case)
    QApplication.processEvents()
    assert auto.isVisible() and not apply.isVisible()
    assert auto.minimumWidth() == geometry.width()
    assert auto.geometry() == geometry


@pytest.mark.parametrize("style_name", ["Fusion", "macOS"])
@pytest.mark.parametrize("appearance", [Appearance.LIGHT, Appearance.DARK])
def test_one_recent_fits_the_frame_and_has_a_one_pixel_divider(
    tmp_path: Path, style_name: str, appearance: Appearance
) -> None:
    app = create_application(["gui-welcome-tests"])
    style = QStyleFactory.create(style_name)
    if style is None:
        pytest.skip(f"Qt style {style_name} is unavailable")
    settings = QSettings(str(tmp_path / "welcome.ini"), QSettings.Format.IniFormat)
    settings.setValue("project/recent", ["/Synthetic/Only.ezqens"])
    window = MainWindow(export_settings=settings)
    window._appearance_controller.set_appearance(appearance)
    application_style = app.style()
    try:
        recent = window.empty_recent_list
        frame = recent.parentWidget()
        assert frame is not None
        pane = frame.parentWidget()
        assert pane is not None
        # QWidget does not own its style or propagate it to child widgets.
        style.setParent(window)
        for widget in (pane, *pane.findChildren(QWidget)):
            widget.setStyle(style)
        window.show()
        window.empty_recent_button.click()
        app.processEvents()
        assert app.style() is application_style
        assert recent.count() == 2
        layout = frame.layout()
        assert layout is not None
        margins = layout.contentsMargins()
        border = frame.contentsMargins()
        assert frame.height() == (
            sum(recent.sizeHintForRow(row) for row in range(recent.count()))
            + margins.top()
            + margins.bottom()
            + border.top()
            + border.bottom()
        )
        clear = recent.visualItemRect(recent.item(1))
        assert clear.bottom() == recent.viewport().rect().bottom()
        image = recent.viewport().grab().toImage()
        if image.devicePixelRatio() != 1:
            pytest.skip("This pixel assertion requires DPR 1")
        token = tokens_for(window._appearance_controller.current_scheme).border_subtle
        centre = clear.center().x()
        assert image.pixelColor(centre, clear.top() + 2).name() == token
        assert image.pixelColor(centre, clear.top() + 1).name() != token
        assert image.pixelColor(centre, clear.top() + 3).name() != token
    finally:
        window.close()
