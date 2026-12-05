"""Owner-facing typography, Inspector layout, and model-label checks."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock

import pytest
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QTextLayout
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QInputDialog,
    QLabel,
    QPushButton,
    QToolButton,
    QWidget,
)
from test_gui_export import Case
from test_gui_export import case as case
from test_gui_slice3_manual_fit import _set_runnable_background

from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    BackgroundModel,
    ManualParameterIntent,
    ParameterFamily,
    ParameterReference,
    StandardModelCandidate,
)
from ezqens.gui.export_gui import export_filename_part
from ezqens.gui.result_presentation import model_display_label
from ezqens.workflow import (
    ManualCenterGroupState,
    ManualComponentKind,
    ManualModelState,
    run_single_q_auto_fit,
)


def add_components(case: Case) -> None:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    for kind, hints in (
        (
            ManualComponentKind.ELASTIC,
            {"component_peak_center": 0.0, "component_peak_height": 1.0},
        ),
        (
            ManualComponentKind.LORENTZIAN,
            {
                "component_peak_center": 0.2,
                "component_peak_height": 1.0,
                "width_endpoint_energy": 0.8,
            },
        ),
        (
            ManualComponentKind.BACKGROUND,
            {
                "first_energy": -1.0,
                "first_height": 1.0,
                "second_energy": 1.0,
                "second_height": 1.0,
            },
        ),
    ):
        window._begin_manual_component_interaction(kind)
        window._complete_manual_component_interaction(kind, hints)


def test_fonts_render_glyphs_and_survive_vector_export(case: Case) -> None:
    application = QApplication.instance()
    assert isinstance(application, QApplication)
    assert application.font().family() == "Inter"
    assert {"Regular", "Medium", "SemiBold", "Bold"} <= set(
        QFontDatabase.styles("Inter")
    )
    assert rcParams["font.sans-serif"][:3] == ["Arial", "Helvetica", "DejaVu Sans"]
    path = findfont(FontProperties(family=list(rcParams["font.family"])))
    font = FT2Font(path)
    assert rcParams["mathtext.rm"] == font.family_name
    fonts = [
        FT2Font(path)
        for family in rcParams["font.family"]
        if (path := findfont(FontProperties(family=[family]))) is not None
    ]
    assert all(any(face.get_char_index(ord(char)) for face in fonts) for char in "δτÅ⁻")
    figure = Figure()
    figure.add_subplot().set_title(r"δ τ Å⁻¹ $10^2$")
    pdf = BytesIO()
    figure.savefig(pdf, format="pdf")
    assert b"/FontFile2" in pdf.getvalue()
    svg = BytesIO()
    figure.savefig(svg, format="svg")
    assert b"<text" in svg.getvalue()
    assert font.family_name.encode() in svg.getvalue()


def test_qt_cjk_fallback_when_installed(case: Case) -> None:
    application = QApplication.instance()
    assert isinstance(application, QApplication)
    if not QFontDatabase.families(QFontDatabase.WritingSystem.Japanese):
        pytest.skip("No Japanese-capable Qt font is installed")
    layout = QTextLayout("δτÅ⁻ 日本語", application.font())
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    glyphs = layout.glyphRuns()
    assert all(glyph != 0 for run in glyphs for glyph in run.glyphIndexes())
    assert any(run.rawFont().familyName() == "Inter" for run in glyphs)
    assert any(run.rawFont().familyName() != "Inter" for run in glyphs)


def test_shared_parameter_columns_and_lorentzian_remove(case: Case) -> None:
    add_components(case)
    window = case.window
    editor = window.manual_fit_editor
    QApplication.processEvents()
    model = case.session.draft.setup(0).model
    assert model is not None
    lorentzian = model.lorentzians[0].identity

    def frame(widget: QWidget) -> tuple[int, int]:
        return widget.mapTo(editor, QPoint()).x(), widget.width()

    for lorentzian_family, background_family in (
        (ParameterFamily.AREA, ParameterFamily.OFFSET),
        (ParameterFamily.CENTER, ParameterFamily.SLOPE),
    ):
        parameters = tuple(
            editor.parameter_controls[ParameterReference(component, family)]
            for component, family in (
                (lorentzian, lorentzian_family),
                (ELASTIC_COMPONENT, lorentzian_family),
                (BACKGROUND_COMPONENT, background_family),
            )
        )
        for name in ("current", "lower", "upper", "fixed", "bounds_enabled"):
            assert len({frame(getattr(row, name)) for row in parameters}) == 1, name
        l_chain, e_chain = (row.chain for row in parameters[:2])
        assert l_chain is not None and e_chain is not None
        assert frame(l_chain) == frame(e_chain)

    remove = next(
        button
        for button in editor.findChildren(QToolButton, "removeLorentzianButton")
        if button.isVisible()
    )
    assert remove.isEnabled()
    menu = remove.menu()
    assert menu is not None
    assert [action.text() for action in menu.actions()] == ["L1"]
    menu.actions()[0].trigger()
    model = case.session.draft.setup(0).model
    assert model is not None and not model.lorentzians


def test_clear_model_scopes_default_cancel_and_single_refresh(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_components(case)
    window = case.window
    view = window.dataset_view
    view.next_group()
    assert window.manual_fit_editor.clear_model_button.isEnabled()

    def choose(*, clear: bool) -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QDialog)
        buttons = {button.text(): button for button in dialog.findChildren(QPushButton)}
        assert buttons["Cancel"].isDefault()
        assert not buttons["Clear Current Q"].isEnabled()
        assert buttons["Clear All Q"].isEnabled()
        if clear:
            buttons["Clear All Q"].click()
        else:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)

    QTimer.singleShot(0, lambda: choose(clear=False))
    assert not window.clear_manual_model()
    assert case.session.draft.setup(0).model is not None
    refresh = Mock(wraps=window._refresh_manual_fit)
    monkeypatch.setattr(window, "_refresh_manual_fit", refresh)
    QTimer.singleShot(0, lambda: choose(clear=True))
    assert window.clear_manual_model()
    refresh.assert_called_once()
    assert all(setup.model is None for setup in case.session.draft.setups)
    assert not window.manual_fit_editor.clear_model_button.isEnabled()


def test_run_fit_primary_follows_lifecycle_and_mask(case: Case) -> None:
    window = case.window
    window.show_manual_fit(case.project, case.sample)
    _set_runnable_background(window)
    button = window.manual_fit_editor.run_button
    assert button.isEnabled() and button.property("primary")
    window.manual_fit_editor.set_mask_open(True)
    assert not button.property("primary")
    window.manual_fit_editor.set_mask_open(False)
    assert button.property("primary")
    window._run_manual_fit()
    assert window._manual_fit_result is not None
    assert not button.property("primary")


def test_typed_model_labels_match_preview_and_file_names(case: Case) -> None:
    add_components(case)
    model = case.session.draft.setup(0).model
    assert model is not None
    label = case.window.manual_fit_editor.model_label.text()
    assert label == model_display_label(model) == "δ+1L+B1"
    assert export_filename_part(label) == "delta+1L+B1"
    assert model_display_label(None) == "None"
    assert model_display_label(StandardModelCandidate(2, BackgroundModel.LINEAR)) == (
        "δ+2L+B1"
    )
    assert (
        model_display_label(
            ManualModelState(
                background=BackgroundModel.LINEAR,
                b0=ManualParameterIntent(1.0),
                b1=ManualParameterIntent(0.0, free=False),
            )
        )
        == "B0"
    )
    assert (
        model_display_label(replace(model, b1=ManualParameterIntent(0.0, free=True)))
        == "δ+1L+B1"
    )


def test_session_keeps_chain_numbers_when_an_earlier_kind_is_added(case: Case) -> None:
    add_components(case)
    window = case.window
    draft = case.session.draft
    model = draft.setup(0).model
    assert model is not None and model.energy_shift is not None
    (lorentzian,) = model.lorentzians
    center = ManualCenterGroupState("saved-center", model.energy_shift)
    grouped = replace(
        model,
        lorentzians=(replace(lorentzian, center=None, center_group=center.group_id),),
        center_groups=(center,),
    )
    window._manual_draft = draft.with_model(0, grouped)
    window._refresh_manual_fit()
    assert case.session.tie_slots == {"saved-center": 1}

    center_ref = ParameterReference(lorentzian.identity, ParameterFamily.CENTER)
    area_ref = ParameterReference(lorentzian.identity, ParameterFamily.AREA)
    window._begin_new_manual_tie_group(area_ref)
    model = case.session.draft.setup(0).model
    assert model is not None
    (tie,) = model.parameter_ties
    assert case.session.tie_slots == {"saved-center": 1, tie.group_id: 2}
    chain = window.manual_fit_editor.parameter_controls[center_ref].chain
    assert chain is not None and chain.property("tieColor") == "accent"
    window._handle_manual_chain(area_ref)
    assert case.session.tie_slots == {"saved-center": 1}


def test_inspector_component_headers_and_divider(case: Case) -> None:
    add_components(case)
    editor = case.window.manual_fit_editor
    QApplication.processEvents()
    titles = [
        label
        for label in editor.findChildren(QLabel, "manualFunctionTitle")
        if label.isVisible()
    ]
    assert [label.text() for label in titles] == ["δ", "Lorentzian", "Background"]
    assert {label.font().weight() for label in titles} == {QFont.Weight.Normal}
    assert len({label.font().pixelSize() for label in titles}) == 1
    assert editor.collapse_button.font().weight() >= QFont.Weight.DemiBold
    (line,) = editor.findChildren(QFrame, "manualFunctionsDivider")
    assert line.mapTo(editor, QPoint()).y() >= editor.body.geometry().bottom()


def test_autofit_display_and_manual_default_use_model_labels(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = case.window
    case.fit()
    workflow = window._workflow_project_for(case.project)
    outcome = run_single_q_auto_fit(workflow, case.session.draft, 0)
    auto = window._create_auto_fit_dialog(
        case.project, case.sample, workflow, case.session.draft, outcome
    )
    try:
        auto.show()
        QApplication.processEvents()
        strings = [
            widget.accessibleName() + widget.accessibleDescription()
            for widget in auto.findChildren(QWidget)
            if widget.isVisible()
        ]
        strings.extend(
            label.text() for label in auto.findChildren(QLabel) if label.isVisible()
        )
        assert any("δ+" in text for text in strings)
        assert all("E+" not in text for text in strings)
    finally:
        auto.reject()
        auto.deleteLater()

    prompt = Mock(return_value=("", False))
    monkeypatch.setattr(QInputDialog, "getText", prompt)
    window._save_manual_result_as()
    assert prompt.call_args.args[-1] == "B0"
