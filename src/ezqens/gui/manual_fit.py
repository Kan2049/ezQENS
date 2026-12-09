"""Thin Inspector controls for the group-local Single-Q Manual Fit task."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from PySide6.QtCore import QEvent, QLocale, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QFocusEvent, QResizeEvent, QValidator
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionFrame,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetItem,
)
from shiboken6 import isValid

from ezqens.batch import MultiQFitOutcome
from ezqens.domain import QBins
from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    ComponentIdentity,
    FitResult,
    ParameterDimension,
    ParameterFamily,
    ParameterMetadata,
    ParameterReference,
    SpectralModelDefinition,
)
from ezqens.gui.display_format import format_group_context, format_number, format_unit
from ezqens.gui.icons import IconName, apply_disclosure_icon, load_icon
from ezqens.gui.result_presentation import (
    fit_lorentzian_slots,
    model_display_label,
    outcome_diagnostic_text,
)
from ezqens.gui.scientific_canvas import SCIENTIFIC_LORENTZIAN_COLORS
from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS
from ezqens.workflow import (
    ManualComponentKind,
    ManualModelState,
    ManualParameterEdit,
    ManualWorkflowReadiness,
    QResult,
    WorkflowDiagnostic,
    WorkflowDiagnosticCode,
)


class _DisclosureInsetItem(QWidgetItem):
    """Reserve room for the hover pill to the left of the text alignment."""

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt virtual.
        inset = DEFAULT_LAYOUT_TOKENS.inspector_disclosure_inset
        inset_rect = (
            rect.translated(-inset, 0)
            if self.alignment()
            else rect.adjusted(-inset, 0, 0, 0)
        )
        super().setGeometry(inset_rect)


def add_inspector_disclosure(
    layout: QVBoxLayout, button: QToolButton, *, bold: bool = True
) -> None:
    button.setProperty("inspectorDisclosure", "text")
    button.setProperty("inspectorHeading", bold)
    add_inspector_section(layout, button, align_left=True)


def add_inspector_section(
    layout: QVBoxLayout, widget: QWidget, *, align_left: bool = False
) -> None:
    """Extend disclosure backgrounds without moving the content's left edge."""

    widget.setParent(layout.parentWidget())
    item = _DisclosureInsetItem(widget)
    if align_left:
        item.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute)
    layout.addItem(item)


class _ComponentActionSlot(QWidget):
    """Split the former Add slot into two symmetric hit targets."""

    def __init__(self, add: QToolButton, remove: QToolButton) -> None:
        super().__init__()
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        for button in (add, remove):
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self._row.addWidget(button, 1)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt virtual.
        super().resizeEvent(event)
        gap = DEFAULT_LAYOUT_TOKENS.toolbar_spacing
        self._row.setSpacing(gap + (event.size().width() - gap) % 2)


@dataclass(frozen=True)
class _ParameterControls:
    """Widgets for one typed parameter entrance."""

    current: CompactNumberEdit
    lower: CompactNumberEdit
    upper: CompactNumberEdit
    fixed: QToolButton
    bounds_enabled: QToolButton
    chain: QToolButton | None


@dataclass(frozen=True)
class _ResultParameterWidgets:
    """Read-only widgets for one identity-mapped result parameter row."""

    name: QLabel
    value: QLabel
    uncertainty: QLabel
    details: QLabel


class ManualFitLifecycle(StrEnum):
    """Small GUI-only lifecycle for the active single-Q Manual task."""

    READY = "ready"
    FITTING = "fitting"
    CURRENT = "current"
    NEEDS_FIT = "needs_fit"


_FALLBACK_METADATA = {
    ParameterFamily.AREA: ("Area", ParameterDimension.INTEGRATED_INTENSITY),
    ParameterFamily.CENTER: ("Center", ParameterDimension.ENERGY),
    ParameterFamily.FWHM: ("FWHM", ParameterDimension.ENERGY),
    ParameterFamily.OFFSET: ("Offset", ParameterDimension.INTENSITY),
    ParameterFamily.SLOPE: ("Slope", ParameterDimension.INTENSITY_PER_ENERGY),
}


class _OptionalDoubleValidator(QDoubleValidator):
    """Accept an empty optional bound while retaining numeric validation."""

    def validate(
        self,
        input_text: str,
        position: int,
    ) -> tuple[QValidator.State, str, int]:
        if not input_text.strip():
            return QValidator.State.Acceptable, input_text, position
        return cast(
            tuple[QValidator.State, str, int],
            super().validate(input_text, position),
        )


class CompactNumberEdit(QLineEdit):
    """Compact unfocused float text with lossless untouched-value round trips."""

    def __init__(self, value: float | None, *, optional: bool = False) -> None:
        super().__init__()
        self._stored_value = None if value is None else float(value)
        self._dirty = False
        validator = (
            _OptionalDoubleValidator(self) if optional else QDoubleValidator(self)
        )
        validator.setLocale(QLocale.c())
        validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        self.setValidator(validator)
        self.setText(format_number(self._stored_value))
        self.setToolTip(format_number(self._stored_value))
        self.textEdited.connect(self._mark_dirty)
        self.textChanged.connect(self._fit_text_width)
        self._fit_text_width()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt virtual.
        super().changeEvent(event)
        if hasattr(self, "_stored_value") and event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
        ):
            self._fit_text_width()

    def _fit_text_width(self) -> None:
        metrics = self.fontMetrics()
        text_width = max(
            metrics.horizontalAdvance(self.text()),
            metrics.horizontalAdvance(_focused_float(self._stored_value)),
        )
        margins = self.textMargins()
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        # Match the line edit's inner cursor/text margins as well as the frame.
        contents = QSize(
            text_width + margins.left() + margins.right() + 4, metrics.height()
        )
        self.setMinimumWidth(
            max(
                30,
                self.style()
                .sizeFromContents(
                    QStyle.ContentsType.CT_LineEdit, option, contents, self
                )
                .width(),
            )
        )

    @property
    def stored_value(self) -> float | None:
        """Return the exact immutable value represented before any user edit."""

        return self._stored_value

    @property
    def user_edited(self) -> bool:
        """Return whether real user text editing occurred since the last completion."""

        return self._dirty

    def finish_user_edit(self) -> None:
        """Consume the local dirty state after one commit attempt."""

        self._dirty = False

    def precise_value(self, *, required: bool = False) -> float | None:
        """Return edited text, or the untouched exact value without reparsing."""

        if not self._dirty:
            if required and self._stored_value is None:
                raise ValueError("Current Value is required")
            return self._stored_value
        text = self.text().strip()
        if not text:
            if required:
                raise ValueError("Current Value is required")
            return None
        return float(text)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt virtual.
        if not self._dirty:
            self.setText(_focused_float(self._stored_value))
        super().focusInEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt virtual.
        super().focusOutEvent(event)
        self._dirty = False
        self.setText(format_number(self._stored_value))

    def _mark_dirty(self, _text: str) -> None:
        self._dirty = True


class ManualFitEditor(QFrame):
    """Compact controls that emit typed user intent; no scientific work occurs here."""

    component_interaction_requested = Signal(object)
    parameter_edit_requested = Signal(object, object)
    parameter_focused = Signal(object)
    chain_requested = Signal(object)
    new_tie_group_requested = Signal(object)
    join_tie_requested = Signal(object, str)
    component_removal_requested = Signal(object)
    series_swap_requested = Signal(object, object)
    apply_resolution_requested = Signal()
    run_requested = Signal()
    fit_all_q_requested = Signal()
    cancel_fit_all_q_requested = Signal()
    save_result_requested = Signal()
    save_result_as_requested = Signal()
    clear_model_requested = Signal()
    expanded_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("manualFitEditor")
        self._model: ManualModelState | None = None
        self._metadata: dict[ParameterReference, ParameterMetadata] = {}
        self._result_metadata: dict[ParameterReference, ParameterMetadata] = {}
        self._controls: dict[ParameterReference, _ParameterControls] = {}
        self._component_buttons: dict[
            ComponentIdentity | ManualComponentKind, QToolButton
        ] = {}
        self._result_rows: dict[ParameterReference, _ResultParameterWidgets] = {}
        self._current_readiness: ManualWorkflowReadiness | None = None
        self._context_locked = False
        self._mask_open = False
        self._tie_slots: TieSlots = {}
        self._any_model = False
        self._icon_colors = {
            "neutral": "#676764",
            "accent": "#496d91",
            "amber": "#a56c1d",
            "violet": "#8d819d",
        }

        self.model_label = QLabel("None")
        self.model_label.setObjectName("manualModelSummary")
        self.add_button = self._component_icon_button(
            IconName.PROJECT, "Add a fitting function"
        )
        self.add_button.setObjectName("manualModelAddButton")
        self.add_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_button.setMenu(self._component_menu())
        self.remove_button = self._component_icon_button(
            IconName.REMOVE, "Remove a fitting function"
        )
        self.remove_button.setObjectName("manualModelRemoveButton")
        self.remove_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        remove_menu = QMenu(self.remove_button)
        remove_menu.aboutToShow.connect(self._populate_removal_menu)
        self.remove_button.setMenu(remove_menu)
        self.remove_button.setEnabled(False)
        self.remove_button.setToolTip("No fitting functions to remove")
        self.clear_model_button = QToolButton()
        self.clear_model_button.setObjectName("manualModelClearButton")
        self.clear_model_button.setText("Clear")
        self.clear_model_button.setToolTip("Clear the fitting model for one or all Q")
        self.clear_model_button.setEnabled(False)
        self.clear_model_button.clicked.connect(self.clear_model_requested)
        self.status_label = QLabel()
        self.status_label.setObjectName("manualFitReadiness")
        self.status_label.setWordWrap(True)
        self.run_button = QToolButton()
        self.run_button.setObjectName("manualRunFitButton")
        self.run_button.setProperty("primary", True)
        self.run_button.setText("Run Fit")
        self.run_button.clicked.connect(self.run_requested)
        self.fit_all_q_button = QToolButton()
        self.fit_all_q_button.setObjectName("manualFitAllQButton")
        self.fit_all_q_button.setText("Fit to All Q…")
        self.fit_all_q_button.setEnabled(False)
        self.fit_all_q_button.setToolTip("Run Fit for this Group first")
        self.fit_all_q_button.clicked.connect(self.fit_all_q_requested)
        self.cancel_fit_all_q_button = QToolButton()
        self.cancel_fit_all_q_button.setObjectName("manualCancelFitAllQButton")
        self.cancel_fit_all_q_button.setText("Cancel")
        self.cancel_fit_all_q_button.clicked.connect(self.cancel_fit_all_q_requested)
        self.cancel_fit_all_q_button.hide()
        self.result_state_label = QLabel("No result")
        self.result_state_label.setObjectName("manualCurrentResultState")
        self.save_result_button = QToolButton()
        self.save_result_button.setObjectName("manualSaveResultButton")
        self.save_result_button.setText("Save")
        self.save_result_button.setEnabled(False)
        self.save_result_button.clicked.connect(self.save_result_requested)
        self.save_result_as_button = QToolButton()
        self.save_result_as_button.setObjectName("manualSaveResultAsButton")
        self.save_result_as_button.setText("Save As…")
        self.save_result_as_button.setEnabled(False)
        self.save_result_as_button.clicked.connect(self.save_result_as_requested)
        self.diagnostics_button = QToolButton()
        self.diagnostics_button.setObjectName("manualDiagnosticsToggle")
        self.diagnostics_button.setText("Diagnostics")
        self.diagnostics_button.setCheckable(True)
        self.diagnostics_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.diagnostics_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        apply_disclosure_icon(
            self.diagnostics_button,
            expanded=False,
            color=self._icon_colors["neutral"],
        )
        self.diagnostics_button.toggled.connect(self._set_diagnostics_expanded)
        self.diagnostics_label = QLabel()
        self.diagnostics_label.setObjectName("manualDiagnosticsDetails")
        self.diagnostics_label.setProperty("secondary", True)
        self.diagnostics_label.setWordWrap(True)
        self.diagnostics_label.hide()
        self.apply_resolution_button = QToolButton()
        self.apply_resolution_button.setObjectName("manualApplyResolutionButton")
        self.apply_resolution_button.setText("Apply Resolution…")
        self.apply_resolution_button.clicked.connect(self.apply_resolution_requested)
        self.apply_resolution_button.hide()
        self.result_section = QFrame(self)
        self.result_section.setObjectName("manualFitResultSection")
        inset = DEFAULT_LAYOUT_TOKENS.inspector_disclosure_inset
        result_layout = QVBoxLayout(self.result_section)
        result_layout.setContentsMargins(inset, 7, 0, 0)
        result_layout.setSpacing(4)
        self.result_toggle_button = QToolButton(self.result_section)
        self.result_toggle_button.setObjectName("manualFitResultToggle")
        self.result_toggle_button.setText("Result")
        self.result_toggle_button.setCheckable(True)
        self.result_toggle_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.result_toggle_button.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft,
        )
        apply_disclosure_icon(
            self.result_toggle_button,
            expanded=False,
            color=self._icon_colors["neutral"],
        )
        self.result_toggle_button.toggled.connect(self._set_result_expanded)
        self.result_outcome_message_label = QLabel(self.result_section)
        self.result_outcome_message_label.setObjectName("manualResultOutcomeMessage")
        self.result_outcome_message_label.setProperty("secondary", True)
        self.result_outcome_message_label.setWordWrap(True)
        self.result_outcome_message_label.hide()
        self.result_content = QWidget(self.result_section)
        result_content_layout = QVBoxLayout(self.result_content)
        result_content_layout.setContentsMargins(inset, 0, 0, 0)
        result_content_layout.setSpacing(4)
        self.result_summary_label = QLabel()
        self.result_summary_label.setObjectName("manualFitResultSummary")
        self.result_summary_label.setProperty("secondary", True)
        self.result_statistics_widget = QWidget(self.result_content)
        result_statistics_layout = QGridLayout(self.result_statistics_widget)
        result_statistics_layout.setContentsMargins(0, 0, 0, 0)
        result_statistics_layout.setHorizontalSpacing(8)
        result_statistics_layout.setVerticalSpacing(1)
        self.result_statistics: dict[str, QLabel] = {}
        for row, (key, label) in enumerate(
            (
                ("chi_square", "χ²"),
                ("reduced_chi_square", "Reduced χ²"),
                ("nominal_degrees_of_freedom", "DOF"),
                ("observations", "Points"),
            )
        ):
            title = QLabel(label)
            title.setProperty("secondary", True)
            value = QLabel("—")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            result_statistics_layout.addWidget(title, row, 0)
            result_statistics_layout.addWidget(value, row, 1)
            self.result_statistics[key] = value
        result_statistics_layout.setColumnStretch(0, 1)
        self.result_parameters = QWidget(self.result_content)
        self._result_parameters_layout = QGridLayout(self.result_parameters)
        self._result_parameters_layout.setContentsMargins(0, 2, 0, 0)
        self._result_parameters_layout.setHorizontalSpacing(5)
        self._result_parameters_layout.setVerticalSpacing(2)
        self.result_important_label = QLabel()
        self.result_important_label.setObjectName("manualFitResultImportant")
        self.result_important_label.setWordWrap(True)
        self.result_diagnostics_button = QToolButton()
        self.result_diagnostics_button.setObjectName("manualResultDiagnosticsToggle")
        self.result_diagnostics_button.setText("Fit Details")
        self.result_diagnostics_button.setCheckable(True)
        self.result_diagnostics_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.result_diagnostics_button.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
        )
        apply_disclosure_icon(
            self.result_diagnostics_button,
            expanded=False,
            color=self._icon_colors["neutral"],
        )
        self.result_diagnostics_button.toggled.connect(
            self._set_result_diagnostics_expanded
        )
        self.result_diagnostics_label = QLabel()
        self.result_diagnostics_label.setObjectName("manualResultDiagnosticsDetails")
        self.result_diagnostics_label.setProperty("secondary", True)
        self.result_diagnostics_label.setWordWrap(True)
        self.result_diagnostics_label.hide()
        result_content_layout.addWidget(self.result_summary_label)
        result_content_layout.addWidget(self.result_statistics_widget)
        result_content_layout.addWidget(self.result_parameters)
        result_content_layout.addWidget(self.result_important_label)
        add_inspector_disclosure(
            result_content_layout, self.result_diagnostics_button, bold=False
        )
        result_content_layout.addWidget(self.result_diagnostics_label)
        add_inspector_disclosure(result_layout, self.result_toggle_button)
        result_layout.addWidget(self.result_outcome_message_label)
        add_inspector_section(result_layout, self.result_content)
        self.result_content.hide()
        self.result_section.hide()
        self.collapse_button = QToolButton()
        self.collapse_button.setObjectName("manualFitCollapseButton")
        self.collapse_button.setText("Fitting Parameters")
        self.collapse_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.collapse_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.collapse_button.setCheckable(True)
        self.collapse_button.setChecked(True)
        self.collapse_button.setToolTip("Collapse Fitting Parameters")
        apply_disclosure_icon(
            self.collapse_button,
            expanded=True,
            color=self._icon_colors["neutral"],
        )
        self.collapse_button.toggled.connect(self._set_manual_fit_expanded)

        component_buttons = _ComponentActionSlot(self.add_button, self.remove_button)
        for icon_button in (self.add_button, self.remove_button):
            icon_button.setFixedHeight(DEFAULT_LAYOUT_TOKENS.inspector_action_height)
        actions = QGridLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setColumnStretch(1, 1)
        for row, (name, value, left, right) in enumerate(
            (
                ("Model", self.model_label, component_buttons, self.clear_model_button),
                ("Fit", self.status_label, self.run_button, self.fit_all_q_button),
                (
                    "Result",
                    self.result_state_label,
                    self.save_result_button,
                    self.save_result_as_button,
                ),
            )
        ):
            row_label = QLabel(name)
            row_label.setProperty("secondary", True)
            row_label.setProperty("manualHeaderStatus", True)
            value.setProperty("manualHeaderStatus", True)
            actions.addWidget(row_label, row, 0)
            actions.addWidget(value, row, 1)
            for column, button in ((2, left), (3, right)):
                button.setFixedHeight(DEFAULT_LAYOUT_TOKENS.inspector_action_height)
                policy = button.sizePolicy()
                policy.setHorizontalPolicy(QSizePolicy.Policy.Minimum)
                policy.setRetainSizeWhenHidden(button is self.fit_all_q_button)
                button.setSizePolicy(policy)
                actions.addWidget(button, row, column)
        self.cancel_fit_all_q_button.setSizePolicy(
            QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed
        )
        self.cancel_fit_all_q_button.setFixedHeight(
            DEFAULT_LAYOUT_TOKENS.inspector_action_height
        )
        actions.addWidget(self.cancel_fit_all_q_button, 1, 3)

        self.sections = QWidget(self)
        self._sections_layout = QVBoxLayout(self.sections)
        self._sections_layout.setContentsMargins(0, 0, 0, 0)
        self._sections_layout.setSpacing(6)
        self.body = QWidget(self)
        self.body.setObjectName("manualFitBody")
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(inset, 0, 0, 0)
        body_layout.setSpacing(6)
        body_layout.addLayout(actions)
        body_layout.addWidget(
            self.apply_resolution_button,
            alignment=Qt.AlignmentFlag.AlignLeft,
        )
        body_layout.addWidget(self.sections)
        add_inspector_section(body_layout, self.result_section)
        add_inspector_disclosure(body_layout, self.diagnostics_button)
        body_layout.addWidget(self.diagnostics_label)
        body_layout.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(inset, 10, 0, 0)
        layout.setSpacing(6)
        add_inspector_disclosure(layout, self.collapse_button)
        add_inspector_section(layout, self.body)
        divider = QFrame()
        divider.setObjectName("manualFunctionsDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        layout.addSpacing(DEFAULT_LAYOUT_TOKENS.section_spacing)

    @property
    def parameter_controls(self) -> dict[ParameterReference, _ParameterControls]:
        """Expose the compact cells for focused GUI tests and presentation refresh."""

        return dict(self._controls)

    @property
    def result_parameter_rows(
        self,
    ) -> dict[ParameterReference, _ResultParameterWidgets]:
        """Expose identity-keyed read-only result rows for focused GUI tests."""

        return dict(self._result_rows)

    def reset_result_disclosure(self) -> None:
        """Restore the default collapsed presentation for a new Manual Fit task."""

        self.result_toggle_button.setChecked(False)

    def set_expanded(self, expanded: bool) -> None:
        """Set presentation disclosure without mutating rendered Manual state."""

        self.collapse_button.setChecked(expanded)

    def populated_parameter_minimum_width(self) -> int:
        """Return the natural minimum width of the populated parameter grids."""

        if not self._controls:
            return 0
        for section in self.sections.findChildren(
            QFrame,
            options=Qt.FindChildOption.FindDirectChildrenOnly,
        ):
            section_layout = section.layout()
            if section_layout is not None:
                section_layout.activate()
        self._sections_layout.activate()
        layout = self.sections.layout()
        return 0 if layout is None else layout.minimumSize().width()

    def set_icon_colors(
        self,
        *,
        neutral: str,
        accent: str,
        amber: str,
        violet: str,
    ) -> None:
        """Apply shared theme tokens to the small lock/chain icon seam."""

        self._icon_colors = {
            "neutral": neutral,
            "accent": accent,
            "amber": amber,
            "violet": violet,
        }
        for button in self.findChildren(QToolButton):
            if button.property("disclosureExpanded") is not None:
                apply_disclosure_icon(
                    button,
                    expanded=bool(button.property("disclosureExpanded")),
                    color=neutral,
                )
            component_icon = button.property("componentIcon")
            if isinstance(component_icon, str):
                button.setIcon(load_icon(IconName(component_icon), neutral))
        if self._model is None:
            return
        for reference, controls in self._controls.items():
            controls.fixed.setIcon(load_icon(IconName.LOCK, neutral))
            if controls.chain is None:
                continue
            group_id = _shared_group_id(self._model, reference)
            color = (
                "neutral"
                if group_id is None
                else manual_tie_color(self._model, group_id, self._tie_slots)
            )
            controls.chain.setIcon(load_icon(IconName.CHAIN, self._icon_colors[color]))

    @contextmanager
    def batch_refresh(self) -> Iterator[None]:
        """Paint only the completed Inspector rebuild, including nested refreshes."""

        if not self.updatesEnabled():
            yield
            return
        focus = QApplication.focusWidget()
        if focus is not None and not self.isAncestorOf(focus):
            focus = None
        focus_key = next(
            (
                (reference, name)
                for reference, controls in self._controls.items()
                for name in (
                    "current",
                    "lower",
                    "upper",
                    "fixed",
                    "bounds_enabled",
                    "chain",
                )
                if focus is not None and getattr(controls, name) is focus
            ),
            None,
        )
        component_key = next(
            (key for key, button in self._component_buttons.items() if button is focus),
            None,
        )
        scroll = self.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        bar = scroll.verticalScrollBar() if isinstance(scroll, QScrollArea) else None
        position = bar.value() if bar is not None else 0

        paint_root = scroll if isinstance(scroll, QScrollArea) else self
        paint_root.setUpdatesEnabled(False)
        try:
            yield
        finally:
            try:
                layout = self.layout()
                if layout is not None:
                    layout.activate()
                if isinstance(scroll, QScrollArea):
                    content = scroll.widget()
                    if content is not None and (layout := content.layout()) is not None:
                        layout.activate()
                if focus_key is not None:
                    reference, name = focus_key
                    controls = self._controls.get(reference)
                    focus = getattr(controls, name) if controls is not None else None
                elif component_key is not None:
                    focus = self._component_buttons.get(component_key)
                if (
                    focus is not None
                    and isValid(focus)
                    and focus.isVisible()
                    and focus.isEnabled()
                ):
                    focus.setFocus(Qt.FocusReason.OtherFocusReason)
                if bar is not None:
                    bar.setValue(position)
            finally:
                paint_root.setUpdatesEnabled(True)

    def set_state(
        self,
        model: ManualModelState | None,
        metadata: tuple[ParameterMetadata, ...],
        readiness: ManualWorkflowReadiness,
        lifecycle: ManualFitLifecycle = ManualFitLifecycle.READY,
        execution_diagnostics: tuple[WorkflowDiagnostic, ...] = (),
        fit_result: FitResult | None = None,
        result_outcome: MultiQFitOutcome | None = None,
        result_metadata: tuple[ParameterMetadata, ...] = (),
        saved_result_name: str | None = None,
        series_slots: dict[ComponentIdentity, int] | None = None,
        swap_enabled: bool = False,
        swap_block_reason: str = "",
        diagnostic_q_bins: QBins | None = None,
        result_point: QResult | None = None,
        any_model: bool | None = None,
        tie_slots: TieSlots | None = None,
    ) -> None:
        """Render immutable workflow state without deriving scientific values."""

        with self.batch_refresh():
            self._model = model
            self._tie_slots = tie_slots or {}
            self._series_slots = (
                {identity: number - 1 for identity, number in model.lorentzian_numbers}
                if model is not None
                else dict(series_slots or {})
            )
            self._swap_enabled = swap_enabled
            self._swap_block_reason = swap_block_reason
            self._metadata = {item.reference: item for item in metadata}
            self._result_metadata = {
                item.reference: item for item in (result_metadata or metadata)
            }
            self._current_readiness = readiness
            for controls in self._controls.values():
                for field in (controls.current, controls.lower, controls.upper):
                    field.blockSignals(True)
            self._controls = {}
            self._component_buttons = {}
            self._clear_sections()
            self.model_label.setText(model_display_label(model))
            self._any_model = model is not None if any_model is None else any_model
            # Editable readiness/lifecycle does not replace immutable Result truth.
            rendered_fit = fit_result
            self._render_status(
                readiness,
                lifecycle,
                execution_diagnostics,
                diagnostic_q_bins,
            )
            self._render_fit_result(
                rendered_fit,
                execution_diagnostics,
                result_outcome,
                saved_result_name,
                result_point,
            )
            elastic_grid = self._add_fixed_section(
                "δ",
                ELASTIC_COMPONENT,
                (ParameterFamily.AREA, ParameterFamily.CENTER),
            )
            lorentzian_grid = self._add_lorentzian_section()
            background_grid = self._add_fixed_section(
                "Background",
                BACKGROUND_COMPONENT,
                (ParameterFamily.OFFSET, ParameterFamily.SLOPE),
            )
            self._align_parameter_columns(
                elastic_grid, lorentzian_grid, background_grid
            )
            self._apply_context_lock()

    def set_context_locked(self, locked: bool) -> None:
        """Prevent edits that would supersede an active Multi-Q run context."""

        self._context_locked = locked
        self._apply_context_lock()

    def show_fitting(self) -> None:
        """Update the two busy controls in place before synchronous fitting."""

        self.status_label.setText("Fitting…")
        self.run_button.setText("Fitting…")
        self.run_button.setEnabled(False)
        self._sync_run_primary()

    def set_mask_open(self, opened: bool) -> None:
        self._mask_open = opened
        self._sync_run_primary()

    def _sync_run_primary(self) -> None:
        button = self.run_button
        primary = (
            not self._mask_open
            and button.isEnabled()
            and self.status_label.text() in {"Not fitted", "Refit needed"}
        )
        if button.property("primary") == primary:
            return
        button.setProperty("primary", primary)
        style = button.style()
        style.unpolish(button)
        style.polish(button)
        button.updateGeometry()
        button.update()

    def _apply_context_lock(self) -> None:
        editable = not self._context_locked
        self.add_button.setEnabled(editable)
        removable = bool(self._removable_components())
        self.remove_button.setEnabled(editable and removable)
        self.remove_button.setToolTip(
            "Remove a fitting function"
            if removable
            else "No fitting functions to remove"
        )
        self.clear_model_button.setEnabled(editable and self._any_model)
        self.apply_resolution_button.setEnabled(editable)
        self.sections.setEnabled(editable)
        if self._context_locked:
            self.run_button.setEnabled(False)
        self._sync_run_primary()

    def set_result_actions(
        self,
        *,
        has_current_result: bool,
        associated: bool,
        modified: bool,
        fit_all_q_enabled: bool,
        running: bool,
        run_fit_blocked: bool = False,
    ) -> None:
        """Render application lifecycle state without deriving Result semantics."""

        if not has_current_result:
            state = "No result"
        elif not associated:
            state = "Unsaved"
        elif modified:
            state = "Unsaved changes"
        else:
            state = "Saved"
        self.result_state_label.setText(state)
        self.save_result_button.setEnabled(
            has_current_result and associated and not running
        )
        self.save_result_as_button.setEnabled(has_current_result and not running)
        self.fit_all_q_button.setEnabled(fit_all_q_enabled and not running)
        self.fit_all_q_button.setVisible(not running)
        self.cancel_fit_all_q_button.setVisible(running)
        self.run_button.setEnabled(
            self._current_readiness is not None
            and self._current_readiness.runnable
            and self.run_button.text() != "Fitting…"
            and not running
            and not self._context_locked
            and not run_fit_blocked
        )
        self.run_button.setToolTip(
            "Save or discard Mask edits before running a fit" if run_fit_blocked else ""
        )
        self._sync_run_primary()

    def _component_menu(self) -> QMenu:
        menu = QMenu(self)
        for text, kind in (
            ("Add Elastic", ManualComponentKind.ELASTIC),
            ("Add Lorentzian", ManualComponentKind.LORENTZIAN),
            ("Add Background", ManualComponentKind.BACKGROUND),
        ):
            action = menu.addAction(text)
            action.triggered.connect(self._component_emitter(kind))
        return menu

    def _component_icon_button(self, icon: IconName, label: str) -> QToolButton:
        button = QToolButton()
        button.setProperty("componentIcon", icon.value)
        button.setProperty("compactDisclosure", True)
        button.setIcon(load_icon(icon, self._icon_colors["neutral"]))
        size = DEFAULT_LAYOUT_TOKENS.control_icon_size
        button.setIconSize(QSize(size, size))
        button.setToolTip(label)
        button.setAccessibleName(label)
        return button

    def _removable_components(self) -> list[tuple[str, ComponentIdentity]]:
        components: list[tuple[str, ComponentIdentity]] = []
        if self._has_component(ELASTIC_COMPONENT):
            components.append(("Elastic", ELASTIC_COMPONENT))
        components.extend(
            (f"L{self._series_slots[identity] + 1}", identity)
            for identity in self._lorentzian_identities()
        )
        if self._has_component(BACKGROUND_COMPONENT):
            components.append(("Background", BACKGROUND_COMPONENT))
        return components

    def _populate_removal_menu(self) -> None:
        menu = self.remove_button.menu()
        assert menu is not None
        menu.clear()
        for label, identity in self._removable_components():
            action = menu.addAction(f"Remove {label}")
            action.triggered.connect(self._component_removal_emitter(identity))

    def _component_emitter(self, kind: ManualComponentKind) -> Callable[..., None]:
        return lambda _checked=False: self.component_interaction_requested.emit(kind)

    def _component_removal_emitter(
        self,
        identity: ComponentIdentity,
    ) -> Callable[..., None]:
        return lambda _checked=False: self.component_removal_requested.emit(identity)

    def _new_tie_group_emitter(
        self,
        reference: ParameterReference,
    ) -> Callable[..., None]:
        return lambda _checked=False: self.new_tie_group_requested.emit(reference)

    def _join_tie_emitter(
        self,
        reference: ParameterReference,
        group_id: str,
    ) -> Callable[..., None]:
        return lambda _checked=False: self.join_tie_requested.emit(reference, group_id)

    def _chain_menu_opener(
        self,
        button: QToolButton,
        reference: ParameterReference,
    ) -> Callable[[QPoint], None]:
        return lambda position: self._show_chain_menu(button, position, reference)

    def _clear_sections(self) -> None:
        while self._sections_layout.count():
            item = self._sections_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _render_status(
        self,
        readiness: ManualWorkflowReadiness,
        lifecycle: ManualFitLifecycle,
        execution_diagnostics: tuple[WorkflowDiagnostic, ...],
        diagnostic_q_bins: QBins | None,
    ) -> None:
        scientific_diagnostics = (
            ()
            if readiness.scientific_readiness is None
            else readiness.scientific_readiness.diagnostics
        )
        blocker_count = sum(
            item.severity.value == "error" for item in readiness.workflow_diagnostics
        ) + sum(item.severity.value == "error" for item in scientific_diagnostics)
        resolution_missing = any(
            item.code is WorkflowDiagnosticCode.NO_APPLIED_RESOLUTION
            for item in readiness.workflow_diagnostics
        )
        if resolution_missing:
            status = "Blocked · Resolution required"
        elif lifecycle is ManualFitLifecycle.FITTING:
            status = "Fitting…"
        elif not readiness.runnable:
            suffix = "issue" if blocker_count == 1 else "issues"
            status = f"Blocked · {blocker_count} {suffix}"
        elif lifecycle is ManualFitLifecycle.CURRENT:
            status = "Fitted"
        elif lifecycle is ManualFitLifecycle.NEEDS_FIT:
            status = "Refit needed"
        else:
            status = "Not fitted"
        self.status_label.setText(status)
        messages = []
        for item in (*readiness.workflow_diagnostics, *execution_diagnostics):
            messages.append(item.message)
            for detail in item.resolution_diagnostics:
                index = detail.group_index
                if index is None:
                    messages.append(detail.message)
                    continue
                group = format_group_context(index, diagnostic_q_bins)
                messages.append(f"{group} · {detail.message}")
        messages.extend(item.message for item in scientific_diagnostics)
        self.status_label.setToolTip("\n".join(messages))
        self.diagnostics_label.setText("\n".join(messages) or "No diagnostics")
        fitting = lifecycle is ManualFitLifecycle.FITTING
        self.run_button.setText("Fitting…" if fitting else "Run Fit")
        self.run_button.setEnabled(readiness.runnable and not fitting)
        self.apply_resolution_button.setVisible(resolution_missing)

    def _render_fit_result(
        self,
        result: FitResult | None,
        execution_diagnostics: tuple[WorkflowDiagnostic, ...],
        outcome: MultiQFitOutcome | None,
        saved_result_name: str | None,
        result_point: QResult | None = None,
    ) -> None:
        """Render one current public FitResult without deriving scientific values."""

        self._clear_result_parameter_rows()
        heading = (
            "Result"
            if outcome is None
            else f"Result · {outcome.status.value.replace('_', ' ').capitalize()}"
        )
        if saved_result_name is not None:
            heading = f"Saved Result · {saved_result_name}"
            if outcome is not None:
                heading += f" · {outcome.status.value.replace('_', ' ').capitalize()}"
        self.result_toggle_button.setText(heading)
        outcome_messages = (
            ()
            if outcome is None
            else (
                *(
                    outcome_diagnostic_text(item.severity, item.message)
                    for item in outcome.diagnostics
                ),
                *((outcome.error_message,) if outcome.error_message else ()),
            )
        )
        self.result_outcome_message_label.setText("\n".join(outcome_messages))
        self.result_outcome_message_label.setVisible(bool(outcome_messages))
        if result is None:
            self.result_section.setVisible(outcome is not None)
            self.result_content.hide()
            return
        self.result_summary_label.setText(
            f"Converged · {result.provenance.group_label} · "
            f"Q = {format_number(result.provenance.q_value)}"
        )
        statistics = result.statistics
        self.result_statistics["chi_square"].setText(
            format_number(statistics.chi_square)
        )
        self.result_statistics["reduced_chi_square"].setText(
            format_number(statistics.reduced_chi_square)
        )
        self.result_statistics["nominal_degrees_of_freedom"].setText(
            str(statistics.nominal_degrees_of_freedom)
        )
        self.result_statistics["observations"].setText(str(statistics.observations))
        for column, text in enumerate(("Parameter", "Estimate", "Uncertainty", "")):
            header = QLabel(text)
            header.setProperty("secondary", True)
            self._result_parameters_layout.addWidget(header, 0, column)
        active_labels: list[str] = []
        result_slots = fit_lorentzian_slots(result, result_point)
        for row_index, reference in enumerate(
            result.configuration.parameter_references(),
            start=1,
        ):
            estimate = result.parameter_by_reference(reference)
            slot = result_slots.get(reference.component)
            name_text = self._result_reference_label(reference, slot)
            metadata = self._result_metadata.get(
                reference, _fallback_metadata(reference)
            )
            name = QLabel(name_text)
            if slot is not None:
                name.setProperty(
                    "lorentzianSeries",
                    str(slot % len(SCIENTIFIC_LORENTZIAN_COLORS)),
                )
            value = QLabel(format_number(estimate.value))
            uncertainty = QLabel(
                "—"
                if estimate.standard_error is None
                else format_number(estimate.standard_error)
            )
            for label in (name, value, uncertainty):
                label.setToolTip(format_unit(metadata.unit))
            details_parts: list[str] = []
            group_id = _result_group_id(result.configuration, reference)
            if group_id is not None:
                index = self._tie_slots.get(group_id)
                if index is None:
                    index = _result_group_index(result.configuration, group_id)
                details_parts.append(f"Chain {index}")
            bounds: list[str] = []
            if estimate.active_lower_bound:
                bounds.append("lower")
            if estimate.active_upper_bound:
                bounds.append("upper")
            if bounds:
                bound_text = "/".join(bounds) + " bound"
                details_parts.append(bound_text)
                active_labels.append(name_text)
            details = QLabel(" · ".join(details_parts))
            details.setProperty("secondary", True)
            details.setProperty("activeBound", bool(bounds))
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            uncertainty.setAlignment(Qt.AlignmentFlag.AlignRight)
            self._result_parameters_layout.addWidget(name, row_index, 0)
            self._result_parameters_layout.addWidget(value, row_index, 1)
            self._result_parameters_layout.addWidget(uncertainty, row_index, 2)
            self._result_parameters_layout.addWidget(details, row_index, 3)
            self._result_rows[reference] = _ResultParameterWidgets(
                name,
                value,
                uncertainty,
                details,
            )
        self._result_parameters_layout.setColumnStretch(0, 1)
        important: list[str] = []
        if not result.diagnostics.covariance_available:
            important.append("Covariance unavailable")
        if active_labels:
            important.append(f"Active bound: {', '.join(active_labels)}")
        important.extend(
            f"{item.severity.value.title()}: {item.message}"
            for item in execution_diagnostics
        )
        self.result_important_label.setText("\n".join(important))
        self.result_important_label.setVisible(bool(important))
        diagnostics = result.diagnostics
        maximum_correlation = (
            "—"
            if diagnostics.maximum_absolute_correlation is None
            else format_number(diagnostics.maximum_absolute_correlation)
        )
        self.result_diagnostics_label.setText(
            "\n".join(
                (
                    "Optimizer: converged",
                    f"Function evaluations: {diagnostics.function_evaluations}",
                    f"Jacobian rank: {diagnostics.jacobian_rank}",
                    f"Condition number: {format_number(diagnostics.condition_number)}",
                    "Covariance: "
                    + (
                        "available"
                        if diagnostics.covariance_available
                        else "unavailable"
                    ),
                    f"Maximum |correlation|: {maximum_correlation}",
                    f"Residual RMS: {format_number(diagnostics.residual.rms)}",
                    "Maximum |residual|: "
                    f"{format_number(diagnostics.residual.maximum_absolute)}",
                    f"Active-bound parameters: {len(set(active_labels))}",
                )
            )
        )
        self.result_section.show()
        self.result_content.setVisible(self.result_toggle_button.isChecked())

    def _clear_result_parameter_rows(self) -> None:
        self._result_rows = {}
        while self._result_parameters_layout.count():
            item = self._result_parameters_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _result_reference_label(
        self, reference: ParameterReference, slot: int | None
    ) -> str:
        if reference.component == ELASTIC_COMPONENT:
            component = "δ"
        elif reference.component == BACKGROUND_COMPONENT:
            component = "Background"
        else:
            assert slot is not None
            component = f"L{slot + 1}"
        metadata = self._result_metadata.get(reference, _fallback_metadata(reference))
        return f"{component} {metadata.display_label}"

    def _set_result_diagnostics_expanded(self, expanded: bool) -> None:
        apply_disclosure_icon(
            self.result_diagnostics_button,
            expanded=expanded,
            color=self._icon_colors["neutral"],
        )
        self.result_diagnostics_label.setVisible(expanded)

    def _set_manual_fit_expanded(self, expanded: bool) -> None:
        apply_disclosure_icon(
            self.collapse_button,
            expanded=expanded,
            color=self._icon_colors["neutral"],
        )
        self.collapse_button.setToolTip(
            "Collapse Fitting Parameters" if expanded else "Expand Fitting Parameters",
        )
        self.body.setVisible(expanded)
        self.expanded_changed.emit(expanded)

    def _set_result_expanded(self, expanded: bool) -> None:
        apply_disclosure_icon(
            self.result_toggle_button,
            expanded=expanded,
            color=self._icon_colors["neutral"],
        )
        self.result_content.setVisible(expanded and not self.result_section.isHidden())

    def _set_diagnostics_expanded(self, expanded: bool) -> None:
        apply_disclosure_icon(
            self.diagnostics_button,
            expanded=expanded,
            color=self._icon_colors["neutral"],
        )
        self.diagnostics_label.setVisible(expanded)

    def _add_fixed_section(
        self,
        title: str,
        identity: ComponentIdentity,
        families: tuple[ParameterFamily, ...],
    ) -> QGridLayout:
        section = QFrame(self.sections)
        section.setObjectName("manualFunctionSection")
        section.setProperty("functionRole", title)
        section.setProperty("parameterColumnCount", 3)
        container, layout = self._component_grid(section)
        header = QWidget(section)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(2)
        header_label = QLabel(title)
        header_label.setObjectName("manualFunctionTitle")
        header_layout.addWidget(header_label)
        header_layout.addStretch(1)
        present = self._has_component(identity)
        section_name = title.replace("δ", "Elastic")
        if not present:
            action_button = self._component_icon_button(
                IconName.PROJECT, f"Add {title}"
            )
            action_button.setObjectName(f"add{section_name}Button")
            action_button.clicked.connect(
                self._component_emitter(self._kind_for_section(identity)),
            )
        else:
            if self._model is None:
                raise RuntimeError("present component requires a fitting model")
            action_button = self._remove_button(identity, f"Remove {title}")
            action_button.setObjectName(f"remove{section_name}Button")
            present_references = set(self._model.parameter_references())
            visible_families = tuple(
                family
                for family in families
                if ParameterReference(identity, family) in present_references
            )
            for column, family in enumerate(visible_families, start=1):
                reference = self._reference(identity, family)
                layout.addWidget(self._parameter_header(reference), 1, column)
                layout.addWidget(self._parameter_cell(reference), 2, column)
        field_height = DEFAULT_LAYOUT_TOKENS.parameter_field_height
        action_button.setProperty("componentSlot", True)
        action_button.setFixedSize(field_height, field_height)
        self._component_buttons[identity] = action_button
        header_layout.addWidget(action_button)
        container.addWidget(header)
        container.addLayout(layout)
        layout.setColumnMinimumWidth(0, 32)
        for column in range(1, 4):
            layout.setColumnStretch(column, 1)
        self._sections_layout.addWidget(section)
        section.show()
        return layout

    def _add_lorentzian_section(self) -> QGridLayout:
        section = QFrame(self.sections)
        section.setObjectName("manualLorentzianSection")
        section.setProperty("parameterColumnCount", 3)
        container, layout = self._component_grid(section)
        header = QWidget(section)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(2)
        title = QLabel("Lorentzian")
        title.setObjectName("manualFunctionTitle")
        header_layout.addWidget(title)
        header_layout.addStretch(1)
        self.lorentzian_add_button = self._component_icon_button(
            IconName.PROJECT, "Add Lorentzian"
        )
        self.lorentzian_add_button.setObjectName("addLorentzianButton")
        field_height = DEFAULT_LAYOUT_TOKENS.parameter_field_height
        self.lorentzian_add_button.setProperty("componentSlot", True)
        self.lorentzian_add_button.setFixedSize(field_height, field_height)
        self._component_buttons[ManualComponentKind.LORENTZIAN] = (
            self.lorentzian_add_button
        )
        self.lorentzian_add_button.clicked.connect(
            self._component_emitter(ManualComponentKind.LORENTZIAN),
        )
        header_layout.addWidget(self.lorentzian_add_button)
        remove_button = self._component_icon_button(
            IconName.REMOVE, "Remove Lorentzian"
        )
        remove_button.setObjectName("removeLorentzianButton")
        remove_button.setProperty("componentSlot", True)
        remove_button.setFixedSize(field_height, field_height)
        menu = QMenu(remove_button)
        for identity in self._lorentzian_identities():
            item = menu.addAction(f"L{self._series_slots[identity] + 1}")
            item.triggered.connect(self._component_removal_emitter(identity))
        remove_button.setMenu(menu)
        remove_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        remove_button.setEnabled(bool(menu.actions()))
        if not menu.actions():
            remove_button.setToolTip("No Lorentzians to remove")
        header_layout.addWidget(remove_button)
        container.addWidget(header)
        container.addLayout(layout)
        families = (
            ParameterFamily.AREA,
            ParameterFamily.CENTER,
            ParameterFamily.FWHM,
        )
        identities = self._lorentzian_identities()
        if identities:
            for column, family in enumerate(families, start=1):
                reference = self._reference(identities[0], family)
                layout.addWidget(self._parameter_header(reference), 1, column)
        for row, identity in enumerate(identities, start=2):
            button = self._component_menu_button(
                identity, f"L{self._series_slots[identity] + 1}"
            )
            self._component_buttons[identity] = button
            row_label = QWidget(section)
            row_label.setFixedWidth(button.width())
            row_label_layout = QHBoxLayout(row_label)
            row_label_layout.setContentsMargins(0, 0, 0, 0)
            row_label_layout.addWidget(button)
            layout.addWidget(row_label, row, 0)
            for column, family in enumerate(families, start=1):
                layout.addWidget(
                    self._parameter_cell(self._reference(identity, family)),
                    row,
                    column,
                )
        layout.setColumnMinimumWidth(0, 32)
        for column in range(1, 4):
            layout.setColumnStretch(column, 1)
        self._sections_layout.addWidget(section)
        section.show()
        return layout

    @staticmethod
    def _component_grid(section: QFrame) -> tuple[QVBoxLayout, QGridLayout]:
        container = QVBoxLayout(section)
        container.setContentsMargins(0, 4, 0, 2)
        container.setSpacing(2)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        for column in range(4):
            anchor = QWidget(section)
            anchor.setFixedHeight(0)
            if column == 0:
                anchor.setFixedWidth(32)
            grid.addWidget(anchor, 0, column)
        return container, grid

    def _align_parameter_columns(self, *grids: QGridLayout) -> None:
        families = (
            (ParameterFamily.AREA, ParameterFamily.OFFSET),
            (ParameterFamily.CENTER, ParameterFamily.SLOPE),
            (ParameterFamily.FWHM,),
        )
        for column, slot in enumerate(families, 1):
            controls = [
                controls
                for reference, controls in self._controls.items()
                if reference.family in slot
            ]
            for name in ("current", "lower", "upper"):
                edits = [getattr(row, name) for row in controls]
                width = max((edit.minimumWidth() for edit in edits), default=0)
                for edit in edits:
                    edit.setMinimumWidth(width)
            widgets = [
                widget
                for grid in grids
                for row in range(1, grid.rowCount())
                if (item := grid.itemAtPosition(row, column)) is not None
                and (widget := item.widget()) is not None
            ]
            width = max(
                (widget.minimumSizeHint().width() for widget in widgets), default=0
            )
            for widget in widgets:
                policy = widget.sizePolicy()
                policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
                widget.setSizePolicy(policy)
            for grid in grids:
                grid.setColumnMinimumWidth(column, width)

    def _kind_for_section(
        self,
        identity: ComponentIdentity | None,
    ) -> ManualComponentKind:
        if identity == ELASTIC_COMPONENT:
            return ManualComponentKind.ELASTIC
        if identity == BACKGROUND_COMPONENT:
            return ManualComponentKind.BACKGROUND
        return ManualComponentKind.LORENTZIAN

    def _remove_button(self, identity: ComponentIdentity, text: str) -> QToolButton:
        button = self._component_icon_button(IconName.REMOVE, text)
        menu = QMenu(button)
        action = menu.addAction(text)
        action.triggered.connect(self._component_removal_emitter(identity))
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        return button

    def _component_menu_button(
        self,
        identity: ComponentIdentity,
        text: str,
    ) -> QToolButton:
        button = QToolButton()
        button.setObjectName("manualComponentRowLabel")
        button.setText(text)
        button.setProperty(
            "lorentzianSeries",
            str(self._series_slots[identity] % len(SCIENTIFIC_LORENTZIAN_COLORS)),
        )
        button.setFixedWidth(32)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        apply_disclosure_icon(
            button,
            expanded=True,
            color=self._icon_colors["neutral"],
        )
        menu = QMenu(button)
        action = menu.addAction("Remove Lorentzian")
        menu.setToolTipsVisible(True)
        action.triggered.connect(self._component_removal_emitter(identity))
        for other in self._lorentzian_identities():
            if other == identity:
                continue
            swap = menu.addAction(
                f"Swap Position with L{self._series_slots[other] + 1}"
            )
            swap.setEnabled(self._swap_enabled)
            swap.setToolTip(self._swap_block_reason)
            swap.triggered.connect(
                lambda _checked=False, first=identity, second=other: (
                    self.series_swap_requested.emit(first, second)
                )
            )
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        return button

    def _parameter_header(self, reference: ParameterReference) -> QLabel:
        metadata = self._metadata.get(reference, _fallback_metadata(reference))
        label = QLabel(metadata.display_label)
        label.setObjectName("manualParameterHeader")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setToolTip(format_unit(metadata.unit))
        return label

    def _parameter_cell(self, reference: ParameterReference) -> QWidget:
        assert self._model is not None
        intent = self._model.parameter_intent(reference)
        metadata = self._metadata.get(reference, _fallback_metadata(reference))
        cell = QFrame()
        cell.setObjectName("manualParameterCell")
        cell.setProperty("parameterFamily", reference.family.value)
        outer = QVBoxLayout(cell)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(1)
        first = QHBoxLayout()
        first.setContentsMargins(0, 0, 0, 0)
        first.setSpacing(1)
        current = _numeric_edit(intent.current_value)
        current.setAccessibleName(f"{metadata.display_label} Current Value")
        fixed = self._parameter_toggle()
        fixed.setIcon(load_icon(IconName.LOCK, self._icon_colors["neutral"]))
        fixed.setChecked(not intent.free)
        fixed.setProperty("fixedControl", True)
        fixed.setToolTip("Fixed" if not intent.free else "Free")
        chain: QToolButton | None = None
        if reference.family not in {
            ParameterFamily.OFFSET,
            ParameterFamily.SLOPE,
        }:
            chain = self._parameter_toggle()
            tie_color = "neutral"
            chain.setProperty("chainControl", True)
            group_id = _shared_group_id(self._model, reference)
            if group_id is not None:
                chain.setChecked(True)
                tie_color = manual_tie_color(self._model, group_id, self._tie_slots)
                chain.setProperty("tieColor", tie_color)
            chain.setIcon(load_icon(IconName.CHAIN, self._icon_colors[tie_color]))
            chain.setToolTip(
                "New Chain"
                if group_id is None
                else manual_tie_label(self._model, group_id, self._tie_slots)
            )
            chain.clicked.connect(
                lambda _checked=False, value=reference: self.chain_requested.emit(
                    value
                ),
            )
            chain.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            chain.customContextMenuRequested.connect(
                self._chain_menu_opener(chain, reference),
            )
        first.addWidget(current, 1)
        first.addWidget(fixed)
        if chain is not None:
            first.addWidget(chain)
        else:
            first.addSpacing(fixed.width() + first.spacing())
        second = QHBoxLayout()
        second.setContentsMargins(0, 0, 0, 0)
        second.setSpacing(1)
        lower = _numeric_edit(intent.user_lower_limit, optional=True)
        upper = _numeric_edit(intent.user_upper_limit, optional=True)
        bounds_enabled = self._parameter_toggle()
        bounds_enabled.setObjectName("manualBoundsEnabledButton")
        bounds_enabled.setProperty("boundsControl", True)
        bounds_enabled.setChecked(intent.user_bounds_enabled)
        bounds_enabled.setText("✓" if intent.user_bounds_enabled else "×")
        bounds_enabled.setToolTip(
            "User bounds enabled"
            if intent.user_bounds_enabled
            else "User bounds disabled"
        )
        lower.setAccessibleName(f"{metadata.display_label} Lower bound")
        upper.setAccessibleName(f"{metadata.display_label} Upper bound")
        lower.setProperty("boundsEnabled", intent.user_bounds_enabled)
        upper.setProperty("boundsEnabled", intent.user_bounds_enabled)
        lower.setEnabled(intent.free)
        upper.setEnabled(intent.free)
        second.addWidget(lower, 1)
        separator = QLabel("—")
        separator.setObjectName("manualBoundsSeparator")
        separator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        second.addWidget(separator)
        second.addWidget(upper, 1)
        second.addWidget(bounds_enabled)
        outer.addLayout(first)
        outer.addLayout(second)
        scientific_diagnostics = (
            ()
            if self._current_readiness is None
            or self._current_readiness.scientific_readiness is None
            else self._current_readiness.scientific_readiness.diagnostics
        )
        cell.setProperty(
            "manualWarning",
            any(item.parameter == reference for item in scientific_diagnostics),
        )
        controls = _ParameterControls(
            current,
            lower,
            upper,
            fixed,
            bounds_enabled,
            chain,
        )
        self._controls[reference] = controls
        for edit in (current, lower, upper):
            edit.editingFinished.connect(
                lambda value=reference, source=edit: self._commit_parameter_text_edit(
                    value,
                    source,
                ),
            )
            edit.selectionChanged.connect(
                lambda value=reference: self.parameter_focused.emit(value),
            )
        fixed.clicked.connect(
            lambda checked, value=reference: self._commit_parameter_toggle(
                value, "fixed", checked
            ),
        )
        bounds_enabled.clicked.connect(
            lambda checked, value=reference: self._commit_parameter_toggle(
                value, "bounds_enabled", checked
            ),
        )
        return cell

    @staticmethod
    def _parameter_toggle() -> QToolButton:
        button = QToolButton()
        button.setCheckable(True)
        button.setProperty("parameterToggle", True)
        size = DEFAULT_LAYOUT_TOKENS.parameter_field_height
        button.setFixedSize(size, size)
        return button

    def _commit_parameter_text_edit(
        self,
        reference: ParameterReference,
        source: CompactNumberEdit,
    ) -> None:
        """Commit exactly one real user text edit, never focus navigation alone."""

        controls = self._controls.get(reference)
        if (
            controls is None
            or source not in (controls.current, controls.lower, controls.upper)
            or not source.user_edited
        ):
            return
        if not source.hasAcceptableInput():
            source.finish_user_edit()
            return
        self._emit_parameter_edit(reference, committing=source)

    def commit_pending_parameter_edit(self) -> None:
        """Finish a parameter edit before an action changes or reads its Group."""
        for reference, controls in self._controls.items():
            for field in (controls.current, controls.lower, controls.upper):
                if field.user_edited:
                    self._commit_parameter_text_edit(reference, field)
                    return

    def _commit_parameter_toggle(
        self, reference: ParameterReference, name: str, checked: bool
    ) -> None:
        controls = self._controls.get(reference)
        if controls is None:
            return
        # Qt has already toggled the button. Commit text against the old state.
        getattr(controls, name).setChecked(not checked)
        self.commit_pending_parameter_edit()
        controls = self._controls.get(reference)
        if controls is None:
            return
        getattr(controls, name).setChecked(checked)
        self._emit_parameter_edit(reference)

    def _reference(
        self,
        identity: ComponentIdentity,
        family: ParameterFamily,
    ) -> ParameterReference:
        reference = ParameterReference(identity, family)
        if self._model is None or reference not in self._model.parameter_references():
            raise KeyError(reference)
        return reference

    def _show_chain_menu(
        self,
        button: QToolButton,
        position: QPoint,
        reference: ParameterReference,
    ) -> None:
        if self._model is None:
            return
        menu = QMenu(button)
        group_id = _shared_group_id(self._model, reference)
        if group_id is not None:
            leave = menu.addAction("Leave Chain")
            leave.triggered.connect(
                lambda _checked=False: self.chain_requested.emit(reference),
            )
            try:
                menu.exec(button.mapToGlobal(position))
            finally:
                menu.deleteLater()
            return
        action = menu.addAction("New Chain")
        action.triggered.connect(self._new_tie_group_emitter(reference))
        matching = self._compatible_tie_ids(reference)
        if matching:
            join = menu.addMenu("Join Chain")
            for group_id in matching:
                item = join.addAction(
                    manual_tie_label(self._model, group_id, self._tie_slots)
                )
                item.triggered.connect(
                    self._join_tie_emitter(reference, group_id),
                )
        try:
            menu.exec(button.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _compatible_tie_ids(self, reference: ParameterReference) -> list[str]:
        model = self._model
        if model is None:
            return []
        matching = [
            group.group_id
            for group in model.parameter_ties
            if group.members[0].family is reference.family
        ]
        if reference.family is ParameterFamily.CENTER:
            matching.extend(group.group_id for group in model.center_groups)
        return matching

    def _emit_parameter_edit(
        self,
        reference: ParameterReference,
        *,
        committing: CompactNumberEdit | None = None,
    ) -> None:
        controls = self._controls.get(reference)
        if controls is None:
            return
        try:
            current_value = _numeric_value(controls.current, required=True)
            if current_value is None:
                return
            edit = ManualParameterEdit(
                current_value=current_value,
                user_lower_limit=_numeric_value(controls.lower),
                user_upper_limit=_numeric_value(controls.upper),
                free=not controls.fixed.isChecked(),
                user_bounds_enabled=controls.bounds_enabled.isChecked(),
            )
        except ValueError:
            return
        finally:
            if committing is not None:
                # The signal can rebuild the editor synchronously.
                committing.finish_user_edit()
        self.parameter_edit_requested.emit(reference, edit)

    def _has_component(self, identity: ComponentIdentity) -> bool:
        if self._model is None:
            return False
        return any(
            reference.component == identity
            for reference in self._model.parameter_references()
        )

    def _lorentzian_identities(self) -> tuple[ComponentIdentity, ...]:
        if self._model is None:
            return ()
        return tuple(item.identity for item in self._model.lorentzians)


def _fallback_metadata(reference: ParameterReference) -> ParameterMetadata:
    """Use typed presentation metadata when no Resolution allows materialization."""

    label, dimension = _FALLBACK_METADATA[reference.family]
    return ParameterMetadata(reference, label, dimension, "")


def _numeric_edit(
    value: float | None,
    *,
    optional: bool = False,
) -> CompactNumberEdit:
    edit = CompactNumberEdit(value, optional=optional)
    edit.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Fixed,
    )
    return edit


def _numeric_value(
    edit: CompactNumberEdit,
    *,
    required: bool = False,
) -> float | None:
    return edit.precise_value(required=required)


def _focused_float(value: float | None) -> str:
    return _display_float(value, decimal_places=3)


def _display_float(value: float | None, *, decimal_places: int) -> str:
    if value is None:
        return ""
    numeric = float(value)
    magnitude = abs(numeric)
    if magnitude == 0.0:
        return "0"
    decimal = format(numeric, f".{decimal_places}f").rstrip("0").rstrip(".")
    digit_positions = sum(character.isdigit() for character in decimal)
    if magnitude < 0.01 or digit_positions >= 6:
        mantissa, exponent = format(numeric, f".{decimal_places}e").lower().split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exponent)}"
    return decimal


type TieSlots = dict[str | None, int]


def allocate_tie_slots(slots: TieSlots, group_ids: Iterable[str | None]) -> None:
    """Assign unused display numbers in order, preserving existing ones."""

    used = set(slots.values())
    available = 1
    for group_id in group_ids:
        if group_id not in slots:
            while available in used:
                available += 1
            slots[group_id] = available
            used.add(available)


def manual_tie_color(
    model: ManualModelState, group_id: str | None, slots: TieSlots | None = None
) -> str:
    """Map the visual chain number to the small shared presentation palette."""

    index = _tie_group_index(model, group_id, slots) - 1
    return ("accent", "amber", "violet")[index % 3]


def manual_tie_label(
    model: ManualModelState, group_id: str | None, slots: TieSlots | None = None
) -> str:
    """Use the Manual editor's visible number for a named relationship."""

    return f"Chain {_tie_group_index(model, group_id, slots)}"


def _shared_group_id(
    model: ManualModelState,
    reference: ParameterReference,
) -> str | None:
    """Resolve either ordinary shared-state representation for chain display."""

    tie = model.tie_for(reference)
    if tie is not None:
        return tie.group_id
    center_group = model.center_group_for(reference)
    return None if center_group is None else center_group.group_id


def _result_group_id(
    model: SpectralModelDefinition,
    reference: ParameterReference,
) -> str | None:
    """Read a Result's own typed tie identity for display."""

    tie = model.tie_for(reference)
    if tie is not None:
        return tie.group_id
    if reference.family is not ParameterFamily.CENTER:
        return None
    if reference.component == ELASTIC_COMPONENT:
        return model.elastic_center_group
    for component in model.lorentzians:
        if component.identity == reference.component:
            return component.center_group
    return None


def _result_group_index(model: SpectralModelDefinition, group_id: str) -> int:
    group_ids = (
        *(group.group_id for group in model.parameter_ties),
        *(group.group_id for group in model.center_groups),
    )
    return group_ids.index(group_id) + 1


def _tie_group_index(
    model: ManualModelState, group_id: str | None, slots: TieSlots | None = None
) -> int:
    """Return the session index, or the stored order for a standalone editor."""

    if slots is not None and group_id in slots:
        return slots[group_id]
    group_ids = (
        *(group.group_id for group in model.parameter_ties),
        *(group.group_id for group in model.center_groups),
        None,
    )
    return group_ids.index(group_id) + 1
