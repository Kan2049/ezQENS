"""Central application-chrome tokens and lightweight appearance control."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from ezqens.gui.scientific_canvas import SCIENTIFIC_LORENTZIAN_COLORS


class ColorScheme(Enum):
    """Application chrome color schemes."""

    LIGHT = "light"
    DARK = "dark"


class Appearance(Enum):
    """User-selectable application appearance modes."""

    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"


@dataclass(frozen=True)
class TypographyTokens:
    """Small shared hierarchy for application chrome typography."""

    task_title_size: int = 13
    control_size: int = 13
    secondary_size: int = 11
    tooltip_size: int = 11
    task_title_weight: int = 600
    control_weight: int = 400


TYPOGRAPHY = TypographyTokens()


@dataclass(frozen=True)
class QNavigationSelectionTokens:
    """Presentation colors for the plot's non-scientific Q navigation selector."""

    fill: str = "#efd879"
    outline: str = "#b88929"
    default_fill_alpha: float = 0.14
    hover_fill_alpha: float = 0.21
    drag_fill_alpha: float = 0.28
    default_linewidth: float = 1.2
    hover_linewidth: float = 1.6
    drag_linewidth: float = 1.9


Q_NAVIGATION_SELECTION = QNavigationSelectionTokens()


@dataclass(frozen=True)
class LayoutTokens:
    """Small set of static production dimensions for application chrome."""

    control_height: int = 28
    control_horizontal_padding: int = 8
    control_icon_left_inset: int = 11
    control_icon_size: int = 14
    row_spacing: int = 5
    section_spacing: int = 8
    toolbar_spacing: int = 4
    scientific_workspace_min_width: int = 520


DEFAULT_LAYOUT_TOKENS = LayoutTokens()


@dataclass(frozen=True)
class DesignTokens:
    """Small semantic token set for integrated application chrome."""

    surface: str
    surface_sidebar: str
    surface_central: str
    surface_inspector: str
    surface_hover: str
    surface_selected: str
    surface_input: str
    text_primary: str
    text_secondary: str
    text_muted: str
    border_subtle: str
    border_focus: str
    canvas_boundary: str
    accent: str
    success: str
    warning: str
    danger: str
    disabled: str
    masked: str
    control_radius: int
    space_small: int
    space_medium: int
    space_large: int


@dataclass(frozen=True)
class SemanticIndicatorTokens:
    """High-chroma colors reserved for physically small semantic indicators."""

    error: str
    warning: str
    accent: str
    success: str
    violet: str


LIGHT_TOKENS = DesignTokens(
    surface="#f4f4f2",
    surface_sidebar="#eeeeeb",
    surface_central="#f7f7f5",
    surface_inspector="#f2f2f0",
    surface_hover="#ececea",
    surface_selected="#e6edf5",
    surface_input="#ffffff",
    text_primary="#292928",
    text_secondary="#676764",
    text_muted="#898985",
    border_subtle="#deded9",
    border_focus="#6c89a9",
    canvas_boundary="#ededea",
    accent="#496d91",
    success="#47785a",
    warning="#a56c1d",
    danger="#a54a4a",
    disabled="#aaa9a5",
    masked="#8d819d",
    control_radius=5,
    space_small=4,
    space_medium=8,
    space_large=12,
)

DARK_TOKENS = DesignTokens(
    surface="#2b2b29",
    surface_sidebar="#292927",
    surface_central="#2d2d2b",
    surface_inspector="#2a2a28",
    surface_hover="#373735",
    surface_selected="#35404c",
    surface_input="#20201e",
    text_primary="#ecece8",
    text_secondary="#b4b4ae",
    text_muted="#8d8d87",
    border_subtle="#464643",
    border_focus="#7b9abd",
    canvas_boundary="#41413e",
    accent="#86a9cd",
    success="#74a887",
    warning="#d0a24f",
    danger="#d27b7b",
    disabled="#6b6b66",
    masked="#aa9db8",
    control_radius=5,
    space_small=4,
    space_medium=8,
    space_large=12,
)

LIGHT_INDICATORS = SemanticIndicatorTokens(
    error="#dc2626",
    warning="#e87800",
    accent="#1479d1",
    success="#159447",
    violet="#8b3fd6",
)

DARK_INDICATORS = SemanticIndicatorTokens(
    error="#ff5c5c",
    warning="#ffad32",
    accent="#55a7ff",
    success="#55c878",
    violet="#c084fc",
)


def _color_scheme_from_qt(
    scheme: Qt.ColorScheme,
    application: QApplication,
) -> ColorScheme:
    if scheme is Qt.ColorScheme.Dark:
        return ColorScheme.DARK
    if scheme is Qt.ColorScheme.Light:
        return ColorScheme.LIGHT
    window_color = (
        application.style().standardPalette().color(QPalette.ColorRole.Window)
    )
    return ColorScheme.DARK if window_color.lightness() < 128 else ColorScheme.LIGHT


def system_color_scheme(application: QApplication) -> ColorScheme:
    """Return Qt's current system scheme, with a palette fallback."""
    return _color_scheme_from_qt(application.styleHints().colorScheme(), application)


def tokens_for(scheme: ColorScheme) -> DesignTokens:
    """Return semantic chrome tokens for ``scheme``."""
    return DARK_TOKENS if scheme is ColorScheme.DARK else LIGHT_TOKENS


def indicator_tokens_for(scheme: ColorScheme) -> SemanticIndicatorTokens:
    """Return saturated colors intended only for small semantic marks."""

    return DARK_INDICATORS if scheme is ColorScheme.DARK else LIGHT_INDICATORS


@cache
def _control_glyphs(color: str) -> TemporaryDirectory[str]:
    """Keep token-colored SVGs available to Qt's stylesheet URL loader."""

    directory = TemporaryDirectory(prefix="ezqens-controls-")
    for template in (Path(__file__).parent / "assets" / "controls").glob("*.svg"):
        svg = template.read_text(encoding="utf-8").replace("currentColor", color)
        (Path(directory.name) / template.name).write_text(svg, encoding="utf-8")
    return directory


def application_stylesheet(tokens: DesignTokens) -> str:
    """Build the restrained stylesheet for application chrome only."""

    layout = DEFAULT_LAYOUT_TOKENS
    controls = Path(_control_glyphs(tokens.text_secondary).name).as_posix()
    indicators = indicator_tokens_for(
        ColorScheme.DARK if tokens is DARK_TOKENS else ColorScheme.LIGHT,
    )
    series_styles = "\n".join(
        f'QLabel[lorentzianSeries="{index}"], '
        f'QToolButton[lorentzianSeries="{index}"] {{ color: {color}; }}'
        for index, color in enumerate(SCIENTIFIC_LORENTZIAN_COLORS)
    )
    return f"""
QMainWindow, #applicationShell, QSplitter {{
    background: {tokens.surface};
    color: {tokens.text_primary};
}}
#centralScientificWorkspace, #centralHeader {{
    background: {tokens.surface_central};
}}
#workspaceSidebar {{
    background: {tokens.surface_sidebar};
}}
#inspectorPanel,
#inspectorScrollArea,
#inspectorScrollViewport,
#inspectorScrollBody {{
    background: {tokens.surface_inspector};
}}
#inspectorScrollArea {{
    border: 0;
}}
QLabel {{
    color: {tokens.text_primary};
}}
QLabel[secondary="true"] {{
    color: {tokens.text_secondary};
}}
QLabel[muted="true"] {{
    color: {tokens.text_muted};
}}
{series_styles}
#workspaceTitle, #inspectorTitle, #maskTaskTitle, #qAssignmentTitle,
#manualFitTitle,
#ezqensDialogTitle {{
    font-size: {TYPOGRAPHY.task_title_size}px;
    font-weight: {TYPOGRAPHY.task_title_weight};
}}
QPushButton, QToolButton {{
    background: transparent;
    border: 1px solid {tokens.border_subtle};
    border-radius: {tokens.control_radius}px;
    color: {tokens.text_primary};
    font-size: {TYPOGRAPHY.control_size}px;
    font-weight: {TYPOGRAPHY.control_weight};
    min-height: {layout.control_height - 4}px;
    padding: 4px {layout.control_horizontal_padding}px;
    qproperty-iconSize: {layout.control_icon_size}px;
}}
QPushButton:hover, QToolButton:hover {{
    background: {tokens.surface_hover};
}}
QPushButton:pressed, QToolButton:pressed {{
    background: {tokens.surface_selected};
}}
QPushButton:focus, QToolButton:focus {{
    border-color: {tokens.border_focus};
}}
QPushButton:disabled, QToolButton:disabled {{
    background: transparent;
    border-color: {tokens.canvas_boundary};
    color: {tokens.disabled};
}}
QComboBox, QLineEdit, QPlainTextEdit, QAbstractSpinBox {{
    background: {tokens.surface_input};
    border: 1px solid {tokens.border_subtle};
    border-radius: {tokens.control_radius}px;
    color: {tokens.text_primary};
    font-size: {TYPOGRAPHY.control_size}px;
    font-weight: {TYPOGRAPHY.control_weight};
    padding: 3px {layout.control_horizontal_padding - 2}px;
}}
QComboBox:hover, QLineEdit:hover, QPlainTextEdit:hover, QAbstractSpinBox:hover {{
    border-color: {tokens.border_focus};
}}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QAbstractSpinBox:focus {{
    border: 1px solid {tokens.border_focus};
}}
QComboBox:disabled, QLineEdit:disabled, QPlainTextEdit:disabled,
QAbstractSpinBox:disabled {{
    background: {tokens.surface};
    color: {tokens.disabled};
}}
QComboBox {{
    padding-right: 20px;
}}
QComboBox::drop-down {{
    border: 0;
    width: 18px;
}}
QComboBox::down-arrow, QAbstractSpinBox::down-arrow {{
    image: url("{controls}/down.svg");
    width: 10px;
    height: 10px;
}}
QAbstractSpinBox {{
    padding-right: 18px;
}}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border;
    width: 16px;
    border: 0;
    border-left: 1px solid {tokens.border_subtle};
}}
QAbstractSpinBox::up-button {{
    subcontrol-position: top right;
}}
QAbstractSpinBox::down-button {{
    subcontrol-position: bottom right;
}}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
    background: {tokens.surface_selected};
}}
QAbstractSpinBox::up-arrow {{
    image: url("{controls}/up.svg");
    width: 10px;
    height: 10px;
}}
QCheckBox, QRadioButton {{
    color: {tokens.text_primary};
    spacing: {tokens.space_small}px;
}}
QCheckBox:disabled, QRadioButton:disabled {{
    color: {tokens.disabled};
}}
QCheckBox::indicator, QRadioButton::indicator, QTreeWidget::indicator {{
    width: 11px;
    height: 11px;
    border: 1px solid {tokens.text_muted};
    border-radius: 3px;
    background: {tokens.surface_input};
}}
QCheckBox::indicator:checked, QTreeWidget::indicator:checked {{
    image: url("{controls}/check.svg");
    border-color: {tokens.accent};
    background: {tokens.surface_selected};
}}
QCheckBox::indicator:indeterminate, QTreeWidget::indicator:indeterminate {{
    image: url("{controls}/mixed.svg");
    border-color: {tokens.accent};
}}
QRadioButton::indicator {{
    border-radius: 6px;
}}
QRadioButton::indicator:checked {{
    width: 7px;
    height: 7px;
    border: 3px solid {tokens.surface_selected};
    background: {tokens.accent};
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled,
QTreeWidget::indicator:disabled {{
    border-color: {tokens.disabled};
    background: {tokens.surface};
}}
#newProjectButton, #importDataButton, #exportButton {{
    background: {tokens.surface};
    min-height: {layout.control_height}px;
    text-align: center;
}}
QToolButton[controlKind="split"]::menu-button {{
    width: 22px;
    border-left: 1px solid transparent;
}}
QToolButton[controlKind="split"]::menu-button:hover {{
    background: {tokens.surface_hover};
}}
QToolButton[controlKind="split"]::menu-button:pressed {{
    background: {tokens.surface_selected};
}}
QToolButton[controlKind="split"]::menu-arrow {{
    width: 7px;
}}
#groupNavigationLabel {{
    font-size: {TYPOGRAPHY.control_size}px;
    font-weight: {TYPOGRAPHY.control_weight};
}}
#datasetMetadataStatus, #qEditorPreview, #qEditorStatus,
#inspectorSourceTitle, #inspectorSourceMetadata {{
    font-size: {TYPOGRAPHY.secondary_size}px;
}}
#groupSpinBox {{
    background: {tokens.surface_input};
    color: {tokens.text_primary};
    padding: 2px 18px 2px 4px;
}}
#inspectorButton {{
    border-color: transparent;
    border-radius: {tokens.control_radius}px;
    padding: 3px;
}}
#inspectorButton:hover {{
    border-color: {tokens.border_subtle};
}}
#inspectorButton:checked {{
    background: {tokens.surface_selected};
    border-color: transparent;
}}
#overviewToggleButton:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
}}
#centralManualFitButton, #centralAutoFitButton {{
    border-color: transparent;
}}
#centralManualFitButton:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
}}
QToolButton[compactDisclosure="true"] {{
    qproperty-iconSize: 9px;
}}
QToolButton[compactDisclosure="true"]::menu-indicator {{
    image: none;
    width: 0;
}}
#maskTaskBar QToolButton:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
}}
#maskTaskBar QToolButton {{
    min-height: {layout.control_height - 4}px;
}}
#qAssignmentEditor {{
    border: 0;
}}
#inspectorSourceTitle {{
    font-weight: 600;
    margin-top: 4px;
}}
#inspectorSourceMetadata {{
    line-height: 1.2;
}}
#manualFitEditor {{
    border: 0;
}}
#manualDiagnosticsToggle,
#manualResultDiagnosticsToggle,
#inspectorDatasetToggle,
#inspectorSourceToggle {{
    border-color: transparent;
    padding-left: 0;
    padding-right: 2px;
}}
#manualDiagnosticsDetails,
#manualResultDiagnosticsDetails {{
    font-size: {TYPOGRAPHY.secondary_size}px;
}}
#manualInteractionInstruction {{
    background: {tokens.surface_selected};
    border: 1px solid {tokens.border_subtle};
    border-radius: {tokens.control_radius}px;
    color: {tokens.text_primary};
    padding: 4px 7px;
}}
#spectrumInteractionFrame {{
    border: 1px solid transparent;
}}
#spectrumInteractionFrame[manualInteractionActive="true"] {{
    border-color: {indicators.accent};
}}
#manualModelSummary, #manualFitReadiness {{
    font-size: {TYPOGRAPHY.secondary_size}px;
}}
#manualRunFitButton {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
    font-weight: 600;
}}
#manualFitResultSection {{
    border-top: 1px solid {tokens.canvas_boundary};
}}
#manualFitResultToggle {{
    font-weight: 600;
}}
#manualFitResultSummary,
#manualFitResultSection QLabel[secondary="true"] {{
    font-size: {TYPOGRAPHY.secondary_size}px;
    color: {tokens.text_secondary};
}}
#manualFitResultImportant {{
    color: {indicators.warning};
}}
#manualFitResultSection QLabel[activeBound="true"] {{
    color: {indicators.warning};
}}
#manualFunctionSection {{
    border-top: 1px solid {tokens.canvas_boundary};
}}
#manualFunctionTitle {{
    font-weight: 600;
}}
#manualParameterCell {{
    border: 0;
    background: transparent;
}}
#manualParameterCell[manualWarning="true"] QLineEdit {{
    border-color: {indicators.warning};
}}
#manualParameterCell QLineEdit {{
    min-height: {DEFAULT_LAYOUT_TOKENS.control_height - 8}px;
    padding: 2px 3px;
}}
#manualParameterHeader, #manualBoundsSeparator {{
    font-size: {TYPOGRAPHY.secondary_size}px;
    color: {tokens.text_secondary};
}}
#manualFitEditor QToolButton[fixedControl="true"],
#manualFitEditor QToolButton[chainControl="true"],
#manualFitEditor QToolButton[boundsControl="true"] {{
    min-width: 18px;
    max-width: 20px;
    padding: 1px;
    border-color: transparent;
}}
#manualFitEditor QLineEdit[boundsEnabled="false"] {{
    color: {tokens.text_muted};
}}
#manualComponentRowLabel {{
    min-width: 20px;
    max-width: 32px;
    padding: 1px;
    border-color: transparent;
}}
#manualFitEditor QToolButton[fixedControl="true"]:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
}}
#manualFitEditor QToolButton[boundsControl="true"]:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
}}
#manualFitEditor QToolButton[chainControl="true"][tieColor="accent"] {{
    color: {indicators.accent};
}}
#manualFitEditor QToolButton[chainControl="true"][tieColor="amber"] {{
    color: {indicators.warning};
}}
#manualFitEditor QToolButton[chainControl="true"][tieColor="violet"] {{
    color: {indicators.violet};
}}
#fitToAllQDialog QCheckBox[tieColor="accent"] {{
    color: {indicators.accent};
}}
#fitToAllQDialog QCheckBox[tieColor="amber"] {{
    color: {indicators.warning};
}}
#fitToAllQDialog QCheckBox[tieColor="violet"] {{
    color: {indicators.violet};
}}
#fitAllQTransferTitle {{
    font-weight: 600;
}}
#manualFitAllQButton, #manualSaveResultButton, #manualSaveResultAsButton {{
    min-height: {DEFAULT_LAYOUT_TOKENS.control_height - 4}px;
}}
QTreeWidget {{
    background: transparent;
    border: 0;
    color: {tokens.text_primary};
    show-decoration-selected: 0;
}}
QTreeWidget::viewport {{
    background: transparent;
}}
QTreeWidget::branch:has-children:closed {{
    image: url("{controls}/right.svg");
}}
QTreeWidget::branch:has-children:open {{
    image: url("{controls}/down.svg");
}}
QTreeWidget::item {{
    border-radius: 4px;
    padding: 4px;
}}
QTreeWidget::item:hover {{
    background: {tokens.surface_hover};
}}
QTreeWidget::item:focus {{
    border: 1px solid {tokens.border_focus};
}}
QScrollBar {{
    background: {tokens.surface_input};
    border: 0;
}}
QScrollBar:vertical {{ width: 10px; }}
QScrollBar:horizontal {{ height: 10px; }}
QScrollBar::handle {{
    background: {tokens.text_muted};
    border: 2px solid {tokens.surface_input};
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: {tokens.text_secondary}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{
    background: transparent;
    border: 0;
}}
QSplitter::handle:horizontal {{
    width: 8px;
    border-left: 1px solid {tokens.border_subtle};
}}
QSplitter::handle:horizontal:hover {{
    border-left-color: {tokens.border_focus};
}}
QSplitter::handle:horizontal:pressed {{
    border-left-color: {tokens.accent};
}}
QMenuBar, QMenu {{
    background: {tokens.surface};
    color: {tokens.text_primary};
}}
QMenu::item:selected {{
    background: {tokens.surface_selected};
}}
QMenu::separator {{
    height: 1px;
    background: {tokens.border_subtle};
    margin: 4px 8px;
}}
#ezqensDialog, #autoFitDialog {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_subtle};
}}
#autoFitCandidateList {{
    background: {tokens.surface_input};
    border: 1px solid {tokens.border_subtle};
    border-radius: {tokens.control_radius}px;
    color: {tokens.text_primary};
}}
#autoFitCandidateList::item {{
    padding: 0;
    margin: 0;
}}
#autoFitCandidateList::item:selected {{
    background: {tokens.surface_selected};
    color: {tokens.text_primary};
}}
#autoFitCandidateStatusDot {{
    min-width: 8px;
    max-width: 8px;
    min-height: 8px;
    max-height: 8px;
    border-radius: 4px;
}}
#autoFitCandidateStatusDot[executionState="red"] {{
    background: {indicators.error};
}}
#autoFitCandidateStatusDot[executionState="orange"] {{
    background: {indicators.warning};
}}
#autoFitCandidateStatusDot[executionState="green"] {{
    background: {indicators.success};
}}
#autoFitCandidateReducedChiSquare,
#autoFitCandidateRecommendation {{
    font-size: {TYPOGRAPHY.secondary_size}px;
}}
#autoFitDialog QToolButton[viewToggle="true"],
#parameterViewer QToolButton[viewToggle="true"] {{
    background: transparent;
    border-color: {tokens.border_subtle};
    border-radius: {tokens.control_radius + 2}px;
    padding-left: {layout.control_horizontal_padding - 2}px;
    padding-right: {layout.control_horizontal_padding - 2}px;
}}
#autoFitDialog QToolButton[viewToggle="true"]:hover,
#parameterViewer QToolButton[viewToggle="true"]:hover {{
    background: {tokens.surface_hover};
    border-color: {tokens.border_subtle};
}}
#autoFitDialog QToolButton[viewToggle="true"]:checked,
#parameterViewer QToolButton[viewToggle="true"]:checked {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
    border-style: inset;
    font-weight: 600;
}}
#autoFitUseCandidateButton {{
    background: {tokens.surface_selected};
    border-color: {tokens.border_focus};
    font-weight: 600;
}}
#ezqensDialogMessage {{
    color: {tokens.text_secondary};
}}
QPushButton[destructive="true"] {{
    color: {tokens.danger};
}}
QPushButton[destructive="true"]:hover {{
    background: {tokens.surface_hover};
    border-color: {tokens.danger};
}}
QToolTip {{
    background: {tokens.surface};
    border: 1px solid {tokens.border_subtle};
    color: {tokens.text_primary};
    font-size: {TYPOGRAPHY.tooltip_size}px;
    font-weight: {TYPOGRAPHY.control_weight};
}}
#scientificCanvas {{
    background: #ffffff;
    border: 0;
}}
#scientificCanvasSurface {{
    border: 1px solid {tokens.canvas_boundary};
}}
"""


def apply_application_theme(
    application: QApplication,
    scheme: ColorScheme | None = None,
) -> ColorScheme:
    """Apply centralized chrome styling while retaining native Qt behavior."""
    selected_scheme = scheme or system_color_scheme(application)
    tokens = tokens_for(selected_scheme)
    palette = application.palette()
    for role, value in {
        QPalette.ColorRole.Window: tokens.surface,
        QPalette.ColorRole.WindowText: tokens.text_primary,
        QPalette.ColorRole.Base: tokens.surface_input,
        QPalette.ColorRole.AlternateBase: tokens.surface_hover,
        QPalette.ColorRole.Text: tokens.text_primary,
        QPalette.ColorRole.Button: tokens.surface,
        QPalette.ColorRole.ButtonText: tokens.text_primary,
        QPalette.ColorRole.Highlight: tokens.accent,
        QPalette.ColorRole.HighlightedText: tokens.surface_input,
    }.items():
        palette.setColor(role, QColor(value))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(tokens.disabled))
    application.setPalette(palette)
    application.setStyleSheet(application_stylesheet(tokens))
    return selected_scheme


class AppearanceController(QObject):
    """Small process-local controller for the View > Appearance choice."""

    theme_changed = Signal(object)

    def __init__(self, application: QApplication) -> None:
        super().__init__(application)
        self.application = application
        self._appearance = Appearance.SYSTEM
        self._current_scheme = ColorScheme.LIGHT
        application.styleHints().colorSchemeChanged.connect(
            self.on_system_color_scheme_changed,
        )
        self._apply()

    @property
    def appearance(self) -> Appearance:
        """Return the selected appearance mode."""
        return self._appearance

    @property
    def current_scheme(self) -> ColorScheme:
        """Return the currently applied chrome color scheme."""
        return self._current_scheme

    def set_appearance(self, appearance: Appearance) -> None:
        """Select System, Light, or Dark application chrome."""
        self._appearance = appearance
        self._apply()

    def on_system_color_scheme_changed(self, scheme: Qt.ColorScheme) -> None:
        """Reapply System appearance when Qt reports an OS theme change."""
        if self._appearance is Appearance.SYSTEM:
            self._apply(_color_scheme_from_qt(scheme, self.application))

    def _apply(self, system_scheme: ColorScheme | None = None) -> None:
        if self._appearance is Appearance.LIGHT:
            scheme = ColorScheme.LIGHT
        elif self._appearance is Appearance.DARK:
            scheme = ColorScheme.DARK
        else:
            scheme = system_scheme or system_color_scheme(self.application)
        self._current_scheme = apply_application_theme(self.application, scheme)
        self.theme_changed.emit(self._current_scheme)


_appearance_controller: AppearanceController | None = None


def application_appearance_controller(
    application: QApplication,
) -> AppearanceController:
    """Return the one lightweight appearance controller for ``application``."""
    global _appearance_controller
    if (
        _appearance_controller is None
        or _appearance_controller.application is not application
    ):
        _appearance_controller = AppearanceController(application)
    return _appearance_controller
