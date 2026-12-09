"""Read-only scientific view for one imported reduced dataset."""

from __future__ import annotations

from contextlib import suppress
from typing import Any, cast

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backend_bases import (
    DrawEvent,
    KeyEvent,
    MouseButton,
    MouseEvent,
    RendererBase,
)
from matplotlib.collections import PatchCollection, PathCollection, QuadMesh
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.ticker import LogLocator, MaxNLocator
from matplotlib.transforms import Bbox
from PySide6.QtCore import QEvent, QObject, QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import (
    QActionGroup,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ezqens.batch import MultiQFitStatus
from ezqens.domain import DiagnosticSeverity, ReducedDataset, Spectrum
from ezqens.fitting import (
    ComponentFamily,
    ComponentIdentity,
    FitResult,
    ManualModelPreview,
    ModelEvaluation,
)
from ezqens.gui.display_format import (
    dataset_units_are_unknown,
    format_group_context,
    format_number,
    format_unit,
)
from ezqens.gui.icons import IconName, icon_tool_button, load_icon
from ezqens.gui.q_editor import QAssignmentDraft, QAssignmentEditor
from ezqens.gui.result_presentation import fit_lorentzian_slots, series_color
from ezqens.gui.scientific_canvas import (
    SCIENTIFIC_BACKGROUND,
    SCIENTIFIC_BACKGROUND_COLOR,
    SCIENTIFIC_COMPONENT_ALPHA,
    SCIENTIFIC_COMPONENT_LINESTYLE,
    SCIENTIFIC_COMPONENT_LINEWIDTH_PX,
    SCIENTIFIC_ELASTIC_COLOR,
    SCIENTIFIC_FIT_LINEWIDTH_PX,
    SCIENTIFIC_FIT_ZORDER,
    SCIENTIFIC_MEASURED_ZORDER,
    SCIENTIFIC_PREVIEW_COLOR,
    SCIENTIFIC_TOTAL_FIT_COLOR,
    ScientificCanvas,
    center_cell_edges,
    clamped_axes_data_point,
    current_symlog_linthresh,
    display_q_cell_bounds,
    draw_measured_spectrum,
    draw_standardized_residual,
    log_display_values,
    plot_points,
    spectrum_y_limits,
    symlog_linthresh,
    zoom_limits,
)
from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS
from ezqens.gui.workspace import (
    Q_METHOD_MIME_TYPE,
    q_method_drag_indices_from_mime_data,
)
from ezqens.preprocessing import FittingSelection
from ezqens.workflow import (
    BoundaryCoordinates,
    ManualComponentKind,
    QResult,
    ResultDisplayStatus,
)

type FitDisplayStatus = MultiQFitStatus | ResultDisplayStatus | None

Q_DISPLAY_UNIT = "Å⁻¹"
OVERVIEW_COLORMAP = "jet"
OVERVIEW_ACCENT_COLOR = "#496d91"
OVERVIEW_ACTIVE_COLOR = "#ffffff"
OVERVIEW_ACTIVE_ALPHA = 0.26
HEATMAP_MASK_FILL = "#dcdcd8"
HEATMAP_INSPECTION_MASK_FILL = "#e7e7e3"
HEATMAP_MASK_ALPHA = 0.65
HEATMAP_MASK_HATCH = "#9c9c96"
NAVIGATOR_INACTIVE_COLOR = "#8d969d"
SPECTRUM_ZOOM_DRAG_THRESHOLD_PX = 4.0
BOUNDARY_HIT_RADIUS_LOGICAL_PX = 8.0


def _fit_status_description(status: FitDisplayStatus) -> str:
    if status is None or status is MultiQFitStatus.NOT_RUN:
        return "Not run"
    return {
        MultiQFitStatus.SUCCESS: "Success",
        MultiQFitStatus.FAILED: "Failed",
        MultiQFitStatus.BLOCKED: "Blocked",
        MultiQFitStatus.EXCLUDED: "Excluded",
        ResultDisplayStatus.FITTED_CURRENT: "Success",
        ResultDisplayStatus.NEEDS_FIT: "Refit needed",
        ResultDisplayStatus.NOT_FITTED: "Not fitted",
        ResultDisplayStatus.FAILED: "Failed",
        ResultDisplayStatus.BLOCKED: "Blocked",
        ResultDisplayStatus.EXCLUDED: "Excluded",
    }[status]


def axis_label(quantity: str, unit: str) -> str:
    """Return a truthful axis label without decorating an unknown unit."""

    if unit.strip().casefold() == "unknown":
        return quantity
    return f"{quantity} ({format_unit(unit)})"


class _BoundaryValueLabel(Annotation):
    """Resolve collisions at the final renderer geometry and retain the painted box."""

    base_offset: tuple[float, float] = (0, 0)
    previous: _BoundaryValueLabel | None = None
    painted_box: Bbox | None = None

    def _label_box(self, renderer: RendererBase) -> Bbox:
        self.update_positions(renderer)
        self.update_bbox_position_size(renderer)
        patch = self.get_bbox_patch()
        assert patch is not None
        return patch.get_window_extent(renderer)

    def draw(self, renderer: RendererBase) -> None:
        figure = self.get_figure(root=True)
        assert figure is not None
        saving = figure.canvas.is_saving()
        original_position = self.get_position()
        x, y = self.base_offset
        try:
            self.set_position((x, y))
            if self.previous is not None:
                previous = self.previous._label_box(renderer)
                box = self._label_box(renderer)
                if previous.overlaps(box):
                    shift = (box.ymax - previous.ymin) / cast(
                        float, renderer.points_to_pixels(1)
                    )
                    self.set_position((x, y - shift - 2))
            super().draw(renderer)
            if not saving:
                self.painted_box = self._label_box(renderer).frozen()
        finally:
            if saving:
                self.set_position(original_position)


class ReducedDatasetView(QWidget):
    """Compact group navigation around a real Matplotlib scientific view."""

    group_changing = Signal()
    group_changed = Signal(int)
    q_assignment_requested = Signal()
    units_requested = Signal()
    q_method_dropped = Signal(int, int)
    mask_edit_requested = Signal()
    mask_rectangle_requested = Signal(int, float, float, float, float, str)
    mask_lasso_requested = Signal(int, object, str)
    mask_boundary_preview_started = Signal()
    mask_boundary_previewed = Signal(int, object, float)
    mask_boundary_requested = Signal(int, object, float)
    mask_boundary_value_requested = Signal(int, object, str)
    mask_boundary_preview_cancelled = Signal()
    mask_operation_feedback_changed = Signal(str)
    manual_fit_requested = Signal()
    manual_component_completed = Signal(object, object)
    manual_component_preview_requested = Signal(object, object)
    manual_component_cancelled = Signal()
    y_scale_changed = Signal(str)
    heatmap_scale_changed = Signal(str)
    save_spectrum_requested = Signal()
    save_overview_requested = Signal()
    drag_tool_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("reducedDatasetView")
        self.setAcceptDrops(True)
        self.overview_canvas = ScientificCanvas()
        self.overview_canvas.setObjectName("overviewScientificCanvas")
        self.overview_canvas.setMinimumHeight(48)
        self.overview_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        self.overview_canvas.setMinimumWidth(160)
        self.canvas = ScientificCanvas()
        self.q_editor = QAssignmentEditor()
        self.dataset: ReducedDataset | None = None
        self.overview_source_dataset: ReducedDataset | None = None
        self.selection: FittingSelection | None = None
        self.mask_inspection_mode = False
        self.mask_edit_available = False
        self._mask_tool: str | None = None
        self.mask_operation = "exclude"
        self.mask_operation_feedback = "Exclude"
        self._mask_points: list[tuple[float, float]] = []
        self._mask_press_pixel: tuple[float, float] | None = None
        self._mask_dragged = False
        self._boundary_drag_side: str | None = None
        self._boundary_drag_start: float | None = None
        self._boundary_press_x: float | None = None
        self._boundary_moved_horizontally = False
        self._boundary_preview_value: float | None = None
        self._mask_inspection_spans: tuple[Rectangle, ...] = ()
        self._boundary_preview_spans: tuple[Rectangle, ...] | None = None
        self._mask_interaction_enabled = True
        self._boundary_handle_artists: dict[str, Line2D] = {}
        self._boundary_handle_positions: dict[str, float] = {}
        self._boundary_labels: dict[str, _BoundaryValueLabel] = {}
        self._boundary_edit_places = 2
        self._boundary_value_editor: QLineEdit | None = None
        self._mask_boundary_coordinates: tuple[BoundaryCoordinates, ...] | None = None
        self._mask_preview_rectangle: Rectangle | None = None
        self._mask_preview_line: Line2D | None = None
        self._manual_component_kind: ManualComponentKind | None = None
        self._manual_interaction_start: tuple[float, float] | None = None
        self._manual_pending_hints: dict[str, float] | None = None
        self._manual_painted_hints: dict[str, float] | None = None
        self._manual_painted_since_press = False
        self._manual_preview: ManualModelPreview | None = None
        self._manual_fit_result: FitResult | None = None
        self._manual_result_slots: dict[ComponentIdentity, int] = {}
        self._manual_pending_evaluation: ModelEvaluation | None = None
        self._manual_emphasized_components: frozenset[ComponentIdentity] = frozenset()
        self.current_group_index = 0
        self._navigation_press_group: int | None = None
        self.overview_axes: Axes | None = None
        self.overview_q_axis: object | None = None
        self.navigator_axes: Axes | None = None
        self.spectrum_axes: Axes | None = None
        self.residual_axes: Axes | None = None
        self.standardized_residual_line: Line2D | None = None
        self.overview_meshes: tuple[QuadMesh, ...] = ()
        self.overview_x_cell_bounds: tuple[tuple[float, float], ...] = ()
        self.overview_active_highlight: Rectangle | None = None
        self.navigator_active_highlight: PathCollection | None = None
        self.overview_fit_status_markers: PathCollection | None = None
        self.navigator_fit_status_markers: PathCollection | None = None
        self._overview_q_label_artists: tuple[Text, ...] = ()
        self._navigator_q_label_artists: tuple[Text, ...] = ()
        self._overview_label_indices: tuple[int, ...] = ()
        self._navigator_label_indices: tuple[int, ...] = ()
        self._overview_scale_base_xlim: tuple[float, float] | None = None
        self._navigator_scale_base_xlim: tuple[float, float] | None = None
        self._q_scale_layout_width: float | None = None
        self.spectrum_q_title: Text | None = None
        self.spectrum_log_empty_message: Text | None = None
        self._spectrum_x_limits: tuple[float, float] | None = None
        self._manual_spectrum_x_view = False
        self._spectrum_y_limits: tuple[float, float] | None = None
        self._spectrum_zoom_start: tuple[float, float] | None = None
        self._spectrum_zoom_start_display: tuple[float, float] | None = None
        self._spectrum_zoom_rectangle: Rectangle | None = None
        self._spectrum_pan_start: (
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None
        ) = None
        self.overview_visible = True
        self._navigation_enabled = True
        self._fit_statuses: tuple[FitDisplayStatus, ...] = ()
        self._processing_group_index: int | None = None
        self.y_scale = "linear"
        self.heatmap_scale = "linear"
        self.y_range_locked = True
        self._locked_y_limits: tuple[float, float] | None = None
        self._overview_surface = SCIENTIFIC_BACKGROUND
        self._overview_text = "#292928"
        self._overview_border = "#deded9"
        self._overview_accent = OVERVIEW_ACCENT_COLOR
        self._fit_status_success = "#159447"
        self._fit_status_warning = "#e87800"
        self._fit_status_danger = "#dc2626"
        self._fit_status_muted = NAVIGATOR_INACTIVE_COLOR

        self.previous_button = QToolButton()
        self.previous_button.setObjectName("previousGroupButton")
        self.previous_button.setText("‹")
        self.previous_button.setToolTip("Previous Group")
        self.previous_button.clicked.connect(self.previous_group)

        self.group_navigation_label = QLabel("Group")
        self.group_navigation_label.setObjectName("groupNavigationLabel")
        self.group_navigation_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.group_spinbox = QSpinBox()
        self.group_spinbox.setObjectName("groupSpinBox")
        self.group_spinbox.setRange(1, 1)
        self.group_spinbox.setKeyboardTracking(False)
        self.group_spinbox.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons,
        )
        self.group_spinbox.setFixedWidth(58)
        self.group_spinbox.valueChanged.connect(self._group_number_changed)

        self.next_button = QToolButton()
        self.next_button.setObjectName("nextGroupButton")
        self.next_button.setText("›")
        self.next_button.setToolTip("Next Group")
        self.next_button.clicked.connect(self.next_group)

        self.reset_view_button = icon_tool_button("Reset View")
        self.box_zoom_button = icon_tool_button("Box Zoom")
        self.pan_button = icon_tool_button("Pan")
        self.drag_tool_group = QButtonGroup(self)
        for button in (self.box_zoom_button, self.pan_button):
            button.setCheckable(True)
            self.drag_tool_group.addButton(button)
            button.clicked.connect(self._select_view_tool)
        self.box_zoom_button.setChecked(True)
        self.reset_view_button.clicked.connect(self.reset_view)
        self.spectrum_view_tools = QWidget(self.canvas)
        self.spectrum_view_tools.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.spectrum_view_tools.setContextMenuPolicy(
            Qt.ContextMenuPolicy.PreventContextMenu
        )
        toolbar = QHBoxLayout(self.spectrum_view_tools)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(DEFAULT_LAYOUT_TOKENS.toolbar_spacing)
        for button in (self.reset_view_button, self.box_zoom_button, self.pan_button):
            toolbar.addWidget(button)
        toolbar.setSizeConstraint(QHBoxLayout.SizeConstraint.SetFixedSize)
        self.spectrum_view_tools.hide()

        self.metadata_status_label = QLabel()
        self.metadata_status_label.setObjectName("datasetMetadataStatus")
        self.metadata_status_label.setMaximumWidth(150)
        self.metadata_status_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

        self.overview_toggle_button = QToolButton()
        self.overview_toggle_button.setObjectName("overviewToggleButton")
        self.overview_toggle_button.setCheckable(True)
        self.overview_toggle_button.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.overview_toggle_button.clicked.connect(self._toggle_overview)
        self.series_slots: dict[ComponentIdentity, int] = {}

        self.controls_container = QWidget(self)
        self.controls_container.setObjectName("datasetControls")
        self.controls_container.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        self.navigation_widget = QWidget(self.controls_container)
        self.navigation_widget.setObjectName("groupNavigationControls")
        navigation = QHBoxLayout(self.navigation_widget)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.setSpacing(5)
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.group_navigation_label)
        navigation.addWidget(self.group_spinbox)
        navigation.addWidget(self.next_button)
        self.right_control_block = QWidget(self.controls_container)
        self.right_control_block.setObjectName("overviewRightControls")
        self.right_control_block.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Preferred,
        )
        actions = QGridLayout(self.right_control_block)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setHorizontalSpacing(5)
        actions.setVerticalSpacing(4)
        actions.setRowStretch(2, 1)
        controls = QHBoxLayout(self.controls_container)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        controls.addWidget(self.overview_canvas, 1)
        controls.addWidget(self.right_control_block)
        self._navigation_layout = navigation
        self._actions_layout = actions
        self._controls_layout = controls
        self._configure_overview_control_layout()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.controls_container)
        self.overview_provenance_label = QLabel()
        self.overview_provenance_label.setProperty("secondary", True)
        self.overview_provenance_label.setWordWrap(True)
        self.overview_provenance_label.hide()
        layout.addWidget(self.overview_provenance_label)
        layout.addWidget(self.q_editor)
        self.manual_interaction_instruction = QLabel()
        self.manual_interaction_instruction.setObjectName(
            "manualInteractionInstruction",
        )
        self.manual_interaction_instruction.setWordWrap(True)
        self.manual_interaction_instruction.hide()
        layout.addWidget(self.manual_interaction_instruction)
        self.spectrum_interaction_frame = QFrame(self)
        self.spectrum_interaction_frame.setObjectName("spectrumInteractionFrame")
        self.spectrum_interaction_frame.setProperty("manualInteractionActive", False)
        spectrum_layout = QVBoxLayout(self.spectrum_interaction_frame)
        spectrum_layout.setContentsMargins(1, 1, 1, 1)
        spectrum_layout.setSpacing(0)
        spectrum_layout.addWidget(self.canvas)
        layout.addWidget(self.spectrum_interaction_frame, 1)
        self.content_layout = layout

        self._update_overview_toggle()
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._show_spectrum_context_menu)
        self.overview_canvas.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.overview_canvas.setToolTip(
            "Click to select a Group. Double-click a Q label to edit Q assignment.",
        )
        self.overview_canvas.customContextMenuRequested.connect(
            self._show_overview_context_menu,
        )
        for widget in (
            self.previous_button,
            self.group_navigation_label,
            self.group_spinbox,
            self.next_button,
        ):
            widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            widget.customContextMenuRequested.connect(
                lambda position, source=widget: self._show_navigation_q_context_menu(
                    source,
                    position,
                ),
            )
        self.overview_canvas.mpl_connect("button_press_event", self._on_button_press)
        self.overview_canvas.mpl_connect(
            "button_press_event",
            self._on_overview_units_press,
        )
        self.overview_canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.overview_canvas.mpl_connect(
            "button_release_event",
            self._on_button_release,
        )
        self.overview_canvas.mpl_connect("scroll_event", self._on_scroll)
        self.overview_canvas.mpl_connect(
            "draw_event",
            self._refresh_labels_after_canvas_resize,
        )
        self.canvas.mpl_connect("button_press_event", self._on_spectrum_button_press)
        self.canvas.mpl_connect("button_press_event", self._on_spectrum_q_press)
        self.canvas.mpl_connect(
            "button_press_event",
            self._on_spectrum_units_press,
        )
        self.canvas.mpl_connect("motion_notify_event", self._on_spectrum_mouse_motion)
        self.canvas.mpl_connect(
            "figure_leave_event", lambda _event: self.canvas.setToolTip("")
        )
        self.canvas.mpl_connect(
            "button_release_event",
            self._on_spectrum_button_release,
        )
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("key_press_event", self._on_spectrum_key_press)
        self.canvas.mpl_connect("draw_event", self._record_manual_paint)
        self.canvas.mpl_connect("draw_event", self._position_spectrum_view_tools)
        self.canvas.installEventFilter(self)
        self.installEventFilter(self)
        self.q_editor.q_center_draft_changed.connect(self._draw_q_center_draft)
        self._cancel_component_shortcut = QShortcut(
            QKeySequence(Qt.Key.Key_Escape), self
        )
        self._cancel_component_shortcut.setEnabled(False)
        self._cancel_component_shortcut.activated.connect(
            self.cancel_manual_component_interaction
        )
        for canvas in (self.canvas, self.overview_canvas):
            canvas.gesture.active_changed.connect(self._sync_component_escape)
        for control in (
            self.previous_button,
            self.group_spinbox,
            self.next_button,
            self.overview_toggle_button,
        ):
            control.setMinimumHeight(DEFAULT_LAYOUT_TOKENS.control_height)
        self._navigation_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.row_spacing)
        self._actions_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.row_spacing)
        self._controls_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.row_spacing)
        self.content_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.section_spacing)

    def open_dataset(
        self,
        dataset: ReducedDataset,
        *,
        overview_source: ReducedDataset | None = None,
        group_index: int = 0,
        y_scale: str = "linear",
        heatmap_scale: str = "linear",
        q_draft: QAssignmentDraft | None = None,
    ) -> None:
        """Open real imported data at a validated Group without changing arrays."""

        if not 0 <= group_index < len(dataset.spectra):
            raise ValueError("group index is outside the dataset")
        if y_scale not in {"linear", "symlog", "log"}:
            raise ValueError("y scale must be 'linear', 'symlog', or 'log'")
        if heatmap_scale not in {"linear", "log"}:
            raise ValueError("heatmap scale must be 'linear' or 'log'")

        self._end_navigation_drag()
        self.canvas.gesture.finish()
        self.cancel_manual_component_interaction()
        self.dataset = dataset
        self.overview_source_dataset = overview_source
        self.selection = None
        self._mask_boundary_coordinates = None
        self._manual_preview = None
        self._manual_fit_result = None
        self._manual_pending_evaluation = None
        self._fit_statuses = tuple(None for _ in dataset.spectra)
        self._processing_group_index = None
        self.mask_inspection_mode = False
        self.current_group_index = group_index
        self._spectrum_x_limits = None
        self._manual_spectrum_x_view = False
        self._spectrum_y_limits = None
        self.y_scale = y_scale
        self.heatmap_scale = heatmap_scale
        self.y_range_locked = True
        self._locked_y_limits = None
        blocker = QSignalBlocker(self.group_spinbox)
        self.group_spinbox.setRange(1, len(dataset.spectra))
        self.group_spinbox.setValue(group_index + 1)
        del blocker
        if not self.q_editor.isHidden():
            with QSignalBlocker(self.q_editor):
                self.q_editor.open_for_dataset(dataset, q_draft)
        self._update_metadata_status()
        self._draw(preserve_view=False)

    def set_selection(
        self, selection: FittingSelection | None, *, preserve_view: bool = True
    ) -> None:
        """Set the validated effective selection used for display only."""

        if selection is not None and self.dataset is not None:
            if len(selection.dataset.spectra) != len(self.dataset.spectra):
                raise ValueError("selection does not match the open dataset")
        if selection is not self.selection:
            self.canvas.gesture.finish()
            self.cancel_manual_component_interaction()
        self.selection = selection
        if self.dataset is not None:
            self._draw(preserve_view=preserve_view)

    def set_mask_boundary_coordinates(
        self,
        coordinates: tuple[BoundaryCoordinates, ...] | None,
    ) -> None:
        """Set immutable Boundary-owned coordinates for the next Mask redraw."""

        if coordinates is not None and self.dataset is not None:
            if len(coordinates) != len(self.dataset.spectra):
                raise ValueError("boundary coordinates do not match the open dataset")
        if coordinates != self._mask_boundary_coordinates:
            self.cancel_active_mask_gesture()
        self._mask_boundary_coordinates = coordinates

    def set_mask_inspection_mode(self, enabled: bool) -> None:
        """Reveal excluded points only while the focused Mask task is active."""

        if self.mask_inspection_mode == enabled:
            return
        self.canvas.gesture.finish()
        self.mask_inspection_mode = enabled
        if self.dataset is not None:
            self._draw()

    def set_mask_edit_available(self, available: bool) -> None:
        """Expose Mask commands only when the application has a saved baseline."""

        self.mask_edit_available = available

    def set_mask_tool(self, tool: str | None) -> None:
        """Select one compact task-only plot editing tool."""

        if tool not in {None, "boundary", "rectangle", "lasso"}:
            raise ValueError("unknown mask editing tool")
        if tool is None:
            self.box_zoom_button.setChecked(True)
        self._change_mask_tool(tool)

    def _select_view_tool(self) -> None:
        self.cancel_manual_component_interaction()
        self._change_mask_tool(None)

    def _change_mask_tool(self, tool: str | None) -> None:
        self.canvas.gesture.finish()
        self._cancel_mask_gesture()
        if tool != self._mask_tool:
            self.cancel_manual_component_interaction()
        self._mask_tool = tool
        if tool is None and self.pan_button.isChecked():
            self.canvas.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.canvas.unsetCursor()
        self.drag_tool_changed.emit()

    def set_view_tool_icon_color(self, color: str) -> None:
        for button, icon in (
            (self.reset_view_button, IconName.HOUSE),
            (self.box_zoom_button, IconName.ZOOM_IN),
            (self.pan_button, IconName.HAND),
        ):
            button.setIcon(load_icon(icon, color))

    def set_mask_interaction_enabled(self, enabled: bool) -> None:
        """Block task gestures while a fit owns the displayed selection."""

        self._mask_interaction_enabled = enabled
        if not enabled:
            self._cancel_mask_gesture()

    def set_mask_operation(self, operation: str) -> None:
        """Set the persistent Rectangle/Lasso operation without touching data."""

        if operation not in {"exclude", "restore"}:
            raise ValueError("mask operation must be 'exclude' or 'restore'")
        if operation != self.mask_operation and self._mask_tool in {
            "rectangle",
            "lasso",
        }:
            self.cancel_active_mask_gesture()
        self.mask_operation = operation
        self._set_mask_operation_feedback(operation, inverted=False)

    def open_q_editor(self, draft: QAssignmentDraft | None = None) -> None:
        """Reveal the one inline Q editor directly below the overview."""

        self.q_editor.open_for_dataset(self._require_dataset(), draft)

    def clear_dataset(self) -> None:
        """Clear the scientific view when its Workspace object is removed."""

        self._end_navigation_drag()
        self.canvas.gesture.finish()
        self.cancel_manual_component_interaction()
        self._cancel_spectrum_zoom()
        self.cancel_active_mask_gesture()
        self._close_boundary_value_editor()
        self._boundary_labels.clear()
        self._mask_inspection_spans = ()
        self.dataset = None
        self.canvas.gesture.forget_paint()
        self.overview_canvas.gesture.forget_paint()
        self.overview_source_dataset = None
        self.overview_provenance_label.clear()
        self.overview_provenance_label.hide()
        self.selection = None
        self._manual_preview = None
        self._manual_fit_result = None
        self._manual_pending_evaluation = None
        self.overview_axes = None
        self.overview_q_axis = None
        self.navigator_axes = None
        self.spectrum_view_tools.hide()
        self.spectrum_axes = None
        self.residual_axes = None
        self.standardized_residual_line = None
        self.overview_meshes = ()
        self.overview_x_cell_bounds = ()
        self.overview_active_highlight = None
        self.navigator_active_highlight = None
        self.overview_fit_status_markers = None
        self.navigator_fit_status_markers = None
        self._fit_statuses = ()
        self._processing_group_index = None
        self._overview_q_label_artists = ()
        self._navigator_q_label_artists = ()
        self.spectrum_q_title = None
        self._spectrum_x_limits = None
        self._spectrum_y_limits = None
        self.q_editor.hide()
        self.q_editor.dataset = None
        self.overview_canvas.figure.clear()
        self.canvas.figure.clear()
        self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(Q_METHOD_MIME_TYPE):
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(Q_METHOD_MIME_TYPE):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if not event.mimeData().hasFormat(Q_METHOD_MIME_TYPE):
            event.ignore()
            return
        project_index, method_index = q_method_drag_indices_from_mime_data(
            event.mimeData().data(Q_METHOD_MIME_TYPE),
        )
        if project_index is None or method_index is None:
            event.ignore()
            return
        self.q_method_dropped.emit(project_index, method_index)
        event.acceptProposedAction()

    def replace_dataset(
        self,
        dataset: ReducedDataset,
        *,
        overview_source: ReducedDataset | None = None,
        allow_group_count_change: bool = False,
    ) -> None:
        """Refresh an opened dataset and its optional preserved overview source."""

        current_dataset = self._require_dataset()
        if not allow_group_count_change and len(dataset.spectra) != len(
            current_dataset.spectra
        ):
            raise ValueError("dataset replacement must preserve the number of groups")
        if (
            dataset is not current_dataset
            or overview_source is not self.overview_source_dataset
        ):
            self._end_navigation_drag()
            self.canvas.gesture.finish()
            self.cancel_manual_component_interaction()
        self.dataset = dataset
        self.overview_source_dataset = overview_source
        if len(self._fit_statuses) != len(dataset.spectra):
            self._fit_statuses = tuple(None for _ in dataset.spectra)
            self._processing_group_index = None
        if self.current_group_index >= len(dataset.spectra):
            self.current_group_index = 0
        blocker = QSignalBlocker(self.group_spinbox)
        self.group_spinbox.setRange(1, len(dataset.spectra))
        self.group_spinbox.setValue(self.current_group_index + 1)
        del blocker
        if self.q_editor.dataset is current_dataset:
            if not self.q_editor.isHidden() and (
                len(dataset.spectra) != len(current_dataset.spectra)
                or not self.q_editor.has_unapplied_changes
            ):
                with QSignalBlocker(self.q_editor):
                    self.q_editor.open_for_dataset(dataset)
            else:
                self.q_editor.dataset = dataset
        self._update_metadata_status()
        self._draw()

    def set_manual_preview(
        self,
        preview: ManualModelPreview | None,
        *,
        emphasized_components: frozenset[ComponentIdentity] = frozenset(),
    ) -> None:
        """Draw only the typed workflow/core preview supplied by the task layer."""

        self._manual_preview = preview
        self._manual_pending_evaluation = None
        self._manual_emphasized_components = emphasized_components
        self._redraw_manual_spectrum()

    def set_manual_fit_result(self, result: FitResult | None) -> None:
        """Show only the current workflow/core FitResult evaluation."""

        self._manual_fit_result = result
        self._manual_result_slots = (
            fit_lorentzian_slots(result) if result is not None else {}
        )
        self._manual_pending_evaluation = None
        self._redraw_manual_spectrum()

    def set_manual_display_state(
        self,
        preview: ManualModelPreview | None,
        result: FitResult | None,
        *,
        result_point: QResult | None = None,
    ) -> None:
        """Redraw once from one coherent authoritative Manual display state."""

        self._manual_preview = preview
        self._manual_fit_result = result
        self._manual_result_slots = (
            fit_lorentzian_slots(result, result_point) if result is not None else {}
        )
        self._manual_pending_evaluation = None
        self._manual_emphasized_components = frozenset()
        self._redraw_manual_spectrum()

    def set_manual_pending_preview(
        self,
        evaluation: ModelEvaluation | None,
        *,
        hints: dict[str, float] | None = None,
    ) -> None:
        """Draw only a workflow-evaluated transient component proposal."""

        self._manual_pending_evaluation = evaluation
        self._manual_pending_hints = hints if evaluation is not None else None
        self._redraw_manual_spectrum()

    def _redraw_manual_spectrum(self) -> None:
        if self.dataset is not None:
            self._capture_spectrum_limits()
            self._draw_spectrum_figure(self.dataset)
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _capture_spectrum_limits(self) -> None:
        if self._spectrum_pan_start is not None:
            self.canvas.gesture.finish()
        if self.spectrum_axes is not None:
            self._spectrum_x_limits = self.spectrum_axes.get_xlim()
            self._spectrum_y_limits = self.spectrum_axes.get_ylim()

    def begin_manual_component_interaction(self, kind: ManualComponentKind) -> None:
        """Enter a geometry-only component interaction without creating a model."""

        self.canvas.gesture.finish()
        self.cancel_manual_component_interaction()
        self._reset_manual_interaction_feedback()
        self._manual_component_kind = kind
        self._sync_component_escape()
        self._cancel_spectrum_zoom()
        self._cancel_mask_gesture()
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.setProperty("manualInteractionActive", True)
        self.spectrum_interaction_frame.setProperty("manualInteractionActive", True)
        self._refresh_dynamic_style(self.spectrum_interaction_frame)
        self.manual_interaction_instruction.setText(
            self._manual_interaction_text(kind),
        )
        self.manual_interaction_instruction.show()
        for widget in (
            self.controls_container,
            self.q_editor,
        ):
            effect = QGraphicsOpacityEffect(widget)
            effect.setOpacity(0.58)
            widget.setGraphicsEffect(effect)

    def cancel_manual_component_interaction(self) -> None:
        """Discard an incomplete geometry gesture with no workflow mutation."""

        if (
            self._manual_component_kind is None
            and self._manual_interaction_start is None
        ):
            return
        if self._manual_interaction_start is not None and self.canvas.gesture.active:
            self.canvas.gesture.finish()
            return
        self._manual_component_kind = None
        self._reset_manual_interaction_feedback()
        self.manual_component_cancelled.emit()

    @staticmethod
    def _refresh_dynamic_style(widget: QWidget) -> None:
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    @staticmethod
    def _manual_interaction_text(kind: ManualComponentKind) -> str:
        if kind is ManualComponentKind.ELASTIC:
            return "Add δ · Press and drag the peak position · Esc to cancel"
        if kind is ManualComponentKind.LORENTZIAN:
            return (
                "Add Lorentzian · Press peak center and drag to set width "
                "· Esc to cancel"
            )
        return "Add Background · Press and drag the baseline · Esc to cancel"

    def _reset_manual_interaction_feedback(self) -> None:
        self._sync_component_escape()
        self._manual_pending_evaluation = None
        self._manual_interaction_start = None
        self._manual_pending_hints = None
        self._manual_painted_hints = None
        self._manual_painted_since_press = False
        self.canvas.unsetCursor()
        self.setProperty("manualInteractionActive", False)
        self.spectrum_interaction_frame.setProperty("manualInteractionActive", False)
        self._refresh_dynamic_style(self.spectrum_interaction_frame)
        self.manual_interaction_instruction.hide()
        for widget in (
            self.controls_container,
            self.q_editor,
        ):
            effect = widget.graphicsEffect()
            if effect is not None:
                effect.setEnabled(False)

    def _sync_component_escape(self) -> None:
        self._cancel_component_shortcut.setEnabled(
            self._manual_component_kind is not None
            and not self.canvas.gesture.active
            and not self.overview_canvas.gesture.active
        )

    def set_overview_theme(
        self,
        *,
        surface: str,
        text: str,
        border: str,
        accent: str,
        success: str | None = None,
        warning: str | None = None,
        danger: str | None = None,
        muted: str | None = None,
    ) -> None:
        """Apply application-chrome colors to overview-only navigation surfaces."""

        self._overview_surface = surface
        self._overview_text = text
        self._overview_border = border
        self._overview_accent = accent
        self._fit_status_success = success or self._fit_status_success
        self._fit_status_warning = warning or self._fit_status_warning
        self._fit_status_danger = danger or self._fit_status_danger
        self._fit_status_muted = muted or self._fit_status_muted
        if self.dataset is not None:
            self._draw()

    def set_q_navigation_enabled(self, enabled: bool) -> None:
        """Temporarily disable user Q navigation while allowing run-following."""

        self._navigation_enabled = enabled
        if not enabled:
            self._end_navigation_drag()
        if self.dataset is not None:
            self._update_navigation_state(self.dataset)

    def set_fit_statuses(
        self,
        statuses: tuple[FitDisplayStatus, ...],
        *,
        processing_group_index: int | None = None,
    ) -> None:
        """Project authoritative per-Q Result status into navigator markers."""

        if self.dataset is not None and len(statuses) != len(self.dataset.spectra):
            raise ValueError("fit status count must match dataset group count")
        if processing_group_index is not None and not 0 <= processing_group_index < len(
            statuses
        ):
            raise ValueError("processing group is outside fit status range")
        self._fit_statuses = tuple(statuses)
        self._processing_group_index = processing_group_index
        self._update_fit_status_markers()

    @property
    def fit_status_descriptions(self) -> tuple[str, ...]:
        """Return the non-color status text exposed by the Q navigator."""

        return tuple(
            (
                "Processing"
                if index == self._processing_group_index
                else _fit_status_description(status)
            )
            for index, status in enumerate(self._fit_statuses)
        )

    @property
    def current_group_description(self) -> str:
        """Return the visible Group/Q context for the current scientific view."""

        return self._group_description(self._require_dataset())

    def set_current_group(
        self, group_index: int, *, preserve_view: bool = False
    ) -> None:
        """Select a zero-based group and synchronize controls and plots."""

        self._set_current_group(
            group_index, from_scrub=False, preserve_view=preserve_view
        )

    def _set_current_group(
        self, group_index: int, *, from_scrub: bool, preserve_view: bool = False
    ) -> None:
        dataset = self._require_dataset()
        if not 0 <= group_index < len(dataset.spectra):
            raise ValueError("group index is outside the dataset")
        self.group_changing.emit()
        if group_index != self.current_group_index and not from_scrub:
            self._end_navigation_drag()
        self.canvas.gesture.finish()
        if not from_scrub or self._navigation_press_group is None:
            self.cancel_manual_component_interaction()
        if self.spectrum_axes is not None:
            self._spectrum_x_limits = self.spectrum_axes.get_xlim()
            if self.y_range_locked:
                self._locked_y_limits = self.spectrum_axes.get_ylim()
            elif from_scrub or preserve_view:
                self._spectrum_y_limits = self.spectrum_axes.get_ylim()
            else:
                self._spectrum_y_limits = None
        self.current_group_index = group_index
        # The application projects the new Group's Manual state after the signal.
        # Clear the old Group's presentation before this intermediate redraw.
        self._manual_preview = None
        self._manual_fit_result = None
        self._manual_pending_evaluation = None
        blocker = QSignalBlocker(self.group_spinbox)
        self.group_spinbox.setValue(group_index + 1)
        del blocker
        self._draw_current_group()
        self.group_changed.emit(group_index)
        if not preserve_view:
            self.recompute_spectrum_y_view()

    def previous_group(self) -> None:
        """Move to the preceding group when one exists."""

        if self.dataset is not None and self.current_group_index > 0:
            self.set_current_group(self.current_group_index - 1)

    def next_group(self) -> None:
        """Move to the following group when one exists."""

        if self.dataset is not None and self.current_group_index + 1 < len(
            self.dataset.spectra
        ):
            self.set_current_group(self.current_group_index + 1)

    def select_group_from_overview(self, coordinate: float) -> None:
        """Select the rendered overview cell containing a real x coordinate."""

        dataset = self._require_dataset()
        coordinates = self._overview_x_coordinates(dataset)
        group_index = _overview_group_index_at_coordinate(
            coordinate,
            coordinates,
            self.overview_x_cell_bounds,
        )
        if group_index != self.current_group_index:
            self.set_current_group(group_index)

    def set_overview_visible(self, visible: bool) -> None:
        """Show or hide the overview while retaining the current discrete group."""

        if self.overview_visible == visible:
            return
        self._end_navigation_drag()
        self.overview_visible = visible
        if self.dataset is not None:
            self._draw()
        else:
            self._update_overview_toggle()

    def reset_view(self) -> None:
        """Reset independent spectrum and overview axes to their data limits."""

        self.canvas.gesture.finish()
        self._spectrum_x_limits = None
        self._manual_spectrum_x_view = False
        self._spectrum_y_limits = None
        self._locked_y_limits = None
        if self.dataset is not None:
            self._draw(preserve_view=False)
            if self.y_range_locked and self.spectrum_axes is not None:
                self._locked_y_limits = self.spectrum_axes.get_ylim()

    def _draw(self, *, preserve_view: bool = True) -> None:
        dataset = self._require_dataset()
        if preserve_view:
            self._capture_spectrum_limits()
        source = self.overview_source_dataset
        self.overview_provenance_label.setVisible(source is not None)
        if source is not None:
            self.overview_provenance_label.setText(
                f"Preserved source · {len(source.spectra)} groups"
                f"   |   Current Q grouping · {len(dataset.spectra)} bins"
            )
        overview_figure = self.overview_canvas.figure
        self.overview_canvas.gesture.forget_paint()
        overview_figure.clear()
        self.overview_fit_status_markers = None
        self.navigator_fit_status_markers = None
        self._overview_q_label_artists = ()
        self._navigator_q_label_artists = ()
        self._overview_label_indices = ()
        self._navigator_label_indices = ()
        self._overview_scale_base_xlim = None
        self._navigator_scale_base_xlim = None
        self._q_scale_layout_width = None
        overview_figure.set_layout_engine(
            "constrained" if self.overview_visible else None,
        )
        if not self.overview_visible:
            overview_figure.subplots_adjust(
                left=0.07,
                right=0.98,
                bottom=0.28,
                top=0.76,
            )
        overview_figure.set_facecolor(self._overview_surface)
        if self.overview_visible:
            layout = overview_figure.add_gridspec(1, 2, width_ratios=(1, 0.023))
            self.overview_axes = overview_figure.add_subplot(layout[0, 0])
            colorbar_axes = overview_figure.add_subplot(layout[0, 1])
            self.navigator_axes = None
            self.navigator_active_highlight = None
            self.overview_axes.set_facecolor(self._overview_surface)
            self._draw_overview(
                self.overview_source_dataset or dataset,
                dataset,
                self.overview_axes,
                colorbar_axes,
            )
        else:
            self.overview_axes = None
            self.overview_q_axis = None
            self.overview_meshes = ()
            self.overview_x_cell_bounds = ()
            self.overview_active_highlight = None
            self.navigator_axes = overview_figure.add_subplot(111)
            self._draw_discrete_navigator(dataset, self.navigator_axes)

        self._draw_spectrum_figure(dataset)
        self._update_navigation_state(dataset)
        self._update_overview_canvas_height()
        self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _draw_current_group(self) -> None:
        """Redraw Group-dependent artists without rebuilding the overview."""

        dataset = self._require_dataset()
        self._update_overview_group_presentation()
        self._draw_spectrum_figure(dataset)
        self._update_navigation_state(dataset)
        self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _update_overview_group_presentation(self) -> None:
        """Move only the active overview marker for a Group-only change."""

        if self.overview_visible:
            if self.overview_active_highlight is None or self.overview_axes is None:
                return
            lower, upper = self.overview_x_cell_bounds[self.current_group_index]
            self.overview_active_highlight.set_x(lower)
            self.overview_active_highlight.set_width(upper - lower)
            return
        if self.navigator_active_highlight is None or self.navigator_axes is None:
            return
        coordinate = float(self.current_group_index + 1)
        self.navigator_active_highlight.set_offsets(np.asarray([[coordinate, 0.0]]))

    def _draw_spectrum_figure(self, dataset: ReducedDataset) -> None:
        """Rebuild only the white Spectrum/result figure role."""

        if self._spectrum_pan_start is not None:
            self.canvas.gesture.finish()
        linthresh = (
            current_symlog_linthresh(self.spectrum_axes)
            if self._navigation_press_group is not None
            or self._locked_y_limits is not None
            or self._spectrum_y_limits is not None
            else None
        )
        self.canvas.gesture.forget_paint()
        self.canvas.setToolTip("")
        self.cancel_active_mask_gesture()
        self._cancel_spectrum_zoom()
        self._close_boundary_value_editor()
        self._boundary_labels.clear()
        self._mask_inspection_spans = ()
        spectrum_figure = self.canvas.figure
        spectrum_figure.clear()
        self.spectrum_q_title = None
        self.spectrum_log_empty_message = None
        spectrum_figure.set_facecolor(SCIENTIFIC_BACKGROUND)
        self.residual_axes = None
        self.standardized_residual_line = None
        if self._manual_fit_result is None:
            self.spectrum_axes = spectrum_figure.add_subplot(111)
        else:
            result_grid = spectrum_figure.add_gridspec(
                2,
                1,
                height_ratios=(4.0, 1.0),
                hspace=0.04,
            )
            self.spectrum_axes = spectrum_figure.add_subplot(result_grid[0])
            self.residual_axes = spectrum_figure.add_subplot(
                result_grid[1],
                sharex=self.spectrum_axes,
            )
        self.spectrum_axes.set_facecolor(SCIENTIFIC_BACKGROUND)
        self._draw_spectrum(dataset, self.spectrum_axes, linthresh=linthresh)
        if self.residual_axes is not None:
            self._draw_standardized_residual(
                dataset,
                self.residual_axes,
                self._manual_fit_result,
            )
        if self._boundary_labels:
            self._position_boundary_labels(self.spectrum_axes)
        self.spectrum_axes.callbacks.connect(
            "xlim_changed", self._on_spectrum_xlim_changed
        )
        self.spectrum_axes.callbacks.connect(
            "ylim_changed", self._on_spectrum_ylim_changed
        )

    def _position_spectrum_view_tools(self, event: DrawEvent) -> None:
        """Anchor the buttons in Qt coordinates after Matplotlib lays out the axes."""

        axes = self.spectrum_axes
        if axes is None or event.canvas.is_saving():
            return
        toolbar = self.spectrum_view_tools
        toolbar.adjustSize()
        ratio = self.canvas.display_pixels(1)
        right = round(axes.bbox.xmax / ratio)
        top = (self.canvas.figure.bbox.height - axes.bbox.ymax) / ratio
        toolbar.move(
            right - toolbar.width(),
            int(top) - DEFAULT_LAYOUT_TOKENS.toolbar_spacing - toolbar.height(),
        )
        toolbar.show()

    def _draw_standardized_residual(
        self,
        dataset: ReducedDataset,
        axes: Axes,
        result: FitResult | None,
    ) -> None:
        """Draw only the standardized residual supplied by the current FitResult."""

        if result is None:
            return
        axes.set_facecolor(SCIENTIFIC_BACKGROUND)
        self.standardized_residual_line = draw_standardized_residual(axes, result)
        spectrum = dataset.spectra[self.current_group_index]
        axes.set_xlabel(axis_label("Energy", spectrum.energy_unit))
        axes.set_ylabel("Std. residual")
        if self.spectrum_axes is not None:
            self.spectrum_axes.set_xlabel("")
            self.spectrum_axes.tick_params(axis="x", labelbottom=False)

    def _update_overview_canvas_height(self) -> None:
        """Reserve compact, DPI-aware space for the overview figure role."""

        self._configure_overview_control_layout()
        height = self.fontMetrics().height()
        band_height = (
            height * 8 if self.overview_visible else max(38, round(height * 2.5))
        )
        self.overview_canvas.setFixedHeight(band_height)

    def _configure_overview_control_layout(self) -> None:
        """Arrange one shared control block for expanded and compact overview modes."""

        for widget in (
            self.metadata_status_label,
            self.overview_toggle_button,
            self.navigation_widget,
        ):
            self._actions_layout.removeWidget(widget)
        if self.overview_visible:
            self._actions_layout.addWidget(self.overview_toggle_button, 0, 0)
            self._actions_layout.addWidget(self.navigation_widget, 1, 0)
            self._actions_layout.addWidget(
                self.metadata_status_label,
                2,
                0,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
            )
            self._actions_layout.setRowStretch(2, 1)
        else:
            self._actions_layout.setRowStretch(2, 1)
            self._actions_layout.addWidget(
                self.metadata_status_label,
                0,
                0,
                Qt.AlignmentFlag.AlignVCenter,
            )
            self._actions_layout.addWidget(self.navigation_widget, 0, 1)
            self._actions_layout.addWidget(self.overview_toggle_button, 0, 2)
        self._actions_layout.invalidate()
        self.right_control_block.updateGeometry()
        self._controls_layout.invalidate()
        self.controls_container.updateGeometry()

    def _draw_spectrum(
        self, dataset: ReducedDataset, axes: Axes, *, linthresh: float | None = None
    ) -> None:
        axes.set_autoscale_on(False)
        spectrum = dataset.spectra[self.current_group_index]
        finite_coordinates = np.isfinite(spectrum.energy) & np.isfinite(
            spectrum.intensity
        )
        excluded = self._effective_excluded_mask(spectrum.energy.size)
        retained_points = finite_coordinates & ~excluded
        masked_points = (
            _visible_masked_points(
                spectrum.energy, spectrum.intensity, excluded, self.y_scale
            )
            if self.mask_inspection_mode
            else np.zeros_like(excluded)
        )
        visible_points = retained_points
        if self.y_scale == "log":
            axes.set_yscale("log", nonpositive="mask")
            visible_points = visible_points & (spectrum.intensity > 0.0)
        elif self.y_scale == "symlog":
            axes.set_yscale(
                "symlog",
                linthresh=linthresh
                or symlog_linthresh(spectrum.intensity[visible_points | masked_points]),
            )
        else:
            axes.set_yscale(self.y_scale)
        uncertainty = np.where(
            spectrum.invalid_uncertainty_mask, np.nan, spectrum.uncertainty
        )
        evaluation = self._manual_display_evaluation()
        self._frame_spectrum_view(
            axes,
            spectrum,
            uncertainty,
            evaluation,
            x_limits=self._spectrum_x_limits,
            y_limits=self._spectrum_y_limits or self._locked_y_limits,
        )
        draw_measured_spectrum(
            axes,
            spectrum.energy[visible_points],
            spectrum.intensity[visible_points],
            uncertainty[visible_points],
        )
        axes.set_xlabel(axis_label("Energy", spectrum.energy_unit))
        axes.set_ylabel(axis_label("Intensity", spectrum.intensity_unit))
        toolbar_height = self.spectrum_view_tools.sizeHint().height()
        gap = DEFAULT_LAYOUT_TOKENS.toolbar_spacing
        points_per_pixel = plot_points(axes, 1)
        # Reserve a title row in constrained layout for the overlaid Qt controls.
        axes.add_artist(
            AnnotationBbox(
                DrawingArea(0, toolbar_height * points_per_pixel),
                (1, 1),
                xycoords="axes fraction",
                xybox=(0, gap * points_per_pixel),
                boxcoords="offset points",
                box_alignment=(1, 0),
                frameon=False,
                annotation_clip=False,
                pad=0,
            )
        )
        title = axes.set_title(
            self._current_coordinate_label(dataset),
            loc="left",
            fontsize=10,
            y=1,
            pad=(gap + toolbar_height / 2) * points_per_pixel,
            verticalalignment="center",
        )
        self.spectrum_q_title = title if dataset.q_bins is not None else None
        if self.y_scale == "log" and not self._log_display_has_positive_value(
            spectrum.intensity[visible_points | masked_points], evaluation
        ):
            self.spectrum_log_empty_message = axes.text(
                0.5,
                0.5,
                "No positive values available for Log Y display",
                transform=axes.transAxes,
                ha="center",
                va="center",
                color="#676764",
                fontsize=9,
            )
        axes.grid(True, color="#e8e8e8", linewidth=0.6)
        if self.mask_inspection_mode:
            self._mask_inspection_spans = _draw_mask_inspection_spans(
                axes,
                spectrum.energy,
                masked_points,
                self._mask_boundary_coordinates[self.current_group_index]
                if self._mask_boundary_coordinates is not None
                else None,
            )
            if np.any(masked_points):
                axes.scatter(
                    spectrum.energy[masked_points],
                    spectrum.intensity[masked_points],
                    color="#8d819d",
                    marker="x",
                    s=24,
                    alpha=0.52,
                    zorder=SCIENTIFIC_MEASURED_ZORDER - 0.1,
                )
            self._draw_mask_boundary_handles(axes)
        if evaluation is not None:
            self._draw_manual_preview(axes, evaluation)

    def recompute_spectrum_y_view(self) -> None:
        """Fit Y to the opened Group after the application projects its Result."""

        if (
            self.dataset is None
            or self.spectrum_axes is None
            or self._navigation_press_group is not None
            or (self.y_range_locked and self._locked_y_limits is not None)
        ):
            return
        spectrum = self.dataset.spectra[self.current_group_index]
        uncertainty = np.where(
            spectrum.invalid_uncertainty_mask, np.nan, spectrum.uncertainty
        )
        self._frame_spectrum_view(
            self.spectrum_axes,
            spectrum,
            uncertainty,
            self._manual_display_evaluation(),
            x_limits=self.spectrum_axes.get_xlim(),
            y_limits=None,
        )
        self._spectrum_y_limits = self.spectrum_axes.get_ylim()
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _frame_spectrum_view(
        self,
        axes: Axes,
        spectrum: Spectrum,
        uncertainty: np.ndarray,
        evaluation: ModelEvaluation | None,
        *,
        x_limits: tuple[float, float] | None,
        y_limits: tuple[float, float] | None,
    ) -> None:
        """Set the view from measurements and drawn curves, or reuse its limits."""

        excluded = self._effective_excluded_mask(spectrum.energy.size)
        points = np.isfinite(spectrum.energy) & np.isfinite(spectrum.intensity)
        if self.mask_inspection_mode:
            uncertainty = np.where(excluded, np.nan, uncertainty)
        else:
            points &= ~excluded

        if x_limits is None:
            # A Y scale can hide markers without cropping their measured energies.
            axes.update_datalim(
                np.column_stack((spectrum.energy[points], spectrum.intensity[points])),
                updatey=False,
            )
            axes.set_autoscalex_on(True)
            axes.autoscale_view(scaley=False)
            x_limits = axes.get_xlim()
        axes.set_xlim(x_limits)

        if y_limits is None:
            y_limits = spectrum_y_limits(
                axes,
                spectrum.energy[points],
                spectrum.intensity[points],
                uncertainty[points],
                () if evaluation is None else (evaluation,),
                x_limits=x_limits,
            )
        if y_limits is None:
            axes.set_autoscaley_on(True)
            axes.autoscale_view(scalex=False)
            y_limits = axes.get_ylim()
        axes.set_ylim(y_limits)

    def _draw_manual_preview(self, axes: Axes, evaluation: ModelEvaluation) -> None:
        """Overlay the typed core preview without evaluating a scientific model here."""

        slots = (
            self._manual_result_slots
            if self._manual_fit_result is not None
            and evaluation is self._manual_fit_result.evaluation
            else self.series_slots
        )
        provisional = (
            self._manual_pending_evaluation is evaluation
            and self._manual_interaction_start is not None
            and self._manual_component_kind is ManualComponentKind.LORENTZIAN
        )
        axes.plot(
            evaluation.energy,
            self._log_display_values(evaluation.total),
            scalex=False,
            scaley=False,
            color=SCIENTIFIC_PREVIEW_COLOR
            if provisional
            else SCIENTIFIC_TOTAL_FIT_COLOR,
            linewidth=plot_points(axes, SCIENTIFIC_FIT_LINEWIDTH_PX),
            zorder=SCIENTIFIC_FIT_ZORDER,
        )
        for curve in evaluation.component_curves:
            emphasized = curve.component in self._manual_emphasized_components
            slot = slots.get(curve.component)
            axes.plot(
                evaluation.energy,
                self._log_display_values(curve.values),
                scalex=False,
                scaley=False,
                color=series_color(slot)
                if slot is not None
                else SCIENTIFIC_PREVIEW_COLOR
                if provisional and curve.component.family is ComponentFamily.LORENTZIAN
                else SCIENTIFIC_ELASTIC_COLOR,
                label=f"L{slot + 1}" if slot is not None else None,
                linewidth=plot_points(axes, SCIENTIFIC_COMPONENT_LINEWIDTH_PX),
                linestyle=SCIENTIFIC_COMPONENT_LINESTYLE,
                alpha=1.0 if emphasized else SCIENTIFIC_COMPONENT_ALPHA,
                zorder=4 if emphasized else 3,
            )
        axes.plot(
            evaluation.energy,
            self._log_display_values(evaluation.background),
            scalex=False,
            scaley=False,
            color=SCIENTIFIC_BACKGROUND_COLOR,
            linewidth=plot_points(axes, SCIENTIFIC_COMPONENT_LINEWIDTH_PX),
            linestyle=SCIENTIFIC_COMPONENT_LINESTYLE,
            alpha=SCIENTIFIC_COMPONENT_ALPHA,
            zorder=3,
        )

    def _manual_display_evaluation(self) -> ModelEvaluation | None:
        """Return the one evaluation currently selected by display precedence."""

        if self._manual_pending_evaluation is not None:
            return self._manual_pending_evaluation
        if self._manual_fit_result is not None:
            return self._manual_fit_result.evaluation
        if self._manual_preview is not None:
            return self._manual_preview.display_evaluation
        return None

    def _log_display_values(self, values: np.ndarray) -> np.ndarray:
        """Mask non-positive curve values only for Matplotlib Log rendering."""

        if self.y_scale != "log":
            return values
        return log_display_values(values)

    def _log_display_has_positive_value(
        self, measured: np.ndarray, evaluation: ModelEvaluation | None
    ) -> bool:
        """Return whether any measured or Manual display layer can appear on Log."""

        if np.any(np.isfinite(measured) & (measured > 0.0)):
            return True
        if evaluation is None:
            return False
        arrays = (
            evaluation.total,
            evaluation.background,
            *(curve.values for curve in evaluation.component_curves),
        )
        return any(np.any(np.isfinite(values) & (values > 0.0)) for values in arrays)

    def _draw_mask_boundary_handles(
        self,
        axes: Axes,
    ) -> None:
        """Render the current Group's explicit Boundary-owned coordinates."""

        self._boundary_handle_artists = {}
        self._boundary_handle_positions = {}
        if self._mask_boundary_coordinates is None:
            return
        spectrum = self._require_dataset().spectra[self.current_group_index]
        points = np.unique(spectrum.energy[np.isfinite(spectrum.energy)])
        min_spacing = np.min(np.diff(points)) if points.size > 1 else np.inf
        self._boundary_edit_places = next(
            (digits for digits in range(2, 6) if min_spacing > 10.0**-digits), 6
        )
        coordinates = self._mask_boundary_coordinates[self.current_group_index]
        for side, value in (
            ("left", coordinates.left_energy),
            ("right", coordinates.right_energy),
        ):
            line = axes.axvline(
                value,
                color="#496d91",
                linewidth=1.1,
                linestyle="--",
                zorder=SCIENTIFIC_FIT_ZORDER + 1,
            )
            self._boundary_handle_artists[side] = line
            self._boundary_handle_positions[side] = value
            left = side == "left"
            label = _BoundaryValueLabel(
                format_number(value),
                (value, 1.0),
                xycoords=axes.get_xaxis_transform(),
                xytext=(-2 if left else 2, -2),
                textcoords="offset points",
                ha="right" if left else "left",
                va="top",
                fontsize=8,
                color="#496d91",
                bbox={
                    "facecolor": SCIENTIFIC_BACKGROUND,
                    "edgecolor": "none",
                    "pad": 1,
                },
                annotation_clip=False,
                clip_on=False,
                zorder=SCIENTIFIC_FIT_ZORDER + 3,
            )
            label.set_in_layout(False)
            label.previous = self._boundary_labels.get("left")
            axes.add_artist(label)
            self._boundary_labels[side] = label

    def _on_spectrum_xlim_changed(self, axes: Axes) -> None:
        self._on_spectrum_ylim_changed(axes)
        self._close_boundary_value_editor()
        self._position_boundary_labels(axes)

    def _on_spectrum_ylim_changed(self, axes: Axes) -> None:
        if not self.canvas.gesture.is_painted(axes):
            self.canvas.gesture.forget_paint()

    def _record_manual_paint(self, event: DrawEvent) -> None:
        if not event.canvas.is_saving() and self._manual_interaction_start is not None:
            self._manual_painted_since_press = True
            self._manual_painted_hints = (
                self._manual_pending_hints
                if self._manual_pending_evaluation is not None
                else None
            )

    def _position_boundary_labels(self, axes: Axes) -> None:
        xmin, xmax = sorted(axes.get_xlim())
        pinned = {"left": 0, "right": 0}
        for side, label in self._boundary_labels.items():
            value = self._boundary_handle_positions[side]
            text = format_number(value)
            if xmin <= value <= xmax:
                label.xycoords = axes.get_xaxis_transform()
                label.xy = (value, 1.0)
                label.base_offset = (-2 if side == "left" else 2, -2)
                label.set_horizontalalignment("right" if side == "left" else "left")
            else:
                at_left = (value < xmin) != axes.xaxis_inverted()
                edge = "left" if at_left else "right"
                label.xycoords = axes.transAxes
                label.xy = (0.0 if at_left else 1.0, 1.0)
                label.base_offset = (3 if at_left else -3, -2 - 14 * pinned[edge])
                label.set_horizontalalignment("left" if at_left else "right")
                text = f"◀ {text}" if at_left else f"{text} ▶"
                pinned[edge] += 1
            label.set_text(text)
            label.set_position(label.base_offset)

    def _boundary_label_at(self, event: MouseEvent) -> str | None:
        x, y = getattr(event, "x", None), getattr(event, "y", None)
        if x is None or y is None:
            return None
        for side, label in self._boundary_labels.items():
            if label.painted_box is not None and label.painted_box.contains(x, y):
                return side
        return None

    def _start_boundary_value_edit(self, event: MouseEvent) -> bool:
        if (
            not self.mask_inspection_mode
            or not self._mask_interaction_enabled
            or event.button is not MouseButton.LEFT
        ):
            return False
        side = self._boundary_label_at(event)
        if side is not None:
            label = self._boundary_labels[side]
            bbox = label.painted_box
            if bbox is None:
                return False
            self._close_boundary_value_editor()
            position = self._boundary_handle_positions[side]
            value = f"{position:.{self._boundary_edit_places}f}"
            editor = QLineEdit(value, self.canvas)
            editor.setObjectName("maskBoundaryValueEditor")
            width = max(72, editor.fontMetrics().horizontalAdvance(editor.text()) + 16)
            ratio = self.canvas.display_pixels(1.0)
            x = round(bbox.x0 / ratio)
            y = round((self.canvas.figure.bbox.height - bbox.y1) / ratio)
            editor.resize(width, editor.sizeHint().height())
            editor.move(max(0, min(x, self.canvas.width() - width)), max(0, y))
            group = self.current_group_index
            opened_dataset = self.dataset

            def submit(
                field: QLineEdit = editor,
                group_index: int = group,
                boundary_side: str = side,
            ) -> None:
                if field is not self._boundary_value_editor:
                    return
                text = field.text()
                # The synchronous redraw normally retires the floating editor.
                self._boundary_value_editor = None
                try:
                    position = self._boundary_handle_positions[boundary_side]
                    if text != f"{position:.{self._boundary_edit_places}f}":
                        self.mask_boundary_value_requested.emit(
                            group_index, boundary_side, text
                        )
                finally:
                    if (
                        self.dataset is opened_dataset
                        and self.current_group_index == group_index
                        and self.mask_inspection_mode
                        and self._mask_tool == "boundary"
                        and boundary_side in self._boundary_handle_positions
                    ):
                        self._boundary_value_editor = field
                        position = self._boundary_handle_positions[boundary_side]
                        field.setText(f"{position:.{self._boundary_edit_places}f}")
                        field.setFocus()
                        field.selectAll()
                    else:
                        field.hide()
                        field.deleteLater()

            editor.installEventFilter(self)
            editor.returnPressed.connect(submit)
            self._boundary_value_editor = editor
            editor.show()
            editor.setFocus()
            editor.selectAll()
            return True
        return False

    def _close_boundary_value_editor(self) -> None:
        editor, self._boundary_value_editor = self._boundary_value_editor, None
        if editor is not None:
            editor.hide()
            editor.deleteLater()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        kind = event.type()
        if watched is self.canvas:
            if kind in {QEvent.Type.Resize, QEvent.Type.DevicePixelRatioChange}:
                self._close_boundary_value_editor()
        elif watched is self and kind == QEvent.Type.DeferredDelete:
            self.cancel_canvas_gestures()
        elif watched is self._boundary_value_editor:
            if event.type() == QEvent.Type.FocusOut:
                self._close_boundary_value_editor()
            elif isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Escape:
                self._close_boundary_value_editor()
                return True
        return super().eventFilter(watched, event)

    def _effective_excluded_mask(self, point_count: int) -> np.ndarray:
        if self.selection is None:
            return np.zeros(point_count, dtype=np.bool_)
        return self.selection.excluded_mask(self.current_group_index)

    def _draw_overview(
        self,
        source_dataset: ReducedDataset,
        navigation_dataset: ReducedDataset,
        axes: Axes,
        colorbar_axes: Axes,
    ) -> None:
        coordinates = self._overview_x_coordinates(navigation_dataset)
        self.overview_x_cell_bounds = _overview_x_cell_bounds(
            navigation_dataset,
            coordinates,
        )
        source_coordinates = self._overview_x_coordinates(source_dataset)
        source_cell_bounds = _overview_x_cell_bounds(
            source_dataset,
            source_coordinates,
        )
        finite_intensities = np.concatenate(
            [
                spectrum.intensity[
                    np.isfinite(spectrum.energy) & np.isfinite(spectrum.intensity)
                ]
                for spectrum in source_dataset.spectra
            ]
        )
        norm = _intensity_normalization(finite_intensities, self.heatmap_scale)
        meshes: list[QuadMesh] = []
        for bounds, spectrum in zip(
            source_cell_bounds,
            source_dataset.spectra,
            strict=True,
        ):
            mesh = _draw_spectrum_overview_column(
                axes,
                bounds,
                spectrum.energy,
                spectrum.intensity,
                norm,
            )
            if mesh is not None:
                meshes.append(mesh)
        self.overview_meshes = tuple(meshes)
        if meshes:
            logarithmic = isinstance(norm, LogNorm)
            colorbar = axes.figure.colorbar(
                meshes[0],
                cax=colorbar_axes,
                ticks=LogLocator(numticks=3) if logarithmic else MaxNLocator(nbins=3),
            )
            colorbar.ax.tick_params(labelsize=7, length=2, colors=self._overview_text)
            colorbar.ax.minorticks_off()
            colorbar.outline.set_edgecolor(self._overview_border)
        else:
            colorbar_axes.set_visible(False)
        if self.selection is not None and source_dataset is navigation_dataset:
            for bounds, group_index, spectrum in zip(
                self.overview_x_cell_bounds,
                range(len(navigation_dataset.spectra)),
                navigation_dataset.spectra,
                strict=True,
            ):
                _draw_mask_overlay_column(
                    axes,
                    bounds,
                    spectrum.energy,
                    self.selection.excluded_mask(group_index),
                    color=HEATMAP_INSPECTION_MASK_FILL
                    if self.mask_inspection_mode
                    else HEATMAP_MASK_FILL,
                )
        current_bounds = self.overview_x_cell_bounds[self.current_group_index]
        self.overview_active_highlight = axes.axvspan(
            *current_bounds,
            facecolor=(1.0, 1.0, 1.0, OVERVIEW_ACTIVE_ALPHA),
            linewidth=1.25,
            edgecolor=OVERVIEW_ACTIVE_COLOR,
            zorder=4,
        )
        self.overview_fit_status_markers = self._draw_fit_status_markers(
            axes,
            coordinates,
            y=1.0,
        )
        spectrum = source_dataset.spectra[0]
        axes.set_ylabel(axis_label("Energy", spectrum.energy_unit), fontsize=8)
        axes.set_xlabel("")
        axes.xaxis.tick_top()
        axes.tick_params(
            axis="x",
            bottom=False,
            labelbottom=False,
            top=True,
            labeltop=True,
            labelcolor=self._overview_text,
            color=self._overview_border,
        )
        axes.tick_params(
            axis="y",
            labelsize=8,
            labelcolor=self._overview_text,
            color=self._overview_border,
        )
        axes.yaxis.label.set_color(self._overview_text)
        for spine in axes.spines.values():
            spine.set_color(self._overview_border)
        editable_q_values = self._editable_q_center_values(navigation_dataset)
        self._overview_scale_base_xlim = axes.get_xlim()
        if editable_q_values is not None:
            q_axis = axes.secondary_xaxis("bottom")
            q_axis.set_xlabel("")
            axes.text(
                1.0,
                -0.19,
                Q_DISPLAY_UNIT,
                ha="right",
                va="top",
                fontsize=7,
                color=self._overview_text,
                transform=q_axis.transAxes,
            )
            q_axis.tick_params(
                labelcolor=self._overview_text,
                color=self._overview_border,
            )
            q_axis.spines["bottom"].set_color(self._overview_border)
            self.overview_q_axis = q_axis
            self._overview_q_label_artists = tuple(q_axis.get_xticklabels())
        else:
            self.overview_q_axis = None
            self._overview_q_label_artists = ()
        self._reserve_q_scale_space(
            navigation_dataset,
            axes,
            self._overview_x_coordinates(navigation_dataset),
            fontsize=8,
        )
        self._update_expanded_overview_labels(navigation_dataset, axes)

    def _update_expanded_overview_labels(
        self,
        dataset: ReducedDataset,
        axes: Axes,
    ) -> None:
        """Update paired Group/Q labels without rebuilding heatmap artists."""

        coordinates = self._overview_x_coordinates(dataset)
        label_indices = self._label_indices_for_axes(dataset, axes, coordinates)
        self._overview_label_indices = label_indices
        x_limits = axes.get_xlim()
        axes.set_xticks(coordinates[list(label_indices)])
        axes.set_xticklabels(
            [str(index + 1) for index in label_indices],
            fontsize=8,
        )
        q_axis: Any = self.overview_q_axis
        editable_q_values = self._editable_q_center_values(dataset)
        if q_axis is None or editable_q_values is None:
            self._overview_q_label_artists = ()
            axes.set_xlim(x_limits)
            return
        q_axis.set_xticks(coordinates[list(label_indices)])
        q_axis.set_xticklabels(
            [
                ""
                if editable_q_values[index] is None
                else format_number(editable_q_values[index])
                for index in label_indices
            ],
            fontsize=8,
        )
        self._overview_q_label_artists = tuple(q_axis.get_xticklabels())
        axes.set_xlim(x_limits)

    def _draw_discrete_navigator(self, dataset: ReducedDataset, axes: Axes) -> None:
        coordinates = np.arange(1, len(dataset.spectra) + 1, dtype=np.float64)
        axes.plot(
            coordinates,
            np.zeros_like(coordinates),
            color=self._overview_border,
            linewidth=1.0,
            zorder=1,
        )
        self.navigator_fit_status_markers = axes.scatter(
            coordinates,
            np.zeros_like(coordinates),
            s=16,
            zorder=3,
        )
        self._apply_fit_status_marker_style(self.navigator_fit_status_markers)
        current_coordinate = coordinates[self.current_group_index]
        self.navigator_active_highlight = axes.scatter(
            [current_coordinate],
            [0.0],
            facecolors="none",
            edgecolors=self._overview_accent,
            linewidths=1.5,
            s=40,
            zorder=4,
        )
        axes.set_xlim(0.5, len(dataset.spectra) + 0.5)
        self._navigator_scale_base_xlim = axes.get_xlim()
        editable_q_values = self._editable_q_center_values(dataset)
        axes.set_ylim(-0.34 if editable_q_values is not None else -0.18, 0.18)
        axes.set_yticks([])
        axes.xaxis.tick_top()
        axes.tick_params(
            axis="x",
            length=0,
            pad=0,
            labelcolor=self._overview_text,
        )
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.set_facecolor(self._overview_surface)
        if editable_q_values is not None:
            axes.text(
                1.0,
                -0.19,
                Q_DISPLAY_UNIT,
                ha="right",
                va="top",
                fontsize=7,
                color=self._overview_text,
                transform=axes.transAxes,
            )
        self._reserve_q_scale_space(
            dataset,
            axes,
            coordinates,
            fontsize=7,
        )
        self._update_navigator_labels(dataset, axes)

    def _update_navigator_labels(
        self,
        dataset: ReducedDataset,
        axes: Axes,
    ) -> None:
        """Update current-aware sparse navigator labels in place."""

        coordinates = np.arange(1, len(dataset.spectra) + 1, dtype=np.float64)
        label_indices = self._label_indices_for_axes(dataset, axes, coordinates)
        self._navigator_label_indices = label_indices
        axes.set_xticks(coordinates[list(label_indices)])
        axes.set_xticklabels([str(index + 1) for index in label_indices], fontsize=7)
        for artist in self._navigator_q_label_artists:
            artist.remove()
        editable_q_values = self._editable_q_center_values(dataset)
        if editable_q_values is None:
            self._navigator_q_label_artists = ()
            return
        self._navigator_q_label_artists = tuple(
            axes.text(
                coordinates[index],
                -0.19,
                ""
                if editable_q_values[index] is None
                else format_number(editable_q_values[index]),
                ha="center",
                va="top",
                fontsize=7,
                color=self._overview_text,
            )
            for index in label_indices
        )

    def _label_indices_for_axes(
        self,
        dataset: ReducedDataset,
        axes: Axes,
        coordinates: np.ndarray,
    ) -> tuple[int, ...]:
        """Choose Group/Q pairs using their available display width."""

        q_values = self._editable_q_center_values(dataset)
        fontsize = 8 if axes is self.overview_axes else 7
        widths = self._navigation_label_widths(
            dataset,
            fontsize=fontsize,
        )
        positions = np.asarray(
            [
                axes.get_xaxis_transform().transform((float(value), 0.5))[0]
                for value in coordinates
            ],
            dtype=np.float64,
        )
        edge_clearance = self.overview_canvas.display_pixels(3)
        right_bound = axes.bbox.xmax - edge_clearance
        if q_values is not None:
            right_bound -= self._rendered_text_width(Q_DISPLAY_UNIT, fontsize=7)
            right_bound -= self.overview_canvas.display_pixels(8)
        return _discrete_label_indices(
            positions,
            widths,
            display_bounds=(axes.bbox.xmin + edge_clearance, right_bound),
            gap=self.overview_canvas.display_pixels(8),
        )

    def _navigation_label_widths(
        self,
        dataset: ReducedDataset,
        *,
        fontsize: int,
    ) -> np.ndarray:
        """Return rendered widths for each semantic Group/Q label pair."""

        q_values = self._editable_q_center_values(dataset)
        return np.asarray(
            [
                max(
                    self._rendered_text_width(str(index + 1), fontsize=fontsize),
                    self._rendered_text_width(
                        ""
                        if q_values is None or q_values[index] is None
                        else format_number(q_values[index]),
                        fontsize=fontsize,
                    ),
                )
                for index in range(len(dataset.spectra))
            ],
            dtype=np.float64,
        )

    def _rendered_text_width(self, text: str, *, fontsize: int) -> float:
        """Measure Matplotlib text in the same display coordinate system as axes."""

        renderer: Any = self.overview_canvas.figure.canvas.get_renderer()  # type: ignore[attr-defined]
        width, _height, _descent = renderer.get_text_width_height_descent(
            text,
            FontProperties(size=fontsize),
            ismath=False,
        )
        return float(width)

    def _reserve_q_scale_space(
        self,
        dataset: ReducedDataset,
        axes: Axes,
        coordinates: np.ndarray,
        *,
        fontsize: int,
    ) -> None:
        """Reserve rendered edge space for endpoint pairs and the right-end unit."""

        if not len(coordinates):
            return
        base_limits = (
            self._overview_scale_base_xlim
            if axes is self.overview_axes
            else self._navigator_scale_base_xlim
        )
        if base_limits is not None:
            axes.set_xlim(base_limits)
        widths = self._navigation_label_widths(dataset, fontsize=fontsize)
        has_q_scale = self._editable_q_center_values(dataset) is not None
        unit_width = (
            self._rendered_text_width(Q_DISPLAY_UNIT, fontsize=7)
            if has_q_scale
            else 0.0
        )
        unit_clearance = self.overview_canvas.display_pixels(8) if has_q_scale else 0.0
        rendered_slack = self.overview_canvas.display_pixels(1)
        left_target = (
            axes.bbox.xmin
            + self.overview_canvas.display_pixels(3)
            + widths[0] / 2.0
            + rendered_slack
        )
        right_target = (
            axes.bbox.xmax
            - self.overview_canvas.display_pixels(3)
            - unit_width
            - unit_clearance
            - widths[-1] / 2.0
            - rendered_slack
        )
        for _iteration in range(12):
            first_x = axes.transData.transform((float(coordinates[0]), 0.0))[0]
            last_x = axes.transData.transform((float(coordinates[-1]), 0.0))[0]
            left_missing = max(0.0, left_target - first_x)
            right_missing = max(0.0, last_x - right_target)
            if max(left_missing, right_missing) < 0.01:
                break
            lower, upper = axes.get_xlim()
            data_per_pixel = abs(upper - lower) / max(float(axes.bbox.width), 1.0)
            axes.set_xlim(
                lower - left_missing * data_per_pixel,
                upper + right_missing * data_per_pixel,
            )
        self._q_scale_layout_width = float(axes.bbox.width)

    def _refresh_labels_after_canvas_resize(self, event: DrawEvent) -> None:
        """Reflow sparse labels after Qt has resized the Matplotlib canvas."""

        dataset = self.dataset
        if (
            dataset is None
            or event.canvas is not self.overview_canvas
            or event.canvas.is_saving()
        ):
            return
        if self.overview_visible and self.overview_axes is not None:
            layout_changed = self._refresh_q_scale_space_for_width(
                dataset,
                self.overview_axes,
                self._overview_x_coordinates(dataset),
                fontsize=8,
            )
            indices = self._label_indices_for_axes(
                dataset,
                self.overview_axes,
                self._overview_x_coordinates(dataset),
            )
            if layout_changed or indices != self._overview_label_indices:
                self._update_expanded_overview_labels(dataset, self.overview_axes)
                self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]
        elif self.navigator_axes is not None:
            coordinates = np.arange(
                1,
                len(dataset.spectra) + 1,
                dtype=np.float64,
            )
            layout_changed = self._refresh_q_scale_space_for_width(
                dataset,
                self.navigator_axes,
                coordinates,
                fontsize=7,
            )
            indices = self._label_indices_for_axes(
                dataset,
                self.navigator_axes,
                coordinates,
            )
            if layout_changed or indices != self._navigator_label_indices:
                self._update_navigator_labels(dataset, self.navigator_axes)
                self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _refresh_q_scale_space_for_width(
        self,
        dataset: ReducedDataset,
        axes: Axes,
        coordinates: np.ndarray,
        *,
        fontsize: int,
    ) -> bool:
        """Re-reserve scale edges only when layout changes the rendered width."""

        if not len(coordinates):
            return False
        width = float(axes.bbox.width)
        if self._q_scale_layout_width is not None and np.isclose(
            width,
            self._q_scale_layout_width,
            rtol=0.0,
            atol=0.25,
        ):
            return False
        self._reserve_q_scale_space(
            dataset,
            axes,
            coordinates,
            fontsize=fontsize,
        )
        return True

    def _draw_fit_status_markers(
        self,
        axes: Axes,
        coordinates: np.ndarray,
        *,
        y: float,
    ) -> PathCollection:
        markers = axes.scatter(
            coordinates,
            np.full_like(coordinates, y),
            s=16,
            transform=axes.get_xaxis_transform(),
            clip_on=False,
            zorder=6,
        )
        self._apply_fit_status_marker_style(markers)
        return markers

    def _apply_fit_status_marker_style(self, markers: PathCollection) -> None:
        if self.dataset is None:
            return
        count = len(self.dataset.spectra)
        statuses = (
            self._fit_statuses
            if len(self._fit_statuses) == count
            else tuple(None for _ in range(count))
        )
        faces: list[str] = []
        edges: list[str] = []
        widths: list[float] = []
        sizes: list[float] = []
        for index, status in enumerate(statuses):
            if index == self._processing_group_index:
                faces.append(self._fit_status_warning)
                edges.append(self._fit_status_warning)
                widths.append(1.2)
                sizes.append(34.0)
            elif status in (
                MultiQFitStatus.SUCCESS,
                ResultDisplayStatus.FITTED_CURRENT,
            ):
                faces.append(self._fit_status_success)
                edges.append(self._fit_status_success)
                widths.append(0.8)
                sizes.append(16.0)
            elif status in (MultiQFitStatus.FAILED, ResultDisplayStatus.FAILED):
                faces.append(self._fit_status_danger)
                edges.append(self._fit_status_danger)
                widths.append(0.8)
                sizes.append(16.0)
            elif status in (MultiQFitStatus.BLOCKED, ResultDisplayStatus.BLOCKED):
                faces.append("none")
                edges.append(self._fit_status_danger)
                widths.append(1.5)
                sizes.append(22.0)
            elif status in (MultiQFitStatus.EXCLUDED, ResultDisplayStatus.EXCLUDED):
                faces.append(self._fit_status_muted)
                edges.append(self._fit_status_muted)
                widths.append(0.8)
                sizes.append(16.0)
            else:
                faces.append(self._fit_status_warning)
                edges.append(self._fit_status_warning)
                widths.append(0.8)
                sizes.append(16.0)
        markers.set_facecolor(faces)
        markers.set_edgecolor(edges)
        markers.set_linewidth(widths)
        markers.set_sizes(sizes)
        tooltip = "\n".join(
            f"Group {index + 1}: {description}"
            for index, description in enumerate(self.fit_status_descriptions)
        )
        self.overview_canvas.setToolTip(tooltip)
        self.navigation_widget.setToolTip(tooltip)

    def _update_fit_status_markers(self) -> None:
        for markers in (
            self.overview_fit_status_markers,
            self.navigator_fit_status_markers,
        ):
            if markers is not None:
                self._apply_fit_status_marker_style(markers)
        self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _update_navigation_state(self, dataset: ReducedDataset) -> None:
        self.previous_button.setEnabled(
            self._navigation_enabled and self.current_group_index > 0
        )
        self.next_button.setEnabled(
            self._navigation_enabled
            and self.current_group_index + 1 < len(dataset.spectra)
        )
        self.group_spinbox.setEnabled(self._navigation_enabled)
        blocker = QSignalBlocker(self.group_spinbox)
        self.group_spinbox.setValue(self.current_group_index + 1)
        del blocker
        self.group_spinbox.setToolTip("Click to select a Group")
        self._update_overview_toggle()

    def _update_metadata_status(self) -> None:
        dataset = self._require_dataset()
        blocker = dataset.q_bins is None or dataset_units_are_unknown(dataset)
        warning_count = sum(
            diagnostic.severity is DiagnosticSeverity.WARNING
            for diagnostic in dataset.diagnostics
        )
        suffix = "warning" if warning_count == 1 else "warnings"
        status = self.metadata_status_label
        status.setText(f"{warning_count} {suffix}" if warning_count else "")
        status.setVisible(bool(warning_count))
        status.setProperty("severity", "blocked" if blocker else "warning")
        self._refresh_dynamic_style(status)
        group_indices: dict[str, int | None] = {}
        for spectrum in dataset.spectra:
            label = spectrum.group_label
            group_indices[label] = (
                None if label in group_indices else spectrum.group_index
            )
        messages = []
        for diagnostic in dataset.diagnostics:
            group = diagnostic.group
            if group:
                index = group_indices.get(group)
                if index is not None:
                    group = format_group_context(index, dataset.q_bins)
            prefix = f"{group} · " if group else ""
            messages.append(
                f"{diagnostic.severity.value.title()}: {prefix}{diagnostic.message}"
            )
        self.metadata_status_label.setToolTip("\n".join(messages))

    def _group_description(self, dataset: ReducedDataset) -> str:
        description = f"Group {self.current_group_index + 1}"
        if dataset.q_bins is not None:
            q_value = dataset.q_bins.q_values[self.current_group_index]
            description += f" · Q = {format_number(q_value)} {Q_DISPLAY_UNIT}"
        return description

    def _current_coordinate_label(self, dataset: ReducedDataset) -> str:
        if dataset.q_bins is None:
            return f"Group {self.current_group_index + 1}"
        q_value = dataset.q_bins.q_values[self.current_group_index]
        return f"Q = {format_number(q_value)} {Q_DISPLAY_UNIT}"

    def _group_number_changed(self, group_number: int) -> None:
        if (
            self._navigation_enabled
            and self.dataset is not None
            and group_number - 1 != self.current_group_index
        ):
            self.set_current_group(group_number - 1)

    def _overview_x_coordinates(self, dataset: ReducedDataset) -> np.ndarray:
        if dataset.q_bins is not None:
            return dataset.q_bins.q_values
        return np.arange(1, len(dataset.spectra) + 1, dtype=np.float64)

    def _on_button_press(self, event: MouseEvent) -> None:
        gesture = self.overview_canvas.gesture
        with gesture.cleanup_on_error():
            if gesture.allows_press(event):
                self._handle_overview_press(event)

    def _handle_overview_press(self, event: MouseEvent) -> None:
        if (
            getattr(event, "dblclick", False)
            and event.button is MouseButton.LEFT
            and self.dataset is not None
            and self.dataset.q_bins is not None
            and self._event_hits_overview_q_label(event)
        ):
            self.q_assignment_requested.emit()
            return
        if (
            event.button is MouseButton.LEFT
            and self._navigation_enabled
            and self.dataset is not None
            and isinstance(event.inaxes, Axes)
            and event.inaxes is self._navigation_axes()
            and event.xdata is not None
            and self.overview_canvas.gesture.arm(
                event.inaxes, self._finish_navigation_drag, policy="self-redrawing"
            )
        ):
            self._navigation_press_group = self.current_group_index
            if self.spectrum_axes is not None:
                self._spectrum_y_limits = self.spectrum_axes.get_ylim()
            self._select_group_from_navigation_axes(event.inaxes, float(event.xdata))

    def _event_hits_energy_label(self, event: MouseEvent) -> bool:
        axes = (
            self.residual_axes if self.residual_axes is not None else self.spectrum_axes
        )
        if (
            axes is None
            or getattr(event, "x", None) is None
            or getattr(event, "y", None) is None
        ):
            return False
        return bool(axes.xaxis.label.contains(event)[0])

    def _on_spectrum_units_press(self, event: MouseEvent) -> None:
        if (
            not self.canvas.gesture.active
            and self._manual_component_kind is None
            and getattr(event, "dblclick", False)
            and event.button is MouseButton.LEFT
            and self._event_hits_energy_label(event)
        ):
            self.units_requested.emit()

    def _on_spectrum_q_press(self, event: MouseEvent) -> None:
        if (
            not self.canvas.gesture.active
            and self._manual_component_kind is None
            and getattr(event, "dblclick", False)
            and event.button is MouseButton.LEFT
            and self.dataset is not None
            and self.dataset.q_bins is not None
            and self.spectrum_q_title is not None
            and _event_hits_text(event, self.spectrum_q_title)
        ):
            self.q_assignment_requested.emit()

    def _on_overview_units_press(self, event: MouseEvent) -> None:
        if (
            not self.overview_canvas.gesture.active
            and getattr(event, "dblclick", False)
            and event.button is MouseButton.LEFT
            and self.overview_axes is not None
            and self.overview_axes.yaxis.label.contains(event)[0]
        ):
            self.units_requested.emit()

    def _q_center_draft_is_editable(self) -> bool:
        return (
            not self.q_editor.isHidden()
            and self.q_editor.dataset is self.dataset
            and self.q_editor.representation_combo.currentText() == "Q Center"
        )

    def _event_hits_overview_q_label(self, event: MouseEvent) -> bool:
        """Return whether a visible Q label, rather than navigation space, was hit."""

        if event.inaxes not in (self.overview_axes, self.navigator_axes, None):
            return False
        artists = (
            *self._overview_q_label_artists,
            *self._navigator_q_label_artists,
        )
        return any(_event_hits_text(event, artist) for artist in artists)

    def _editable_q_center_values(
        self,
        dataset: ReducedDataset,
    ) -> tuple[float | None, ...] | None:
        if dataset is self.dataset and self._q_center_draft_is_editable():
            return self.q_editor.q_center_slots()
        if dataset.q_bins is None:
            return None
        return tuple(float(value) for value in dataset.q_bins.q_values)

    def _nearest_navigation_group(self, axes: Axes | None, coordinate: float) -> int:
        if axes is None or self.dataset is None:
            return self.current_group_index
        if axes is self.overview_axes:
            return _overview_group_index_at_coordinate(
                coordinate,
                self._overview_x_coordinates(self.dataset),
                self.overview_x_cell_bounds,
            )
        return int(
            np.argmin(
                np.abs(
                    np.arange(1, len(self.dataset.spectra) + 1, dtype=np.float64)
                    - coordinate,
                ),
            ),
        )

    def _draw_q_center_draft(self) -> None:
        if self.dataset is not None:
            self._draw()

    def _navigation_axes(self) -> Axes | None:
        return self.overview_axes if self.overview_visible else self.navigator_axes

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        gesture = self.overview_canvas.gesture
        with gesture.cleanup_on_error():
            axes = self._navigation_axes()
            if gesture.active and (
                axes is None
                or self.dataset is None
                or self._navigation_press_group is None
            ):
                self._end_navigation_drag()
                return
            if not gesture.motion_ready(event, axes) or axes is None:
                return
            coordinate = _navigation_coordinate_from_event(event, axes)
            if coordinate is not None:
                self._select_group_from_navigation_axes(axes, coordinate)

    def _on_button_release(self, event: MouseEvent) -> None:
        gesture = self.overview_canvas.gesture
        if gesture.owns_release(event):
            self._end_navigation_drag()

    def _end_navigation_drag(self) -> None:
        """Accept the projected Group and settle its spectrum view."""

        start, self._navigation_press_group = self._navigation_press_group, None
        self.overview_canvas.gesture.finish()
        if start is not None and start != self.current_group_index:
            self.cancel_manual_component_interaction()
        if (
            start is not None
            and start != self.current_group_index
            and self.dataset is not None
            and not self.y_range_locked
        ):
            self._spectrum_y_limits = None
            self._draw_spectrum_figure(self.dataset)
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _finish_navigation_drag(self) -> None:
        start = self._navigation_press_group
        try:
            if (
                start is not None
                and self.dataset is not None
                and 0 <= start < len(self.dataset.spectra)
                and start != self.current_group_index
            ):
                self._set_current_group(start, from_scrub=True)
        finally:
            self._navigation_press_group = None

    @property
    def mask_boundary_gesture_active(self) -> bool:
        return self.canvas.gesture.active and self._boundary_drag_side is not None

    def cancel_active_mask_gesture(self) -> None:
        if self._boundary_drag_side is not None or self._mask_points:
            self.canvas.gesture.finish()

    def cancel_canvas_gestures(self) -> None:
        """Cancel before a native menu takes over pointer delivery."""
        self.canvas.gesture.finish()
        self.overview_canvas.gesture.finish()

    def _on_spectrum_button_press(self, event: MouseEvent) -> None:
        with self.canvas.gesture.cleanup_on_error():
            if self.canvas.gesture.allows_press(event):
                self._handle_spectrum_button_press(event)

    def _handle_spectrum_button_press(self, event: MouseEvent) -> None:
        if self.dataset is None:
            return
        if self._manual_component_kind is not None:
            self._handle_manual_component_press(event)
            return
        if self._start_boundary_value_edit(event):
            return
        if self._mask_tool is None:
            self._handle_spectrum_view_press(event)
            return
        if not self._mask_interaction_enabled:
            return
        if getattr(event, "dblclick", False):
            on_handle = self._boundary_side_at(event) is not None
            self._cancel_mask_gesture()
            if (
                event.inaxes is self.spectrum_axes
                and not on_handle
                and not self._event_hits_spectrum_label(event)
            ):
                self.reset_view()
            return
        axes = self.spectrum_axes
        if axes is None or not self.canvas.gesture.is_painted(axes):
            return
        if self._mask_tool == "boundary":
            if not self.mask_inspection_mode:
                return
            side = self._boundary_side_at(event)
            if side is None:
                return
            if not self.canvas.gesture.arm(axes, self._clear_mask_gesture):
                return
            self._boundary_drag_side = side
            self._boundary_drag_start = self._boundary_handle_positions[side]
            self._boundary_press_x = self._boundary_event_pointer_x(event)
            self.mask_boundary_preview_started.emit()
            return
        if event.inaxes is not self.spectrum_axes:
            return
        if event.xdata is None or event.ydata is None:
            return
        if not self.canvas.gesture.arm(axes, self._clear_mask_gesture):
            return
        x, y = getattr(event, "x", None), getattr(event, "y", None)
        self._mask_press_pixel = (
            (float(x), float(y)) if x is not None and y is not None else None
        )
        self._mask_dragged = False
        self._mask_points = [(float(event.xdata), float(event.ydata))]
        if self._mask_tool == "rectangle":
            self._mask_preview_rectangle = Rectangle(
                (float(event.xdata), float(event.ydata)),
                0.0,
                0.0,
                facecolor=_mask_operation_color(self._effective_mask_operation()),
                edgecolor=_mask_operation_color(self._effective_mask_operation()),
                alpha=0.18,
                linewidth=1.0,
                zorder=SCIENTIFIC_FIT_ZORDER + 2,
            )
            axes.add_artist(self._mask_preview_rectangle)
        else:
            self._mask_preview_line = Line2D(
                [event.xdata],
                [event.ydata],
                color=_mask_operation_color(self._effective_mask_operation()),
                linewidth=1.0,
                zorder=SCIENTIFIC_FIT_ZORDER + 2,
            )
            axes.add_artist(self._mask_preview_line)
        self._set_mask_operation_feedback(
            self._effective_mask_operation(),
            inverted=self._modifier_active(),
        )
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _on_spectrum_mouse_motion(self, event: MouseEvent) -> None:
        tooltip = (
            "Double-click the Energy label to edit declared source units"
            if not self.canvas.gesture.active and self._event_hits_energy_label(event)
            else ""
        )
        if tooltip != self.canvas.toolTip():
            self.canvas.setToolTip(tooltip)
        with self.canvas.gesture.cleanup_on_error():
            self._handle_spectrum_mouse_motion(event)

    def _handle_spectrum_mouse_motion(self, event: MouseEvent) -> None:
        if self.canvas.gesture.active and not self._spectrum_gesture_has_context():
            self.canvas.gesture.finish()
            return
        if self._manual_component_kind is not None:
            self._handle_manual_component_motion(event)
            return
        if self._mask_tool is None:
            if self._spectrum_pan_start is not None:
                if self.canvas.gesture.motion_ready(event, self.spectrum_axes):
                    self._drag_spectrum_pan(event)
            else:
                self._handle_spectrum_zoom_motion(event)
            return
        if not self._mask_interaction_enabled:
            return
        if not self.canvas.gesture.active:
            self._set_boundary_cursor(event)
            return
        if not self.canvas.gesture.motion_ready(event, self.spectrum_axes):
            return
        if self._boundary_drag_side is not None:
            pointer_x = self._boundary_event_pointer_x(event)
            if pointer_x is not None and pointer_x != self._boundary_press_x:
                self._boundary_moved_horizontally = True
            if event.inaxes is self.spectrum_axes and event.xdata is not None:
                self._move_boundary_preview(
                    self._boundary_drag_side,
                    float(event.xdata),
                )
            return
        self._track_mask_drag(event)
        if not self._mask_points:
            self._set_boundary_cursor(event)
            return
        if (
            event.inaxes is not self.spectrum_axes
            or event.xdata is None
            or event.ydata is None
        ):
            return
        self._update_mask_gesture(float(event.xdata), float(event.ydata))
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _on_spectrum_button_release(self, event: MouseEvent) -> None:
        with self.canvas.gesture.cleanup_on_error():
            self._handle_spectrum_button_release(event)

    def _handle_spectrum_button_release(self, event: MouseEvent) -> None:
        if not self.canvas.gesture.owns_release(event):
            return
        if (
            self._boundary_value_editor is not None
            or not self._spectrum_gesture_has_context()
        ):
            self.canvas.gesture.finish()
            return
        if self._manual_component_kind is not None:
            self._handle_manual_component_release()
            return
        if self._mask_tool is None:
            if self._spectrum_pan_start is not None:
                self._drag_spectrum_pan(event)
                self._spectrum_pan_start = None
                self.canvas.gesture.finish()
                self._store_spectrum_view()
            else:
                self._handle_spectrum_zoom_release(event)
            return
        if self._boundary_drag_side is not None:
            side = self._boundary_drag_side
            energy = None
            if event.inaxes is self.spectrum_axes and event.xdata is not None:
                pointer_x = self._boundary_event_pointer_x(event)
                # Pressing within the handle's hit tolerance is not itself a drag.
                energy = (
                    self._boundary_drag_start
                    if not self._boundary_moved_horizontally
                    and pointer_x is not None
                    and pointer_x == self._boundary_press_x
                    else self._move_boundary_preview(side, float(event.xdata))
                )
            if not self.canvas.gesture.active:  # A Qt preview slot may have cancelled.
                return
            if energy is None:
                # Outside or rejected release: keep the last shown snap.
                energy = self._boundary_handle_positions.get(side)
            start = self._boundary_drag_start
            self._cancel_mask_gesture()
            if energy is not None and energy != start:
                self.mask_boundary_requested.emit(
                    self.current_group_index,
                    side,
                    energy,
                )
            return
        self._track_mask_drag(event)
        if self._mask_press_pixel is not None and not self._mask_dragged:
            self._cancel_mask_gesture()
            return
        self._mask_press_pixel = None
        if self._mask_tool not in {"rectangle", "lasso"} or not self._mask_points:
            self._cancel_mask_gesture()
            return
        if (
            event.inaxes is self.spectrum_axes
            and event.xdata is not None
            and event.ydata is not None
        ):
            self._update_mask_gesture(float(event.xdata), float(event.ydata))
        group_index = self.current_group_index
        operation = self._effective_mask_operation()
        vertices = tuple(self._mask_points)
        self._cancel_mask_gesture()
        if self._mask_tool == "rectangle":
            if len(vertices) >= 2 and vertices[0] != vertices[-1]:
                start_x, start_y = vertices[0]
                end_x, end_y = vertices[-1]
                self.mask_rectangle_requested.emit(
                    group_index,
                    start_x,
                    end_x,
                    start_y,
                    end_y,
                    operation,
                )
        else:
            if len(vertices) >= 3:
                self.mask_lasso_requested.emit(group_index, vertices, operation)

    def _spectrum_gesture_has_context(self) -> bool:
        if self.dataset is None or self.spectrum_axes is None:
            return False
        if self._manual_component_kind is not None:
            return self._manual_interaction_start is not None
        if self._mask_tool is None:
            return self._spectrum_pan_start is not None or (
                self._spectrum_zoom_start is not None
                and self._spectrum_zoom_start_display is not None
                and self._spectrum_zoom_rectangle is not None
            )
        if not self._mask_interaction_enabled:
            return False
        if self._mask_tool == "boundary":
            return (
                self._boundary_drag_start is not None
                and self._boundary_drag_side in self._boundary_handle_positions
            )
        return bool(self._mask_points) and (
            self._mask_preview_rectangle is not None
            if self._mask_tool == "rectangle"
            else self._mask_preview_line is not None
        )

    def _track_mask_drag(self, event: MouseEvent) -> None:
        """Distinguish a Mask drag from the first click of a double-click."""
        start = self._mask_press_pixel
        if start is None:
            return
        x, y = getattr(event, "x", None), getattr(event, "y", None)
        if x is None or y is None:
            return
        distance = QApplication.styleHints().mouseDoubleClickDistance()
        if max(abs(x - start[0]), abs(y - start[1])) > (
            self.canvas.display_pixels(distance)
        ):
            self._mask_dragged = True

    def _on_spectrum_key_press(self, event: KeyEvent) -> None:
        if self.canvas.gesture.active:
            if event.key == "escape":
                self.canvas.gesture.escape()
            return
        if event.key == "escape":
            if self._manual_component_kind is not None:
                self.cancel_manual_component_interaction()
                return
            if self._spectrum_zoom_start is not None:
                self._cancel_spectrum_zoom()
                return
            self._cancel_mask_gesture()

    def _handle_spectrum_view_press(self, event: MouseEvent) -> None:
        """Reset on double-click or start the selected view gesture."""

        if getattr(event, "dblclick", False) and self._event_hits_spectrum_label(
            event,
        ):
            return
        if (
            event.button is not MouseButton.LEFT
            or event.inaxes is not self.spectrum_axes
        ):
            return
        if getattr(event, "dblclick", False):
            self.reset_view()
            return
        if event.xdata is None or event.ydata is None:
            return
        display_point = self._spectrum_event_display_point(event)
        if display_point is None:
            return
        axes = self.spectrum_axes
        if axes is not None and self.pan_button.isChecked():
            self._start_spectrum_pan(axes, display_point)
            return
        if axes is None or not self.canvas.gesture.arm(axes, self._clear_spectrum_zoom):
            return
        start = (float(event.xdata), float(event.ydata))
        self._spectrum_zoom_start = start
        self._spectrum_zoom_start_display = display_point
        self._spectrum_zoom_rectangle = Rectangle(
            start,
            0.0,
            0.0,
            facecolor="#496d91",
            edgecolor="#314b63",
            alpha=0.16,
            linewidth=1.0,
            zorder=7,
        )
        axes.add_artist(self._spectrum_zoom_rectangle)
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _event_hits_spectrum_label(self, event: MouseEvent) -> bool:
        axes = self.spectrum_axes
        if axes is None:
            return False
        if self.spectrum_q_title is not None and _event_hits_text(
            event,
            self.spectrum_q_title,
        ):
            return True
        return self._event_hits_energy_label(event)

    def _handle_spectrum_zoom_motion(self, event: MouseEvent) -> None:
        """Update the visible idle zoom rectangle while the pointer is held."""

        axes = self.spectrum_axes
        if (
            self._spectrum_zoom_start is None
            or self._spectrum_zoom_rectangle is None
            or axes is None
            or not self.canvas.gesture.motion_ready(event, axes)
        ):
            return
        display_point = self._spectrum_event_display_point(event)
        if display_point is None:
            return
        start_x, start_y = self._spectrum_zoom_start
        (end_x, end_y), _clamped_display = clamped_axes_data_point(
            axes,
            display_point,
        )
        self._spectrum_zoom_rectangle.set_bounds(
            min(start_x, end_x),
            min(start_y, end_y),
            abs(end_x - start_x),
            abs(end_y - start_y),
        )
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _handle_spectrum_zoom_release(self, event: MouseEvent) -> None:
        """Apply normalized Spectrum view limits for a non-trivial idle drag."""

        start = self._spectrum_zoom_start
        start_display = self._spectrum_zoom_start_display
        if start is None or start_display is None:
            return
        axes = self.spectrum_axes
        if axes is None:
            self._cancel_spectrum_zoom()
            return
        display_point = self._spectrum_event_display_point(event)
        if display_point is None:
            self._cancel_spectrum_zoom()
            return
        end, end_display = clamped_axes_data_point(axes, display_point)
        self._cancel_spectrum_zoom()
        if end_display is None or max(
            abs(end_display[0] - start_display[0]),
            abs(end_display[1] - start_display[1]),
        ) < self.canvas.display_pixels(SPECTRUM_ZOOM_DRAG_THRESHOLD_PX):
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]
            return
        x_limits = (min(start[0], end[0]), max(start[0], end[0]))
        y_limits = (min(start[1], end[1]), max(start[1], end[1]))
        if x_limits[0] == x_limits[1] or y_limits[0] == y_limits[1]:
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]
            return
        axes.set_xlim(x_limits)
        axes.set_ylim(y_limits)
        self._store_spectrum_view()
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _store_spectrum_view(self) -> None:
        axes = self.spectrum_axes
        if axes is None:
            return
        self._spectrum_x_limits = axes.get_xlim()
        self._manual_spectrum_x_view = True
        self._spectrum_y_limits = axes.get_ylim()
        if self.y_range_locked:
            self._locked_y_limits = axes.get_ylim()

    def _start_spectrum_pan(self, axes: Axes, point: tuple[float, float]) -> None:
        def finish() -> None:
            start, self._spectrum_pan_start = self._spectrum_pan_start, None
            axes.end_pan()
            if start is not None and axes is self.spectrum_axes:
                axes.set_xlim(start[1])
                axes.set_ylim(start[2])
            self.canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]

        if self.canvas.gesture.arm(axes, finish, policy="self-redrawing"):
            self._spectrum_pan_start = (point, axes.get_xlim(), axes.get_ylim())
            axes.start_pan(*point, MouseButton.LEFT)
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _drag_spectrum_pan(self, event: MouseEvent) -> None:
        axes = self.spectrum_axes
        start = self._spectrum_pan_start
        point = self._spectrum_event_display_point(event)
        if axes is None or start is None or point is None:
            return
        if point == start[0]:
            axes.set_xlim(start[1])
            axes.set_ylim(start[2])
        else:
            axes.drag_pan(MouseButton.LEFT, None, *point)
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _spectrum_event_display_point(
        self,
        event: MouseEvent,
    ) -> tuple[float, float] | None:
        event_x = getattr(event, "x", None)
        event_y = getattr(event, "y", None)
        if event_x is not None and event_y is not None:
            return float(event_x), float(event_y)
        if self.spectrum_axes is None or event.xdata is None or event.ydata is None:
            return None
        point = self.spectrum_axes.transData.transform((event.xdata, event.ydata))
        return float(point[0]), float(point[1])

    def _cancel_spectrum_zoom(self) -> None:
        if self._spectrum_zoom_start is not None:
            self.canvas.gesture.finish()

    def _clear_spectrum_zoom(self) -> None:
        rectangle = self._spectrum_zoom_rectangle
        self._spectrum_zoom_rectangle = None
        self._spectrum_zoom_start = None
        self._spectrum_zoom_start_display = None
        if rectangle is not None and rectangle.axes is not None:
            rectangle.remove()
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _handle_manual_component_press(self, event: MouseEvent) -> None:
        """Capture the first hint and request its workflow scientific preview."""

        axes = self.spectrum_axes
        if (
            axes is None
            or event.inaxes is not axes
            or event.xdata is None
            or event.ydata is None
            or not self.canvas.gesture.arm(
                axes,
                self.cancel_manual_component_interaction,
                policy="self-redrawing",
                escape_cleanup=self._reset_manual_component_drag,
            )
        ):
            return
        start = (float(event.xdata), float(event.ydata))
        self._manual_interaction_start = start
        self._request_manual_component_preview(start)

    def _reset_manual_component_drag(self) -> None:
        """Return to the first point of the same Add tool."""
        self._manual_interaction_start = None
        self._manual_painted_hints = None
        self._manual_painted_since_press = False
        self.set_manual_pending_preview(None)

    def _handle_manual_component_motion(self, event: MouseEvent) -> None:
        """Update only from geometry that has actually been drawn."""

        if (
            self.canvas.gesture.motion_ready(event, self.spectrum_axes)
            and event.inaxes is self.spectrum_axes
            and event.xdata is not None
            and event.ydata is not None
        ):
            self._request_manual_component_preview(
                (float(event.xdata), float(event.ydata))
            )

    def _manual_component_hints(
        self, point: tuple[float, float]
    ) -> dict[str, float] | None:
        start = self._manual_interaction_start
        kind = self._manual_component_kind
        if start is None or kind is None:
            return None
        if kind is ManualComponentKind.ELASTIC:
            return {
                "component_peak_center": point[0],
                "component_peak_height": point[1],
            }
        if kind is ManualComponentKind.LORENTZIAN:
            if point[0] == start[0]:
                return None
            return {
                "component_peak_center": start[0],
                "component_peak_height": start[1],
                "width_endpoint_energy": point[0],
            }
        return {
            "first_energy": start[0],
            "first_height": start[1],
            "second_energy": point[0],
            "second_height": point[1],
        }

    def _request_manual_component_preview(self, point: tuple[float, float]) -> None:
        kind = self._manual_component_kind
        if kind is None or self._manual_interaction_start is None:
            self.canvas.gesture.finish()
            return
        self.manual_component_preview_requested.emit(
            kind, self._manual_component_hints(point)
        )

    def _handle_manual_component_release(self) -> None:
        """Commit the visible preview, or use click hints before the first paint."""

        start = self._manual_interaction_start
        kind = self._manual_component_kind
        if start is None or kind is None:
            self.canvas.gesture.finish()
            return
        hints = (
            self._manual_painted_hints
            if self._manual_painted_since_press
            else self._manual_component_hints(start)
        )
        if hints is None:
            self.canvas.gesture.finish()
            return
        self._manual_component_kind = None
        self._manual_interaction_start = None
        self.canvas.gesture.finish()
        self._reset_manual_interaction_feedback()
        self.manual_component_completed.emit(kind, hints)

    def _boundary_side_at(self, event: MouseEvent) -> str | None:
        """Resolve a press near one visible handle, without midpoint inference."""

        if self.spectrum_axes is None:
            return None
        xmin, xmax = sorted(self.spectrum_axes.get_xlim())
        event_x = getattr(event, "x", None)
        event_y = getattr(event, "y", None)
        if event_x is not None:
            tolerance = self.canvas.display_pixels(BOUNDARY_HIT_RADIUS_LOGICAL_PX)
            if event_y is not None and not (
                self.spectrum_axes.bbox.y0 - tolerance
                <= float(event_y)
                <= self.spectrum_axes.bbox.y1 + tolerance
            ):
                return None
            for side, x_data in self._boundary_handle_positions.items():
                if not xmin <= x_data <= xmax:
                    continue
                handle_x = self.spectrum_axes.get_xaxis_transform().transform(
                    (x_data, 0.5)
                )[0]
                if abs(float(event_x) - handle_x) <= tolerance:
                    return side
            return None
        if event.xdata is None:
            return None
        left, right = self.spectrum_axes.get_xlim()
        tolerance = abs(right - left) * 0.02
        for side, x_data in self._boundary_handle_positions.items():
            if xmin <= x_data <= xmax and abs(float(event.xdata) - x_data) <= tolerance:
                return side
        return None

    @staticmethod
    def _boundary_event_pointer_x(event: MouseEvent) -> float | None:
        qt_event = getattr(event, "guiEvent", None)
        if isinstance(qt_event, QMouseEvent):
            return qt_event.position().x()
        x = getattr(event, "x", None)
        return None if x is None else float(x)

    def _move_boundary_preview(self, side: str, energy: float) -> float | None:
        """Request snapping and return the coordinate accepted synchronously."""

        self._boundary_preview_value = None
        if self._mask_interaction_enabled:
            self.mask_boundary_previewed.emit(self.current_group_index, side, energy)
        return self._boundary_preview_value

    def show_mask_boundary_preview(
        self, side: str, coordinates: BoundaryCoordinates, selection: FittingSelection
    ) -> None:
        """Move the handle and shading without publishing the preview selection."""

        axes = self.spectrum_axes
        if side != self._boundary_drag_side or axes is None:
            return
        energy = coordinates.left_energy if side == "left" else coordinates.right_energy
        self._boundary_preview_value = energy
        group = self.current_group_index
        spectrum = self._require_dataset().spectra[group]
        masked_points = _visible_masked_points(
            spectrum.energy,
            spectrum.intensity,
            selection.excluded_mask(group),
            self.y_scale,
        )
        self._remove_boundary_preview_spans()
        self._boundary_preview_spans = _draw_mask_inspection_spans(
            axes, spectrum.energy, masked_points, coordinates
        )
        for span in self._mask_inspection_spans:
            span.set_visible(False)
        self._position_boundary_handle(side, energy)
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _remove_boundary_preview_spans(self) -> None:
        spans, self._boundary_preview_spans = self._boundary_preview_spans, None
        for span in self._mask_inspection_spans:
            span.set_visible(True)
        for span in spans or ():
            span.remove()

    def _position_boundary_handle(self, side: str, energy: float) -> None:
        artist = self._boundary_handle_artists.get(side)
        axes = self.spectrum_axes
        if (
            artist is None
            or axes is None
            or self._boundary_handle_positions.get(side) == energy
        ):
            return
        artist.set_xdata([energy, energy])
        self._boundary_handle_positions[side] = energy
        self._position_boundary_labels(axes)
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _update_mask_gesture(self, x_data: float, y_data: float) -> None:
        """Update one active Rectangle/Lasso only from valid axes coordinates."""

        operation = self._effective_mask_operation()
        self._set_mask_operation_feedback(
            operation,
            inverted=self._modifier_active(),
        )
        if self._mask_tool == "rectangle" and self._mask_preview_rectangle is not None:
            start_x, start_y = self._mask_points[0]
            self._mask_points = [(start_x, start_y), (x_data, y_data)]
            self._mask_preview_rectangle.set_bounds(
                min(start_x, x_data),
                min(start_y, y_data),
                abs(x_data - start_x),
                abs(y_data - start_y),
            )
            self._mask_preview_rectangle.set_edgecolor(_mask_operation_color(operation))
            self._mask_preview_rectangle.set_facecolor(_mask_operation_color(operation))
        elif self._mask_tool == "lasso" and self._mask_preview_line is not None:
            self._mask_points.append((x_data, y_data))
            x_values, y_values = zip(*self._mask_points, strict=True)
            self._mask_preview_line.set_data(x_values, y_values)
            self._mask_preview_line.set_color(_mask_operation_color(operation))

    def _set_boundary_cursor(self, event: MouseEvent) -> None:
        if (
            self._mask_tool == "boundary"
            and self.mask_inspection_mode
            and self._boundary_side_at(event) is not None
        ):
            self.canvas.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.canvas.unsetCursor()

    def _effective_mask_operation(self) -> str:
        return "restore" if self._modifier_active() else self.mask_operation

    @staticmethod
    def _modifier_active() -> bool:
        return bool(
            QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier,
        )

    def _set_mask_operation_feedback(self, operation: str, *, inverted: bool) -> None:
        text = operation.title()
        if inverted:
            alt = QKeySequence(Qt.Key.Key_Alt).toString(
                QKeySequence.SequenceFormat.NativeText
            )
            text += f" ({alt})"
        if self.mask_operation_feedback != text:
            self.mask_operation_feedback = text
            self.mask_operation_feedback_changed.emit(text)

    def _clear_mask_preview_artists(self) -> None:
        if self._mask_preview_rectangle is not None:
            self._mask_preview_rectangle.remove()
            self._mask_preview_rectangle = None
        if self._mask_preview_line is not None:
            self._mask_preview_line.remove()
            self._mask_preview_line = None

    def _cancel_mask_gesture(self) -> None:
        if self.canvas.gesture.active and (
            self._boundary_drag_side is not None or self._mask_points
        ):
            self.canvas.gesture.finish()
        else:
            self._clear_mask_gesture()

    def _clear_mask_gesture(self) -> None:
        self._close_boundary_value_editor()
        side, start = self._boundary_drag_side, self._boundary_drag_start
        self.canvas.unsetCursor()
        self._mask_press_pixel = None
        self._boundary_drag_side = None
        self._boundary_drag_start = None
        self._boundary_press_x = None
        self._boundary_moved_horizontally = False
        self._boundary_preview_value = None
        self._remove_boundary_preview_spans()

        self._mask_dragged = False
        self._mask_points = []
        self._clear_mask_preview_artists()
        self._set_mask_operation_feedback(self.mask_operation, inverted=False)
        if side is not None and start is not None:
            self._position_boundary_handle(side, start)
            self.mask_boundary_preview_cancelled.emit()
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _toggle_overview(self) -> None:
        self.set_overview_visible(not self.overview_visible)

    def _update_overview_toggle(self) -> None:
        action = "Hide" if self.overview_visible else "Show"
        self.overview_toggle_button.setText("S(Q,E) Heatmap")
        self.overview_toggle_button.setToolTip(f"{action} S(Q,E) heatmap")
        blocker = QSignalBlocker(self.overview_toggle_button)
        self.overview_toggle_button.setChecked(self.overview_visible)
        del blocker

    def _select_group_from_navigation_axes(
        self,
        axes: Axes | None,
        coordinate: float,
    ) -> None:
        if (
            self._navigation_enabled
            and axes is not None
            and axes is self._navigation_axes()
        ):
            group = self._nearest_navigation_group(axes, coordinate)
            if group != self.current_group_index:
                self._set_current_group(group, from_scrub=True)

    def select_group_from_navigator(self, coordinate: float) -> None:
        """Select the nearest real Group from the collapsed navigator strip."""

        dataset = self._require_dataset()
        group_index = int(
            np.argmin(
                np.abs(
                    np.arange(1, len(dataset.spectra) + 1, dtype=np.float64)
                    - coordinate,
                ),
            ),
        )
        if group_index != self.current_group_index:
            self.set_current_group(group_index)

    def set_y_scale(self, scale: str) -> bool:
        """Select a Matplotlib-only y-scale without changing source arrays."""

        if scale not in {"linear", "symlog", "log"}:
            raise ValueError("y scale must be 'linear', 'symlog', or 'log'")
        self._require_dataset()
        self._capture_spectrum_limits()
        if not self._manual_spectrum_x_view:
            self._spectrum_x_limits = None
        self.y_scale = scale
        self._spectrum_y_limits = None
        self._locked_y_limits = None
        self._draw(preserve_view=False)
        if self.y_range_locked and self.spectrum_axes is not None:
            self._locked_y_limits = self.spectrum_axes.get_ylim()
        self.y_scale_changed.emit(scale)
        return True

    def set_heatmap_scale(self, scale: str) -> bool:
        """Select an overview-only color normalization without changing data."""

        if scale not in {"linear", "log"}:
            raise ValueError("heatmap scale must be 'linear' or 'log'")
        self._require_dataset()
        self.heatmap_scale = scale
        self._draw()
        self.heatmap_scale_changed.emit(scale)
        return True

    def set_y_range_locked(self, locked: bool) -> None:
        """Preserve the current y limits across Group changes only when enabled."""

        self.y_range_locked = locked
        if locked and self.spectrum_axes is not None:
            self._locked_y_limits = self.spectrum_axes.get_ylim()
        elif not locked:
            self._locked_y_limits = None

    def _build_spectrum_context_menu(self) -> QMenu:
        menu = QMenu(self)
        self._add_q_assignment_action(menu)
        menu.addSeparator()
        reset_action = menu.addAction("Reset View")
        reset_action.triggered.connect(self.reset_view)
        scale_menu = menu.addMenu("Y Scale")
        assert scale_menu is not None
        scale_group = QActionGroup(scale_menu)
        scale_group.setExclusive(True)
        for label, scale in (
            ("Linear", "linear"),
            ("SymLog", "symlog"),
            ("Log", "log"),
        ):
            action = scale_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.y_scale == scale)
            action.triggered.connect(
                lambda _checked, value=scale: self.set_y_scale(value),
            )
            scale_group.addAction(action)
        menu.addSeparator()
        lock_action = menu.addAction("Lock Y Range")
        lock_action.setCheckable(True)
        lock_action.setChecked(self.y_range_locked)
        lock_action.triggered.connect(self.set_y_range_locked)
        if self.mask_edit_available:
            menu.addSeparator()
            self._add_mask_edit_action(menu)
        menu.addSeparator()
        save = menu.addAction("Save Figure…")
        save.setEnabled(self.spectrum_axes is not None)
        save.triggered.connect(self.save_spectrum_requested.emit)
        return menu

    def _show_spectrum_context_menu(self, position: QPoint) -> None:
        if self.canvas.gesture.active or self.spectrum_axes is None:
            return
        menu = self._build_spectrum_context_menu()
        try:
            menu.exec(self.canvas.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _show_overview_context_menu(self, position: QPoint) -> None:
        axes = self.overview_axes or self.navigator_axes
        if axes is None or self.overview_canvas.gesture.active:
            return
        menu = self._build_overview_context_menu()
        try:
            menu.exec(self.overview_canvas.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _build_overview_context_menu(self) -> QMenu:
        """Build display and workflow commands for the overview figure."""

        menu = QMenu(self)
        scale_menu = menu.addMenu("Heatmap Scale")
        assert scale_menu is not None
        scale_group = QActionGroup(scale_menu)
        scale_group.setExclusive(True)
        for label, scale in (("Linear", "linear"), ("Log", "log")):
            action = scale_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.heatmap_scale == scale)
            action.triggered.connect(
                lambda _checked, value=scale: self.set_heatmap_scale(value)
            )
            scale_group.addAction(action)
        menu.addSeparator()
        self._add_q_assignment_action(menu)
        self._add_mask_edit_action(menu)
        menu.addSeparator()
        save = menu.addAction("Save Figure…")
        save.setEnabled(
            self.overview_axes is not None or self.navigator_axes is not None
        )
        save.triggered.connect(self.save_overview_requested.emit)
        return menu

    @property
    def overview_export_chrome(self) -> tuple[str, str]:
        return self._overview_text, self._overview_border

    def _show_navigation_q_context_menu(
        self,
        source: QWidget,
        position: QPoint,
    ) -> None:
        """Expose Q assignment where Group/Q navigation is already in use."""

        if self.dataset is None:
            return
        menu = QMenu(self)
        self._add_q_assignment_action(menu)
        try:
            menu.exec(source.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _add_q_assignment_action(self, menu: QMenu) -> None:
        dataset = self._require_dataset()
        action = menu.addAction(
            "Edit Q…" if dataset.q_bins is not None else "Assign Q…",
        )
        action.triggered.connect(self.q_assignment_requested.emit)

    def _add_mask_edit_action(self, menu: QMenu) -> None:
        if not self.mask_edit_available:
            return
        action = menu.addAction("Edit Mask…")
        action.triggered.connect(self.mask_edit_requested.emit)

    def _on_scroll(self, event: MouseEvent) -> None:
        if self.canvas.gesture.active or self.overview_canvas.gesture.active:
            return
        if self.spectrum_axes is not None and _event_touches_axes(
            event,
            self.spectrum_axes,
        ):
            self._zoom_spectrum(event)
            return
        axes = event.inaxes
        if axes is None or axes is not self.overview_axes or event.xdata is None:
            return
        left, right = axes.get_xlim()
        scale = 0.8 if event.button == "up" else 1.25
        cursor = float(event.xdata)
        axes.set_xlim(
            cursor - (cursor - left) * scale,
            cursor + (right - cursor) * scale,
        )
        if axes is self.spectrum_axes:
            self._spectrum_x_limits = axes.get_xlim()
            self.canvas.draw_idle()  # type: ignore[no-untyped-call]
        else:
            self.overview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _zoom_spectrum(self, event: MouseEvent) -> None:
        """Zoom spectrum axes around the pointer without changing any data state."""

        axes = self.spectrum_axes
        if (
            self.canvas.gesture.active
            or axes is None
            or event.x is None
            or event.y is None
        ):
            return
        bbox = axes.bbox
        inside_body = bbox.contains(event.x, event.y)
        in_x_axis = bbox.x0 <= event.x <= bbox.x1 and event.y < bbox.y0
        in_y_axis = bbox.y0 <= event.y <= bbox.y1 and event.x < bbox.x0
        if not (inside_body or in_x_axis or in_y_axis):
            return
        self._close_boundary_value_editor()
        x_cursor, y_cursor = axes.transData.inverted().transform((event.x, event.y))
        scale = 0.8 if event.button == "up" else 1.25
        if inside_body or in_x_axis:
            axes.set_xlim(*zoom_limits(axes.get_xlim(), float(x_cursor), scale))
            self._spectrum_x_limits = axes.get_xlim()
            self._manual_spectrum_x_view = True
        if inside_body or in_y_axis:
            axes.set_ylim(*zoom_limits(axes.get_ylim(), float(y_cursor), scale))
            self._spectrum_y_limits = axes.get_ylim()
            if self.y_range_locked:
                self._locked_y_limits = axes.get_ylim()
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _require_dataset(self) -> ReducedDataset:
        if self.dataset is None:
            raise RuntimeError("no reduced dataset is open")
        return self.dataset


def _overview_x_cell_bounds(
    dataset: ReducedDataset,
    coordinates: np.ndarray,
) -> tuple[tuple[float, float], ...]:
    """Return display-only contiguous x-cell bounds around Group/Q centers."""

    return display_q_cell_bounds(dataset.q_bins, coordinates)


def _overview_group_index_at_coordinate(
    coordinate: float,
    representatives: np.ndarray,
    cell_bounds: tuple[tuple[float, float], ...],
) -> int:
    """Resolve a rendered overview cell before falling back to representative Q."""

    for index, (lower, upper) in enumerate(cell_bounds):
        is_last = index + 1 == len(cell_bounds)
        if lower <= coordinate < upper or (is_last and coordinate == upper):
            return index
    return int(np.argmin(np.abs(representatives - coordinate)))


def _navigation_coordinate_from_event(
    event: MouseEvent,
    axes: Axes,
) -> float | None:
    """Resolve an owned horizontal drag, clamped to the navigation axes."""

    display_event_x = getattr(event, "x", None)
    if display_event_x is not None:
        display_x = float(np.clip(display_event_x, axes.bbox.xmin, axes.bbox.xmax))
        data_x = axes.transData.inverted().transform((display_x, axes.bbox.ymin))[0]
        return float(data_x)
    if event.inaxes is axes and event.xdata is not None:
        return float(event.xdata)
    return None


def _discrete_label_indices(
    display_positions: np.ndarray,
    label_widths: np.ndarray,
    *,
    display_bounds: tuple[float, float],
    gap: float,
) -> tuple[int, ...]:
    """Choose stable, approximately even scale labels that do not overlap."""

    group_count = len(display_positions)
    if not group_count:
        return ()
    if group_count == 1:
        half_width = label_widths[0] / 2.0
        return (
            (0,)
            if display_bounds[0] <= display_positions[0] - half_width
            and display_positions[0] + half_width <= display_bounds[1]
            else ()
        )
    for label_count in range(group_count, 1, -1):
        indices = tuple(
            int(index)
            for index in np.rint(
                np.linspace(0, group_count - 1, label_count),
            ).astype(np.int64)
        )
        ordered = sorted(indices, key=lambda index: display_positions[index])
        inside_bounds = all(
            display_bounds[0] <= display_positions[index] - label_widths[index] / 2.0
            and display_positions[index] + label_widths[index] / 2.0
            <= display_bounds[1]
            for index in indices
        )
        separated = all(
            abs(display_positions[right] - display_positions[left])
            >= (label_widths[left] + label_widths[right]) / 2.0 + gap
            for left, right in zip(ordered, ordered[1:], strict=False)
        )
        if inside_bounds and separated:
            return indices
    first_half_width = label_widths[0] / 2.0
    if (
        display_bounds[0] <= display_positions[0] - first_half_width
        and display_positions[0] + first_half_width <= display_bounds[1]
    ):
        return (0,)
    return ()


class _NonpositiveUnderLogNorm(LogNorm):
    """Log-normalize positives while mapping finite nonpositives below range."""

    def __call__(
        self,
        value: Any,
        clip: bool | None = None,
    ) -> Any:
        scalar = np.isscalar(value)
        raw = np.asanyarray(value)
        normalized = np.ma.asarray(super().__call__(value, clip=clip))
        data = np.array(normalized.data, copy=True)
        mask = np.array(np.ma.getmaskarray(normalized), copy=True)
        nonpositive = np.isfinite(raw) & (raw <= 0.0)
        data[nonpositive] = -1.0
        mask[nonpositive] = False
        result = np.ma.array(data, mask=mask)
        return result[()] if scalar else result


def _intensity_normalization(
    values: np.ndarray,
    scale: str = "linear",
) -> Normalize | None:
    """Create one raw-intensity color mapping shared by every overview column."""

    if not values.size:
        return None
    if scale == "log":
        positive = values[values > 0.0]
        if not positive.size:
            return Normalize(vmin=0.0, vmax=1.0, clip=True)
        return _NonpositiveUnderLogNorm(
            vmin=float(np.min(positive)),
            vmax=float(np.max(positive)),
        )
    if scale != "linear":
        raise ValueError("heatmap scale must be 'linear' or 'log'")
    return Normalize(vmin=float(np.min(values)), vmax=float(np.max(values)))


def _draw_spectrum_overview_column(
    axes: Axes,
    x_bounds: tuple[float, float],
    energy: np.ndarray,
    intensity: np.ndarray,
    norm: Normalize | None,
) -> QuadMesh | None:
    """Draw one unresampled spectrum as adjacent display-only energy cells."""

    finite_energy = np.isfinite(energy)
    if not np.any(finite_energy):
        return None
    column_energy = energy[finite_energy]
    column_intensity = intensity[finite_energy]
    order = np.argsort(column_energy, kind="stable")
    column_energy = column_energy[order]
    column_intensity = column_intensity[order]
    if column_energy.size > 1 and np.any(np.diff(column_energy) <= 0.0):
        return None
    masked_intensity = np.ma.masked_invalid(column_intensity).reshape(-1, 1)
    return axes.pcolormesh(
        np.asarray(x_bounds),
        center_cell_edges(column_energy),
        masked_intensity,
        cmap=OVERVIEW_COLORMAP,
        norm=norm,
        shading="flat",
        edgecolors="none",
        antialiased=False,
        snap=True,
    )


def _draw_mask_overlay_column(
    axes: Axes,
    x_bounds: tuple[float, float],
    energy: np.ndarray,
    excluded_mask: np.ndarray,
    *,
    color: str,
) -> None:
    """Overlay excluded cells without changing their source intensity values."""

    finite = np.isfinite(energy)
    if not np.any(finite):
        return
    coordinates = energy[finite]
    excluded = excluded_mask[finite]
    order = np.argsort(coordinates, kind="stable")
    coordinates = coordinates[order]
    excluded = excluded[order]
    if coordinates.size > 1 and np.any(np.diff(coordinates) <= 0.0):
        return
    edges = center_cell_edges(coordinates)
    indices = np.flatnonzero(excluded)
    if not indices.size:
        return
    starts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1]
    stops = np.r_[starts[1:] - 1, indices.size - 1]
    left, right = x_bounds
    patches = [
        Rectangle(
            (left, edges[indices[start]]),
            right - left,
            edges[indices[stop] + 1] - edges[indices[start]],
        )
        for start, stop in zip(starts, stops, strict=True)
    ]
    with rc_context({"hatch.color": HEATMAP_MASK_HATCH}):
        overlay = PatchCollection(
            patches,
            facecolor=to_rgba(color, HEATMAP_MASK_ALPHA),
            edgecolor=HEATMAP_MASK_HATCH,
            linewidth=0,
            hatch="///",
            zorder=4.1,
        )
    axes.add_collection(overlay, autolim=False)


def _visible_masked_points(
    energy: np.ndarray, intensity: np.ndarray, excluded: np.ndarray, y_scale: str
) -> np.ndarray:
    masked = np.isfinite(energy) & np.isfinite(intensity) & excluded
    return np.asarray(masked & (intensity > 0.0) if y_scale == "log" else masked)


def _draw_mask_inspection_spans(
    axes: Axes,
    energy: np.ndarray,
    masked: np.ndarray,
    boundaries: BoundaryCoordinates | None,
) -> tuple[Rectangle, ...]:
    """Add restrained task-only range cues behind individually inspectable points."""

    indices = np.flatnonzero(masked)
    if not indices.size:
        return ()
    spans = []
    starts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1]
    stops = np.r_[starts[1:], indices.size]
    for start, stop in zip(starts, stops, strict=True):
        run = indices[start:stop]
        first, last = run[0], run[-1]
        start_energy, end_energy = energy[first], energy[last]
        if boundaries is not None:
            for adjacent, endpoint in ((first - 1, first), (last + 1, last)):
                if not 0 <= adjacent < len(energy):
                    continue
                boundary = energy[adjacent]
                if (
                    boundary == boundaries.left_energy and energy[endpoint] < boundary
                ) or (
                    boundary == boundaries.right_energy and energy[endpoint] > boundary
                ):
                    if adjacent < first:
                        start_energy = boundary
                    else:
                        end_energy = boundary
        span = Rectangle(
            (start_energy, 0),
            end_energy - start_energy,
            1,
            transform=axes.get_xaxis_transform(which="grid"),
            facecolor="#8d819d",
            alpha=0.12,
            zorder=1,
        )
        span.set_in_layout(False)
        spans.append(span)
    try:
        for span in spans:
            axes.add_artist(span)  # Unlike axvspan, this does not update data limits.
    except Exception:
        for span in spans:
            if span.axes is axes:
                with suppress(Exception):
                    span.remove()
        raise
    return tuple(spans)


def _mask_operation_color(operation: str) -> str:
    """Keep provisional mask intent visible without giving it data meaning."""

    return "#47785a" if operation == "restore" else "#a54a4a"


def _event_touches_axes(event: MouseEvent, axes: Axes) -> bool:
    """Include the data body plus the adjacent x/y axis interaction bands."""

    if event.x is None or event.y is None:
        return event.inaxes is axes
    bbox = axes.bbox
    return bool(
        bbox.contains(event.x, event.y)
        or (bbox.x0 <= event.x <= bbox.x1 and event.y < bbox.y0)
        or (bbox.y0 <= event.y <= bbox.y1 and event.x < bbox.x0)
    )


def _event_hits_text(event: MouseEvent, artist: Text) -> bool:
    """Treat a small band around a rendered label as its practical hit target."""

    if event.x is None or event.y is None:
        return False
    try:
        bbox = artist.get_window_extent()
    except RuntimeError:
        return False
    return bool(bbox.padded(5.0).contains(event.x, event.y))
