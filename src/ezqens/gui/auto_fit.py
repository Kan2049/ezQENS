"""Focused AutoFit candidate and selected-branch comparison dialog."""

from __future__ import annotations

from functools import partial
from threading import Event

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, MouseEvent
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from PySide6.QtCore import (
    QObject,
    QPoint,
    QSignalBlocker,
    QSize,
    Qt,
    QThread,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QActionGroup,
    QCloseEvent,
    QFont,
    QMouseEvent,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ezqens.batch import MultiQExecutionStatus, MultiQFitStatus
from ezqens.derived import DerivedQENSResult, DerivedValueStatus, derive_qens
from ezqens.domain import QBins
from ezqens.fitting import (
    BackgroundModel,
    CandidateFitResult,
    ComponentFamily,
    ComponentIdentity,
    FitResult,
    StandardModelCandidate,
)
from ezqens.gui.dialogs import RunEventQueue
from ezqens.gui.display_format import format_number, format_unit
from ezqens.gui.result_presentation import (
    fit_lorentzian_slots,
    model_display_label,
    series_color,
)
from ezqens.gui.scientific_canvas import (
    SCIENTIFIC_BACKGROUND,
    SCIENTIFIC_BACKGROUND_COLOR,
    SCIENTIFIC_COMPONENT_ALPHA,
    SCIENTIFIC_COMPONENT_LINESTYLE,
    SCIENTIFIC_COMPONENT_LINEWIDTH_PX,
    SCIENTIFIC_ELASTIC_COLOR,
    SCIENTIFIC_FIT_LINEWIDTH_PX,
    SCIENTIFIC_FIT_ZORDER,
    SCIENTIFIC_FOCUS_COLOR,
    SCIENTIFIC_LORENTZIAN_COLORS,
    SCIENTIFIC_MEASURED_COLOR,
    SCIENTIFIC_RESIDUAL_COLOR,
    SCIENTIFIC_TOTAL_FIT_COLOR,
    SCIENTIFIC_UNCERTAINTY_COLOR,
    ScientificCanvas,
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
from ezqens.gui.theme import Q_NAVIGATION_SELECTION
from ezqens.gui.unexpected_error import WorkerFailure
from ezqens.workflow import (
    AutoFitCandidateBranchResult,
    ManualFitDraft,
    SelectedAutoFitMultiQResult,
    SelectedAutoFitProgressEvent,
    SingleQAutoFitOutcome,
    WorkflowProject,
    continue_selected_auto_fit_candidates,
)

_ZOOM_DRAG_THRESHOLD_PX = 5.0
_MIN_COMPARISON_PANEL_WIDTH = 320
_MIN_COMPARISON_PANEL_HEIGHT = 300
_MIN_SINGLE_DERIVED_COMPARISON_PANEL_HEIGHT = 400
_MIN_DOUBLE_DERIVED_COMPARISON_PANEL_HEIGHT = 500
_MAX_COMPARISON_COLUMNS = 3
_COMPARISON_BASE_LEFT_MARGIN = 0.07

type _ComparisonEntry = tuple[CandidateFitResult, FitResult | None, str]


class ResultNamesDialog(QDialog):
    """Collect one explicit saved name for each selected AutoFit Result."""

    def __init__(
        self, defaults: tuple[str, ...], parent: QWidget, *, save_as: bool = True
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Results As" if save_as else "Save Results")
        self.name_edits = tuple(QLineEdit(name) for name in defaults)
        layout = QVBoxLayout(self)
        for label, edit in zip(defaults, self.name_edits, strict=True):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(edit, 1)
            layout.addLayout(row)
            edit.textChanged.connect(self._validate_names)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.save_button = QPushButton("Save As…" if save_as else "Save")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)
        self._validate_names()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(edit.text() for edit in self.name_edits)

    def _validate_names(self) -> None:
        self.save_button.setEnabled(all(name.strip() for name in self.names))


class _CandidateRow(QWidget):
    """One independently selectable and checkable AutoFit candidate row."""

    checked_changed = Signal(bool)
    activated = Signal()

    def __init__(
        self,
        name: str,
        reduced_chi_square: str,
        recommendation: str,
        execution_state: str,
        execution_description: str,
        *,
        eligible: bool,
        recommended: bool,
    ) -> None:
        super().__init__()
        self.checkbox = QCheckBox()
        self.checkbox.setObjectName("autoFitCandidateCheckbox")
        self.checkbox.setEnabled(eligible)
        self.checkbox.setToolTip(
            "Select to compare and to fit across all Q"
            if eligible
            else "This candidate has no usable successful fit"
        )
        self.status_dot = QLabel()
        self.status_dot.setObjectName("autoFitCandidateStatusDot")
        self.status_dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.name_label = QLabel(name)
        self.name_label.setObjectName("autoFitCandidateName")
        self.name_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.reduced_chi_square_label = QLabel(reduced_chi_square)
        self.reduced_chi_square_label.setObjectName("autoFitCandidateReducedChiSquare")
        self.reduced_chi_square_label.setProperty("secondary", True)
        self.reduced_chi_square_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.recommendation_label = QLabel(recommendation)
        self.recommendation_label.setObjectName("autoFitCandidateRecommendation")
        self.recommendation_label.setProperty("secondary", True)
        self.recommendation_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        for label in (
            self.status_dot,
            self.name_label,
            self.reduced_chi_square_label,
            self.recommendation_label,
        ):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        if recommended:
            font = QFont(self.name_label.font())
            font.setBold(True)
            self.name_label.setFont(font)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 6, 2)
        layout.setSpacing(4)
        layout.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.checkbox, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.name_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(
            self.reduced_chi_square_label,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        layout.addStretch(1)
        layout.addWidget(
            self.recommendation_label,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.set_execution_state(execution_state, execution_description)
        self.checkbox.toggled.connect(self.checked_changed)

    def set_column_widths(self, name_width: int, statistic_width: int) -> None:
        """Align stable row columns while leaving recommendation space flexible."""

        self.name_label.setFixedWidth(name_width)
        self.reduced_chi_square_label.setFixedWidth(statistic_width)

    def set_content(
        self,
        *,
        name: str,
        reduced_chi_square: str,
        recommendation: str,
        execution_state: str,
        execution_description: str,
    ) -> None:
        self.name_label.setText(name)
        self.reduced_chi_square_label.setText(reduced_chi_square)
        self.recommendation_label.setText(recommendation)
        self.set_execution_state(execution_state, execution_description)

    def set_execution_state(self, state: str, description: str) -> None:
        self.status_dot.setProperty("executionState", state)
        self.status_dot.setToolTip(description)
        self.status_dot.setAccessibleName(description)
        self.status_dot.setAccessibleDescription(description)
        style = self.status_dot.style()
        style.unpolish(self.status_dot)
        style.polish(self.status_dot)

    def set_accessible_content(self, name: str, description: str) -> None:
        self.setAccessibleName(name)
        self.setAccessibleDescription(description)
        self.setToolTip(description)

    def item_size_hint(self) -> QSize:
        """Return content-derived row height without demanding pane width."""

        layout = self.layout()
        assert layout is not None
        return QSize(0, layout.sizeHint().height())

    def set_checked(self, checked: bool) -> None:
        blocker = QSignalBlocker(self.checkbox)
        self.checkbox.setChecked(checked)
        del blocker

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is Qt.MouseButton.LeftButton:
            self.activated.emit()
        super().mousePressEvent(event)


class _ComparisonScrollArea(QScrollArea):
    """Report viewport changes so the small-multiple grid can reflow."""

    viewport_resized = Signal()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.viewport_resized.emit()


class _SelectedCandidatesWorker(QObject):
    """Run one public selected-candidate continuation away from the UI thread."""

    progress = Signal(int, object)
    completed = Signal(object)
    failed = Signal(object)

    def __init__(
        self,
        project: WorkflowProject,
        draft: ManualFitDraft,
        outcome: SingleQAutoFitOutcome,
        candidates: tuple[StandardModelCandidate, ...],
        cancel_event: Event,
        run_generation: int,
    ) -> None:
        super().__init__()
        self._project = project
        self._draft = draft
        self._outcome = outcome
        self._candidates = candidates
        self._cancel_event = cancel_event
        self._run_generation = run_generation

    def _publish_progress(self, event: SelectedAutoFitProgressEvent) -> None:
        self.progress.emit(self._run_generation, event)

    @Slot()
    def run(self) -> None:
        try:
            result = continue_selected_auto_fit_candidates(
                self._project,
                self._draft,
                self._outcome,
                self._candidates,
                cancel_requested=self._cancel_event.is_set,
                progress_callback=self._publish_progress,
            )
        except Exception as error:  # noqa: BLE001 - transported to the GUI thread
            self.failed.emit(WorkerFailure.capture(error))
        else:
            self.completed.emit(result)


class AutoFitCandidateDialog(QDialog):
    """Compare AutoFit candidates and retain explicitly selected Q branches."""

    finalization_requested = Signal(str, object)
    running_changed = Signal()

    def __init__(
        self,
        outcome: SingleQAutoFitOutcome,
        parent: QWidget | None = None,
        *,
        project: WorkflowProject | None = None,
        draft: ManualFitDraft | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("autoFitDialog")
        self.setWindowTitle("AutoFit")
        self.setModal(True)
        self.resize(980, 640)
        self.setMinimumSize(760, 500)
        self.outcome = outcome
        self._project = project
        self._draft = draft
        self._candidates = outcome.recommendation.candidate_results
        self._lorentzian_styles_by_candidate = {
            candidate.candidate: self._anchor_lorentzian_styles(candidate)
            for candidate in self._candidates
        }
        self._candidate_items: list[QListWidgetItem] = []
        self._candidate_rows: list[_CandidateRow] = []
        self._executed_branches: dict[
            StandardModelCandidate, AutoFitCandidateBranchResult
        ] = {}
        self.current_group_index = outcome.group_index
        self.y_scale = "linear"
        self.fwhm_y_scale = "linear"
        self.fwhm_visible = False
        self.eisf_visible = False
        self.spectrum_axes: Axes | None = None
        self.residual_axes: Axes | None = None
        self.spectrum_axes_by_candidate: dict[StandardModelCandidate, Axes] = {}
        self.residual_axes_by_candidate: dict[StandardModelCandidate, Axes] = {}
        self.fwhm_axes_by_candidate: dict[StandardModelCandidate, Axes] = {}
        self.eisf_axes_by_candidate: dict[StandardModelCandidate, Axes] = {}
        self.fwhm_current_markers_by_candidate: dict[
            StandardModelCandidate, Rectangle
        ] = {}
        self.eisf_current_markers_by_candidate: dict[
            StandardModelCandidate, Rectangle
        ] = {}
        self._derived_results: dict[StandardModelCandidate, DerivedQENSResult] = {}
        self._x_limits: tuple[float, float] | None = None
        self._y_limits: tuple[float, float] | None = None
        self._residual_y_limits: tuple[float, float] | None = None
        self._derived_q_limits: tuple[float, float] | None = None
        self._fwhm_y_limits: tuple[float, float] | None = None
        self._eisf_y_limits: tuple[float, float] | None = None
        self._zoom_start: tuple[float, float] | None = None
        self._zoom_start_display: tuple[float, float] | None = None
        self._zoom_axes: Axes | None = None
        self._zoom_rectangle: Rectangle | None = None
        self._q_drag_source: tuple[StandardModelCandidate, str] | None = None
        self._q_drag_start_group: int | None = None
        self._q_drag_press_x: float | None = None
        self._q_hover_marker: Rectangle | None = None
        self._comparison_columns = 1
        self._drawing_comparison = False
        self._running = False
        self._finalized = False
        self._cancel_event: Event | None = None
        self._run_events = RunEventQueue(self)
        self._dispose_after_run = False
        self._worker: _SelectedCandidatesWorker | None = None
        self._worker_thread: QThread | None = None
        self._run_candidates: tuple[StandardModelCandidate, ...] = ()
        self._run_result: SelectedAutoFitMultiQResult | None = None
        self._run_error: WorkerFailure | None = None
        self._run_generation = 0
        self._active_run_generation: int | None = None
        self._live_processed_groups: dict[StandardModelCandidate, set[int]] = {}
        self._save_after_run = False

        title = QLabel("AutoFit Candidates")
        title.setObjectName("ezqensDialogTitle")
        recommendation = outcome.recommendation
        summary = QLabel(
            " · ".join(
                (
                    recommendation.primary_family_support.value.replace("_", " "),
                    recommendation.primary_residual_adequacy.value.replace("_", " "),
                ),
            ).capitalize(),
        )
        summary.setObjectName("autoFitRecommendationSummary")
        summary.setProperty("secondary", True)
        summary.setWordWrap(True)

        self.candidate_list = QListWidget()
        self.candidate_list.setObjectName("autoFitCandidateList")
        self.candidate_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.candidate_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.candidate_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.candidate_list.setSpacing(0)
        self.candidate_list.setUniformItemSizes(True)
        for row, candidate in enumerate(self._candidates):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, row)
            recommended = candidate is recommendation.most_recommended
            accessible_description = self._candidate_accessible_description(candidate)
            item.setData(
                Qt.ItemDataRole.AccessibleTextRole,
                model_display_label(candidate.candidate),
            )
            item.setData(
                Qt.ItemDataRole.AccessibleDescriptionRole,
                accessible_description,
            )
            row_widget = _CandidateRow(
                model_display_label(candidate.candidate),
                self._candidate_reduced_chi_square_text(candidate),
                self._candidate_recommendation_text(candidate),
                *self._candidate_execution_state(candidate),
                eligible=candidate.success,
                recommended=recommended,
            )
            row_widget.set_accessible_content(
                model_display_label(candidate.candidate),
                accessible_description,
            )
            row_widget.checked_changed.connect(
                lambda checked, index=row: self._candidate_check_changed(index, checked)
            )
            row_widget.activated.connect(
                lambda index=row: self.candidate_list.setCurrentRow(index)
            )
            self.candidate_list.addItem(item)
            self.candidate_list.setItemWidget(item, row_widget)
            item.setSizeHint(row_widget.item_size_hint())
            self._candidate_items.append(item)
            self._candidate_rows.append(row_widget)
        if self._candidate_rows:
            name_width = max(
                row.name_label.sizeHint().width() for row in self._candidate_rows
            )
            statistic_width = max(
                row.reduced_chi_square_label.sizeHint().width()
                for row in self._candidate_rows
            )
            for item, candidate_row in zip(
                self._candidate_items,
                self._candidate_rows,
                strict=True,
            ):
                candidate_row.set_column_widths(name_width, statistic_width)
                item.setSizeHint(candidate_row.item_size_hint())

        self.candidate_note_label = QLabel()
        self.candidate_note_label.setObjectName("autoFitRecommendationReason")
        self.candidate_note_label.setProperty("secondary", True)
        self.candidate_note_label.setWordWrap(True)

        self.run_selected_button = QPushButton("Fit to All Q")
        self.run_selected_button.setObjectName("autoFitRunSelectedButton")
        self.run_selected_button.clicked.connect(self.run_selected_across_q)
        self.selection_status_label = QLabel()
        self.selection_status_label.setObjectName("autoFitSelectionStatus")
        self.selection_status_label.setProperty("secondary", True)
        self.selection_status_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("autoFitBusyIndicator")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(84)
        self.progress_bar.hide()
        self.progress_label = QLabel()
        self.progress_label.setObjectName("autoFitProgressLabel")
        self.progress_label.setProperty("secondary", True)
        self.progress_label.hide()
        self.run_row = QHBoxLayout()
        self.run_row.setContentsMargins(0, 0, 0, 0)
        self.run_row.setSpacing(7)
        self.run_row.addWidget(self.run_selected_button)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left_layout.addWidget(title)
        left_layout.addWidget(summary)
        left_layout.addWidget(self.candidate_list, 1)
        left_layout.addWidget(self.candidate_note_label)
        left_layout.addLayout(self.run_row)
        left_layout.addWidget(self.progress_label)
        left_layout.addWidget(self.selection_status_label)

        self.preview_title = QLabel()
        self.preview_title.setObjectName("autoFitPreviewTitle")
        self.preview_title.setProperty("secondary", True)
        self.preview_selection_label = QLabel()
        self.preview_selection_label.setObjectName("autoFitPreviewSelection")
        self.preview_selection_label.setProperty("secondary", True)
        self.previous_group_button = QPushButton("‹")
        self.previous_group_button.setObjectName("autoFitPreviousGroupButton")
        self.previous_group_button.setToolTip("Previous Group")
        self.previous_group_button.clicked.connect(
            lambda: self.set_current_group(self.current_group_index - 1)
        )
        self.next_group_button = QPushButton("›")
        self.next_group_button.setObjectName("autoFitNextGroupButton")
        self.next_group_button.setToolTip("Next Group")
        self.next_group_button.clicked.connect(
            lambda: self.set_current_group(self.current_group_index + 1)
        )
        self.fwhm_view_button = QToolButton()
        self.fwhm_view_button.setObjectName("autoFitFwhmViewButton")
        self.fwhm_view_button.setProperty("viewToggle", True)
        self.fwhm_view_button.setText("FWHM")
        self.fwhm_view_button.setCheckable(True)
        self.fwhm_view_button.setToolTip("Show FWHM across Q for compared results")
        self.fwhm_view_button.toggled.connect(self.set_fwhm_visible)
        self.eisf_view_button = QToolButton()
        self.eisf_view_button.setObjectName("autoFitEisfViewButton")
        self.eisf_view_button.setProperty("viewToggle", True)
        self.eisf_view_button.setText("EISF")
        self.eisf_view_button.setCheckable(True)
        self.eisf_view_button.setToolTip("Show EISF across Q for compared results")
        self.eisf_view_button.toggled.connect(self.set_eisf_visible)
        self.run_row.addWidget(self.fwhm_view_button)
        self.run_row.addWidget(self.eisf_view_button)
        self.run_row.addWidget(self.progress_bar)
        self.run_row.addStretch(1)
        self.preview_header = QWidget()
        self.preview_header.setObjectName("autoFitPreviewHeader")
        preview_header = QHBoxLayout(self.preview_header)
        preview_header.setContentsMargins(0, 0, 0, 0)
        preview_header.setSpacing(6)
        preview_header.addWidget(self.previous_group_button)
        preview_header.addWidget(self.next_group_button)
        preview_header.addWidget(self.preview_title)
        preview_header.addWidget(self.preview_selection_label)
        preview_header.addStretch(1)

        self.preview_canvas = ScientificCanvas()
        self.preview_canvas.setObjectName("autoFitPreviewCanvas")
        self.preview_canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview_canvas.customContextMenuRequested.connect(
            self._show_preview_context_menu
        )
        self.preview_canvas.mpl_connect("scroll_event", self._on_scroll)
        self.preview_canvas.mpl_connect("button_press_event", self._on_button_press)
        self.preview_canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.preview_canvas.mpl_connect("button_release_event", self._on_button_release)
        self.preview_canvas.mpl_connect("draw_event", self._fit_comparison_left_margin)
        self.comparison_scroll_area = _ComparisonScrollArea()
        self.comparison_scroll_area.setObjectName("autoFitComparisonScrollArea")
        self.comparison_scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.comparison_scroll_area.setWidgetResizable(True)
        self.comparison_scroll_area.setWidget(self.preview_canvas)
        self.comparison_scroll_area.viewport_resized.connect(
            self._comparison_view_resized
        )
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.preview_header)
        right_layout.addWidget(self.comparison_scroll_area, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("autoFitCandidateSplitter")
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 640])

        self.cancel_button = QPushButton("Cancel")
        self._cancel_pressed_running: bool | None = None
        self.cancel_button.pressed.connect(self._record_cancel_press)
        self.cancel_button.clicked.connect(self._cancel_or_reject)
        self.primary_button = QPushButton("Apply")
        self.primary_button.setObjectName("autoFitPrimaryButton")
        self.primary_button.setDefault(True)
        self.primary_button.clicked.connect(self._request_finalization)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.primary_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(splitter, 1)
        layout.addLayout(buttons)

        self.candidate_list.currentRowChanged.connect(self._focus_candidate)
        initial_row = self._initial_row()
        if 0 <= initial_row < len(self._candidate_rows):
            self._candidate_rows[initial_row].set_checked(
                self._candidates[initial_row].success
            )
        self.candidate_list.setCurrentRow(initial_row)
        self._update_candidate_rows()
        self._sync_controls()

    @property
    def focused_candidate(self) -> CandidateFitResult | None:
        """Return the active candidate independently of checkbox state."""

        row = self.candidate_list.currentRow()
        return self._candidates[row] if 0 <= row < len(self._candidates) else None

    @property
    def checked_candidates(self) -> tuple[CandidateFitResult, ...]:
        """Return checked usable evidence in canonical candidate-list order."""

        return tuple(
            candidate
            for candidate, row in zip(
                self._candidates, self._candidate_rows, strict=True
            )
            if row.checkbox.isChecked() and candidate.success
        )

    @property
    def executed_branches(
        self,
    ) -> tuple[AutoFitCandidateBranchResult, ...]:
        """Return cached branches in canonical candidate-list order."""

        return tuple(
            self._executed_branches[candidate.candidate]
            for candidate in self._candidates
            if candidate.candidate in self._executed_branches
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def candidate_checkbox(self, row: int) -> QCheckBox:
        """Return one row checkbox for focused interaction tests."""

        return self._candidate_rows[row].checkbox

    def set_candidate_checked(self, row: int, checked: bool) -> bool:
        """Set one eligible checkbox without changing the active row."""

        candidate = self._candidates[row]
        if checked and not candidate.success:
            return False
        self._candidate_rows[row].checkbox.setChecked(checked)
        return True

    def reject(self) -> None:
        """Cancel running work, or close without retaining a final choice."""

        presented_running = self._running
        self._run_events.flush()
        if self._finalized:
            return
        if presented_running:
            self.request_cancel()
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        presented_running = self._running
        self._run_events.flush()
        if self._finalized:
            event.accept()
            return
        if presented_running:
            self.request_cancel()
            event.ignore()
            return
        self._finish_q_selection_drag()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._finalized = True
        self._finish_q_selection_drag()
        super().done(result)

    def _initial_row(self) -> int:
        recommended = self.outcome.recommendation.most_recommended
        if recommended is not None:
            return next(
                index
                for index, candidate in enumerate(self._candidates)
                if candidate is recommended
            )
        return next(
            (
                index
                for index, candidate in enumerate(self._candidates)
                if candidate.success
            ),
            0,
        )

    def _candidate_accessible_description(self, candidate: CandidateFitResult) -> str:
        _state, execution_description = self._candidate_execution_state(candidate)
        return "\n".join(
            (
                " · ".join(
                    filter(
                        None,
                        (
                            model_display_label(candidate.candidate),
                            self._candidate_recommendation_description(candidate),
                        ),
                    )
                ),
                self._candidate_statistics_text(candidate),
                execution_description,
            )
        )

    def _candidate_recommendation_text(self, candidate: CandidateFitResult) -> str:
        if candidate is self.outcome.recommendation.most_recommended:
            return "Most Recommended"
        if candidate is self.outcome.recommendation.best_supported_candidate:
            return "Best Supported"
        return ""

    def _candidate_recommendation_description(
        self, candidate: CandidateFitResult
    ) -> str:
        labels: list[str] = []
        if candidate is self.outcome.recommendation.most_recommended:
            labels.append("Most Recommended")
        if candidate is self.outcome.recommendation.best_supported_candidate:
            labels.append("Best Supported")
        return " · ".join(labels)

    @staticmethod
    def _candidate_statistics_text(candidate: CandidateFitResult) -> str:
        if candidate.fit is None:
            return "Statistics unavailable"
        statistics = candidate.fit.statistics
        return (
            f"AICc {format_number(statistics.aicc)}  ·  "
            f"BIC {format_number(statistics.bic)}  ·  "
            f"reduced χ² {format_number(statistics.reduced_chi_square)}"
        )

    @staticmethod
    def _candidate_reduced_chi_square_text(candidate: CandidateFitResult) -> str:
        if candidate.fit is None:
            return "χ²/ν —"
        return f"χ²/ν {format_number(candidate.fit.statistics.reduced_chi_square)}"

    def _candidate_check_changed(self, row: int, checked: bool) -> None:
        candidate = self._candidates[row]
        if checked and not candidate.success:
            self._candidate_rows[row].set_checked(False)
            return
        self._capture_view_state()
        self._residual_y_limits = None
        self._update_candidate_rows()
        self._sync_controls()
        self._draw_comparison()

    def _focus_candidate(self, _row: int) -> None:
        self._capture_view_state()
        self._sync_controls()
        self._draw_comparison()

    def _candidate_execution_state(
        self, candidate: CandidateFitResult
    ) -> tuple[str, str]:
        if not candidate.success:
            return "red", "Anchor unavailable"
        cached = self._executed_branches.get(candidate.candidate)
        if cached is None:
            return "orange", "Anchor ready"
        if cached.branch_result.status is MultiQExecutionStatus.COMPLETED:
            return "green", "All Q groups processed"
        return "orange", "Partial Q coverage"

    def _update_candidate_rows(self) -> None:
        for item, row, candidate in zip(
            self._candidate_items,
            self._candidate_rows,
            self._candidates,
            strict=True,
        ):
            execution_state, execution_description = self._candidate_execution_state(
                candidate
            )
            row.set_content(
                name=model_display_label(candidate.candidate),
                reduced_chi_square=self._candidate_reduced_chi_square_text(candidate),
                recommendation=self._candidate_recommendation_text(candidate),
                execution_state=execution_state,
                execution_description=execution_description,
            )
            accessible_description = self._candidate_accessible_description(candidate)
            item.setData(
                Qt.ItemDataRole.AccessibleDescriptionRole,
                accessible_description,
            )
            row.set_accessible_content(
                model_display_label(candidate.candidate),
                accessible_description,
            )
            item.setSizeHint(row.item_size_hint())

    def _sync_controls(self) -> None:
        checked = self.checked_candidates
        pending = tuple(
            item for item in checked if item.candidate not in self._executed_branches
        )
        has_execution_context = self._project is not None and self._draft is not None
        self.run_selected_button.setEnabled(
            has_execution_context and bool(pending) and not self._running
        )
        single = len(checked) == 1
        ready = has_execution_context and bool(checked) and not self._running
        self.primary_button.setText("Apply" if single and pending else "Save")
        self.primary_button.setEnabled(ready)
        for row, candidate in zip(self._candidate_rows, self._candidates, strict=True):
            row.checkbox.setEnabled(candidate.success and not self._running)
        executed_checked = sum(
            item.candidate in self._executed_branches for item in checked
        )
        if checked:
            self.selection_status_label.setText(
                f"{len(checked)} selected · {executed_checked} fitted · "
                f"{len(pending)} not fitted"
            )
        else:
            self.selection_status_label.setText("Select candidates to compare")
        self._update_calculated_groups()
        self._update_active_candidate_note()
        self._sync_derived_view_controls()

        navigable = bool(executed_checked) and not self._running
        group_count = self._group_count()
        self.previous_group_button.setEnabled(
            navigable and self.current_group_index > 0
        )
        self.next_group_button.setEnabled(
            navigable and self.current_group_index + 1 < group_count
        )

    def _sync_derived_view_controls(self) -> None:
        available = bool(self._executed_branches)
        if not available:
            self.fwhm_visible = False
            self.eisf_visible = False
            for button in (self.fwhm_view_button, self.eisf_view_button):
                blocker = QSignalBlocker(button)
                button.setChecked(False)
                del blocker
        self.fwhm_view_button.setVisible(available)
        self.eisf_view_button.setVisible(available)

    def _calculated_group_counts(self) -> tuple[int, int]:
        group_count = self._group_count()
        calculated = 0
        for candidate in self.checked_candidates:
            processed = set(self._live_processed_groups.get(candidate.candidate, ()))
            cached = self._executed_branches.get(candidate.candidate)
            if cached is not None:
                processed.update(
                    outcome.group_index
                    for outcome in cached.branch_result.outcomes
                    if outcome.status is not MultiQFitStatus.NOT_RUN
                )
            else:
                processed.add(self.outcome.group_index)
            calculated += len(processed)
        return calculated, len(self.checked_candidates) * group_count

    def _update_calculated_groups(self) -> None:
        calculated, total = self._calculated_group_counts()
        self.progress_label.setText(f"Calculated: {calculated} of {total} Groups")
        self.progress_label.show()

    def _update_active_candidate_note(self) -> None:
        candidate = self.focused_candidate
        self.candidate_note_label.setText(self._candidate_note(candidate))

    def _candidate_note(self, candidate: CandidateFitResult | None) -> str:
        if candidate is None:
            return "No notes for this candidate."
        recommendation = self.outcome.recommendation
        messages: list[str] = []
        assessments = (
            *recommendation.transition_assessments,
            recommendation.additional_complexity,
        )
        for assessment in assessments:
            proposed = assessment.proposed_candidate
            if proposed is not None and proposed.candidate == candidate.candidate:
                messages.append(assessment.reason)
        messages.extend(
            limitation.message
            for limitation in recommendation.interpretation_limitations
            if limitation.candidate.candidate == candidate.candidate
        )
        messages.extend(
            warning.message
            for warning in recommendation.scientific_warnings
            if warning.candidate is not None
            and warning.candidate.candidate == candidate.candidate
        )
        unique_messages = tuple(dict.fromkeys(messages))
        return (
            "\n".join(f"• {message}" for message in unique_messages)
            if unique_messages
            else "No notes for this candidate."
        )

    def set_y_scale(self, scale: str) -> bool:
        """Change the shared comparison spectrum presentation scale."""

        if scale not in {"linear", "symlog", "log"}:
            raise ValueError(
                "AutoFit preview y scale must be 'linear', 'symlog', or 'log'"
            )
        if scale == self.y_scale:
            return False
        self._capture_view_state()
        self.y_scale = scale
        self._y_limits = None
        self._draw_comparison()
        return True

    def set_fwhm_y_scale(self, scale: str) -> bool:
        """Change only the derived FWHM presentation scale."""

        if scale not in {"linear", "log"}:
            raise ValueError("FWHM y scale must be 'linear' or 'log'")
        if scale == self.fwhm_y_scale:
            return False
        self._capture_view_state()
        self.fwhm_y_scale = scale
        self._fwhm_y_limits = None
        self._draw_comparison()
        return True

    @Slot(bool)
    def set_fwhm_visible(self, visible: bool) -> bool:
        """Show or hide the global FWHM comparison row without fitting."""

        if visible and not self._executed_branches:
            blocker = QSignalBlocker(self.fwhm_view_button)
            self.fwhm_view_button.setChecked(False)
            del blocker
            return False
        if visible == self.fwhm_visible:
            return False
        self._capture_view_state()
        self.fwhm_visible = visible
        if self.fwhm_view_button.isChecked() != visible:
            blocker = QSignalBlocker(self.fwhm_view_button)
            self.fwhm_view_button.setChecked(visible)
            del blocker
        self._draw_comparison()
        return True

    @Slot(bool)
    def set_eisf_visible(self, visible: bool) -> bool:
        """Show or hide the global EISF comparison row without fitting."""

        if visible and not self._executed_branches:
            blocker = QSignalBlocker(self.eisf_view_button)
            self.eisf_view_button.setChecked(False)
            del blocker
            return False
        if visible == self.eisf_visible:
            return False
        self._capture_view_state()
        self.eisf_visible = visible
        if self.eisf_view_button.isChecked() != visible:
            blocker = QSignalBlocker(self.eisf_view_button)
            self.eisf_view_button.setChecked(visible)
            del blocker
        self._draw_comparison()
        return True

    def set_current_group(self, group_index: int) -> bool:
        """Move every checked executed branch to one shared Q group."""

        return self._set_current_group(group_index, from_scrub=False)

    def _set_current_group(self, group_index: int, *, from_scrub: bool) -> bool:
        if not 0 <= group_index < self._group_count():
            return False
        if group_index == self.current_group_index:
            return False
        if not from_scrub:
            self._finish_q_selection_drag()
        self._capture_view_state()
        if not from_scrub:
            self._y_limits = None
        self.current_group_index = group_index
        self._sync_controls()
        self._draw_comparison()
        return True

    def reset_view(self) -> None:
        """Restore the full current-comparison extent without refitting."""

        self._x_limits = None
        self._y_limits = None
        self._residual_y_limits = None
        self._derived_q_limits = None
        self._fwhm_y_limits = None
        self._eisf_y_limits = None
        self._draw_comparison()

    def _build_preview_context_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.aboutToShow.connect(self.preview_canvas.gesture.finish)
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
                lambda _checked, value=scale: self.set_y_scale(value)
            )
            scale_group.addAction(action)
        if self.fwhm_visible:
            fwhm_scale_menu = menu.addMenu("FWHM Y Scale")
            assert fwhm_scale_menu is not None
            fwhm_scale_group = QActionGroup(fwhm_scale_menu)
            fwhm_scale_group.setExclusive(True)
            for label, scale in (("Linear", "linear"), ("Log", "log")):
                action = fwhm_scale_menu.addAction(label)
                action.setCheckable(True)
                action.setChecked(self.fwhm_y_scale == scale)
                action.triggered.connect(
                    lambda _checked, value=scale: self.set_fwhm_y_scale(value)
                )
                fwhm_scale_group.addAction(action)
        menu.addSeparator()
        reset_action = menu.addAction("Reset View")
        reset_action.triggered.connect(self.reset_view)
        return menu

    def _show_preview_context_menu(self, position: QPoint) -> None:
        if self.preview_canvas.gesture.active:
            return
        if self.spectrum_axes is None:
            return
        menu = self._build_preview_context_menu()
        try:
            menu.exec(self.preview_canvas.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _comparison_entries(self) -> tuple[_ComparisonEntry, ...]:
        selected = self.checked_candidates
        if not selected:
            focused = self.focused_candidate
            selected = (focused,) if focused is not None else ()
        compared: list[_ComparisonEntry] = []
        for candidate in selected:
            fit: FitResult | None = None
            if self.current_group_index == self.outcome.group_index:
                fit = candidate.fit
                status = "Anchor ready" if fit is not None else "Unavailable"
            else:
                cached = self._executed_branches.get(candidate.candidate)
                if cached is None:
                    status = "Not run"
                else:
                    group = cached.branch_result.outcome(self.current_group_index)
                    status = group.status.value.replace("_", " ").title()
                    if group.status is MultiQFitStatus.SUCCESS:
                        fit = group.fit_result
            compared.append((candidate, fit, status))
        return tuple(compared)

    def _draw_comparison(self) -> None:
        compared = self._comparison_entries()
        focused = self.focused_candidate
        active = focused.candidate if focused is not None else None
        selected_count = len(self.checked_candidates)
        self.preview_title.setText(
            f"Group {self.current_group_index + 1} / {self._group_count()}"
        )
        self.preview_selection_label.setText(f"{selected_count} selected")
        self._draw_panels(compared, active_candidate=active)

    def _draw_candidate(self, candidate: CandidateFitResult | None) -> None:
        """Draw one supplied candidate for compatibility with focused plot tests."""

        self.preview_title.setText(
            "No candidate selected"
            if candidate is None
            else model_display_label(candidate.candidate)
        )
        self.preview_selection_label.clear()
        compared: tuple[_ComparisonEntry, ...] = (
            (
                (
                    candidate,
                    candidate.fit,
                    "Anchor ready"
                    if candidate.fit is not None
                    else candidate.error_message or "Unavailable",
                ),
            )
            if candidate is not None
            else ()
        )
        self._draw_panels(
            compared,
            active_candidate=candidate.candidate if candidate is not None else None,
        )

    def _draw_panels(
        self,
        compared: tuple[_ComparisonEntry, ...],
        *,
        active_candidate: StandardModelCandidate | None,
    ) -> None:
        self._drawing_comparison = True
        figure = self.preview_canvas.figure
        derived_by_candidate = (
            {
                candidate.candidate: derived
                for candidate, _fit, _status in compared
                if (derived := self._derived_result(candidate.candidate)) is not None
            }
            if self.fwhm_visible or self.eisf_visible
            else {}
        )
        source = self._q_drag_source
        if source is None or (
            not (self.fwhm_visible if source[1] == "fwhm" else self.eisf_visible)
            or source[0] not in derived_by_candidate
        ):
            self._finish_q_selection_drag()
        held_linthresh = (
            current_symlog_linthresh(self.spectrum_axes)
            if self._q_drag_start_group is not None
            else None
        )
        self.preview_canvas.gesture.forget_paint()
        self._q_hover_marker = None
        figure.clear()
        figure.set_layout_engine(None)
        figure.subplots_adjust(
            left=_COMPARISON_BASE_LEFT_MARGIN,
            right=0.985,
            bottom=0.08,
            top=0.94,
        )
        self.spectrum_axes = None
        self.residual_axes = None
        self.spectrum_axes_by_candidate.clear()
        self.residual_axes_by_candidate.clear()
        self.fwhm_axes_by_candidate.clear()
        self.eisf_axes_by_candidate.clear()
        self.fwhm_current_markers_by_candidate.clear()
        self.eisf_current_markers_by_candidate.clear()
        figure.set_facecolor(SCIENTIFIC_BACKGROUND)
        if not compared:
            self._comparison_columns = 1
            self._set_comparison_canvas_minimum(1, 1, derived_row_count=0)
            axes = figure.add_subplot(111)
            axes.set_facecolor(SCIENTIFIC_BACKGROUND)
            axes.text(
                0.5,
                0.5,
                "No candidate selected",
                transform=axes.transAxes,
                ha="center",
                va="center",
                wrap=True,
            )
            axes.set_axis_off()
            self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]
            self._drawing_comparison = False
            return

        columns = self._comparison_column_count(len(compared))
        self._comparison_columns = columns
        rows = (len(compared) + columns - 1) // columns
        self._set_comparison_canvas_minimum(
            columns,
            rows,
            derived_row_count=(
                int(self.fwhm_visible) + int(self.eisf_visible)
                if derived_by_candidate
                else 0
            ),
        )
        outer_grid = figure.add_gridspec(rows, columns, hspace=0.2, wspace=0.16)
        energy, intensity, uncertainty = self._measurement_for_group(
            self.current_group_index
        )
        retained = np.isfinite(energy) & np.isfinite(intensity)
        measured_points = (
            retained & (intensity > 0) if self.y_scale == "log" else retained
        )
        shared_linthresh: float | None = None
        if self.y_scale == "symlog":
            shared_linthresh = held_linthresh or symlog_linthresh(intensity)

        for index, (candidate, fit, status) in enumerate(compared):
            leftmost_column = index % columns == 0
            derived = derived_by_candidate.get(candidate.candidate)
            if derived is None:
                panel_grid = outer_grid[index // columns, index % columns].subgridspec(
                    2, 1, height_ratios=(4.0, 1.0), hspace=0.0
                )
                spectrum_slot = panel_grid[0]
                residual_slot = panel_grid[1]
                derived_slot = None
            else:
                derived_row_count = int(self.fwhm_visible) + int(self.eisf_visible)
                panel_grid = outer_grid[index // columns, index % columns].subgridspec(
                    2,
                    1,
                    height_ratios=(5.0, 1.55 * derived_row_count),
                    hspace=0.14,
                )
                upper_grid = panel_grid[0].subgridspec(
                    2,
                    1,
                    height_ratios=(4.0, 1.0),
                    hspace=0.0,
                )
                spectrum_slot = upper_grid[0]
                residual_slot = upper_grid[1]
                derived_slot = panel_grid[1]
            spectrum_axes = figure.add_subplot(spectrum_slot)
            residual_axes = figure.add_subplot(residual_slot, sharex=spectrum_axes)
            fwhm_axes: Axes | None = None
            eisf_axes: Axes | None = None
            if derived is not None and derived_slot is not None:
                if self.fwhm_visible and self.eisf_visible:
                    derived_grid = derived_slot.subgridspec(
                        2,
                        1,
                        height_ratios=(1.0, 1.25),
                        hspace=0.0,
                    )
                    fwhm_axes = figure.add_subplot(derived_grid[0])
                    eisf_axes = figure.add_subplot(derived_grid[1])
                elif self.fwhm_visible:
                    fwhm_axes = figure.add_subplot(derived_slot)
                elif self.eisf_visible:
                    eisf_axes = figure.add_subplot(derived_slot)
            is_active = candidate.candidate == active_candidate
            for axes in tuple(
                axes
                for axes in (spectrum_axes, residual_axes, fwhm_axes, eisf_axes)
                if axes is not None
            ):
                axes.set_facecolor(SCIENTIFIC_BACKGROUND)
                axes.tick_params(colors=SCIENTIFIC_MEASURED_COLOR)
                for spine in axes.spines.values():
                    spine.set_color(SCIENTIFIC_UNCERTAINTY_COLOR)
                    spine.set_linewidth(1.05 if is_active else 0.8)
            spectrum_axes.set_title(
                model_display_label(candidate.candidate),
                loc="left",
                color=(
                    SCIENTIFIC_FOCUS_COLOR if is_active else SCIENTIFIC_MEASURED_COLOR
                ),
                fontweight="bold" if is_active else "normal",
                fontsize=9.5,
            )
            if self.y_scale == "log":
                spectrum_axes.set_yscale("log", nonpositive="mask")
            elif self.y_scale == "symlog":
                assert shared_linthresh is not None
                spectrum_axes.set_yscale("symlog", linthresh=shared_linthresh)
            draw_measured_spectrum(
                spectrum_axes,
                energy[measured_points],
                intensity[measured_points],
                uncertainty[measured_points],
                label="Measured",
            )
            # Hiding nonpositive markers on Log must not crop the measured
            # energy support or candidate curves that reach its ends.
            if self.y_scale == "log":
                spectrum_axes.update_datalim(
                    np.column_stack((energy[retained], intensity[retained])),
                    updatey=False,
                )
            spectrum_axes.autoscale_view()
            spectrum_axes.set_autoscale_on(False)
            if fit is not None:
                fit_slots = fit_lorentzian_slots(fit)
                spectrum_axes.plot(
                    fit.evaluation.energy,
                    self._spectrum_display_values(fit.evaluation.total),
                    scalex=False,
                    scaley=False,
                    color=SCIENTIFIC_TOTAL_FIT_COLOR,
                    linewidth=plot_points(spectrum_axes, SCIENTIFIC_FIT_LINEWIDTH_PX),
                    label="Total fit",
                    zorder=SCIENTIFIC_FIT_ZORDER,
                )
                for curve in fit.evaluation.component_curves:
                    if curve.component.family is ComponentFamily.BACKGROUND:
                        continue
                    label, color = self._component_style(
                        candidate.candidate,
                        curve.component,
                        fit_slots=fit_slots,
                    )
                    spectrum_axes.plot(
                        fit.evaluation.energy,
                        self._spectrum_display_values(curve.values),
                        scalex=False,
                        scaley=False,
                        color=color,
                        linewidth=plot_points(
                            spectrum_axes, SCIENTIFIC_COMPONENT_LINEWIDTH_PX
                        ),
                        linestyle=SCIENTIFIC_COMPONENT_LINESTYLE,
                        alpha=SCIENTIFIC_COMPONENT_ALPHA,
                        label=label,
                        zorder=2,
                    )
                model = fit.fitted_model or fit.configuration
                if model.background is not BackgroundModel.NONE:
                    spectrum_axes.plot(
                        fit.evaluation.energy,
                        self._spectrum_display_values(fit.evaluation.background),
                        scalex=False,
                        scaley=False,
                        color=SCIENTIFIC_BACKGROUND_COLOR,
                        linewidth=plot_points(
                            spectrum_axes, SCIENTIFIC_COMPONENT_LINEWIDTH_PX
                        ),
                        linestyle=SCIENTIFIC_COMPONENT_LINESTYLE,
                        alpha=SCIENTIFIC_COMPONENT_ALPHA,
                        label="Background",
                        zorder=2,
                    )
            else:
                spectrum_axes.text(
                    0.5,
                    0.5,
                    status,
                    transform=spectrum_axes.transAxes,
                    ha="center",
                    va="center",
                    color="#676764",
                    fontsize=9,
                )
                residual_axes.text(
                    0.5,
                    0.5,
                    "No residual available",
                    transform=residual_axes.transAxes,
                    ha="center",
                    va="center",
                    color="#676764",
                    fontsize=8,
                )
            spectrum_axes.set_ylabel("Intensity" if leftmost_column else "")
            spectrum_axes.grid(True, color="#e8e8e8", linewidth=0.6)
            spectrum_axes.tick_params(
                axis="x",
                which="both",
                bottom=False,
                labelbottom=False,
            )
            if spectrum_axes.lines or spectrum_axes.containers:
                spectrum_axes.legend(loc="best", fontsize=7.0)
            if self.y_scale == "log" and not self._has_positive_spectrum_value(fit):
                spectrum_axes.text(
                    0.5,
                    0.5,
                    "No positive values available for Log Y display",
                    transform=spectrum_axes.transAxes,
                    ha="center",
                    va="center",
                    color="#676764",
                    fontsize=9,
                )
            draw_standardized_residual(residual_axes, fit)
            energy_unit = (
                fit.provenance.energy_unit
                if fit is not None
                else self.outcome.scientific_context.selection.dataset.spectra[
                    self.current_group_index
                ].energy_unit
            )
            residual_axes.set_xlabel(f"Energy ({format_unit(energy_unit)})")
            residual_axes.set_ylabel("Std. residual" if leftmost_column else "")
            self.spectrum_axes_by_candidate[candidate.candidate] = spectrum_axes
            self.residual_axes_by_candidate[candidate.candidate] = residual_axes
            if derived is not None:
                self._draw_derived_axes(
                    candidate.candidate,
                    derived,
                    fwhm_axes,
                    eisf_axes,
                    show_ylabels=leftmost_column,
                )

        self.spectrum_axes = (
            self.spectrum_axes_by_candidate.get(active_candidate)
            if active_candidate is not None
            else None
        ) or next(iter(self.spectrum_axes_by_candidate.values()), None)
        self.residual_axes = (
            self.residual_axes_by_candidate.get(active_candidate)
            if active_candidate is not None
            else None
        ) or next(iter(self.residual_axes_by_candidate.values()), None)
        if self._y_limits is None and self.spectrum_axes is not None:
            self._y_limits = spectrum_y_limits(
                self.spectrum_axes,
                energy[retained],
                intensity[retained],
                uncertainty[retained],
                (fit.evaluation for _, fit, _ in compared if fit is not None),
                x_limits=self._x_limits or self.spectrum_axes.get_xlim(),
            )
        self._apply_or_establish_shared_limits()
        self._apply_or_establish_derived_limits()
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]
        self._drawing_comparison = False

    def _derived_result(
        self,
        candidate: StandardModelCandidate,
    ) -> DerivedQENSResult | None:
        branch = self._executed_branches.get(candidate)
        if branch is None:
            return None
        cached = self._derived_results.get(candidate)
        if cached is not None and cached.source_branch is branch.branch_result:
            return cached
        q_bins = self.outcome.scientific_context.selection.dataset.q_bins
        if q_bins is None:
            raise RuntimeError("AutoFit derived comparison requires assigned Q bins")
        derived = derive_qens(branch.branch_result, q_bins)
        self._derived_results[candidate] = derived
        return derived

    def _draw_derived_axes(
        self,
        candidate: StandardModelCandidate,
        derived: DerivedQENSResult,
        fwhm_axes: Axes | None,
        eisf_axes: Axes | None,
        *,
        show_ylabels: bool = True,
    ) -> None:
        q_values = np.asarray(derived.q_bins.q_values, dtype=np.float64)
        display_order = np.argsort(q_values, kind="stable")
        display_q_values = q_values[display_order]
        styles = self._lorentzian_styles_by_candidate.get(candidate, {})
        if fwhm_axes is not None and not styles:
            fwhm_axes.text(
                0.5,
                0.5,
                "No Lorentzian FWHM available",
                transform=fwhm_axes.transAxes,
                ha="center",
                va="center",
                color="#676764",
                fontsize=8,
            )
        for identity, (label, color) in styles.items():
            if fwhm_axes is None:
                break
            values = np.full(q_values.shape, np.nan, dtype=np.float64)
            errors = np.full(q_values.shape, np.nan, dtype=np.float64)
            for point in derived.points:
                quantity = next(
                    (item for item in point.lorentzians if item.component == identity),
                    None,
                )
                if (
                    quantity is None
                    or quantity.validity is not DerivedValueStatus.AVAILABLE
                ):
                    continue
                values[point.group_index] = quantity.fwhm_mev
                if quantity.fwhm_standard_error_mev is not None:
                    errors[point.group_index] = quantity.fwhm_standard_error_mev
            display_values = values[display_order]
            display_errors = errors[display_order]
            fwhm_axes.plot(
                display_q_values,
                display_values,
                color=color,
                marker="o",
                markersize=3.0,
                linewidth=1.0,
                label=label,
            )
            uncertainty_available = np.isfinite(display_values) & np.isfinite(
                display_errors
            )
            if np.any(uncertainty_available):
                fwhm_axes.errorbar(
                    display_q_values[uncertainty_available],
                    display_values[uncertainty_available],
                    yerr=display_errors[uncertainty_available],
                    fmt="none",
                    ecolor=color,
                    elinewidth=0.75,
                    capsize=1.5,
                )

        if eisf_axes is not None:
            eisf_values = np.full(q_values.shape, np.nan, dtype=np.float64)
            eisf_errors = np.full(q_values.shape, np.nan, dtype=np.float64)
            for point in derived.points:
                eisf = point.eisf
                if (
                    eisf is None
                    or eisf.validity is not DerivedValueStatus.AVAILABLE
                    or eisf.value is None
                ):
                    continue
                eisf_values[point.group_index] = eisf.value
                if eisf.standard_error is not None:
                    eisf_errors[point.group_index] = eisf.standard_error
            display_eisf_values = eisf_values[display_order]
            display_eisf_errors = eisf_errors[display_order]
            eisf_axes.plot(
                display_q_values,
                display_eisf_values,
                color=SCIENTIFIC_ELASTIC_COLOR,
                marker="o",
                markersize=3.0,
                linewidth=1.0,
                label="EISF",
            )
            eisf_uncertainty_available = np.isfinite(display_eisf_values) & np.isfinite(
                display_eisf_errors
            )
            if np.any(eisf_uncertainty_available):
                eisf_axes.errorbar(
                    display_q_values[eisf_uncertainty_available],
                    display_eisf_values[eisf_uncertainty_available],
                    yerr=display_eisf_errors[eisf_uncertainty_available],
                    fmt="none",
                    ecolor=SCIENTIFIC_ELASTIC_COLOR,
                    elinewidth=0.75,
                    capsize=1.5,
                )

        if fwhm_axes is not None:
            self._establish_derived_q_extent(fwhm_axes, derived)
            self.fwhm_current_markers_by_candidate[candidate] = self._q_selection_box(
                fwhm_axes,
                derived.q_bins,
            )
            fwhm_axes.set_ylabel("FWHM (meV)" if show_ylabels else "")
            if self.fwhm_y_scale == "log":
                fwhm_axes.set_yscale("log", nonpositive="mask")
            else:
                fwhm_axes.set_yscale("linear")
            if eisf_axes is None:
                fwhm_axes.set_xlabel("Q (Å⁻¹)")
            else:
                fwhm_axes.tick_params(
                    axis="x",
                    which="both",
                    bottom=False,
                    labelbottom=False,
                )
            fwhm_axes.grid(True, color="#ededed", linewidth=0.5)
            if any(
                not str(line.get_label()).startswith("_") for line in fwhm_axes.lines
            ):
                fwhm_axes.legend(loc="best", fontsize=7.0)
            self.fwhm_axes_by_candidate[candidate] = fwhm_axes
        if eisf_axes is not None:
            self._establish_derived_q_extent(eisf_axes, derived)
            self.eisf_current_markers_by_candidate[candidate] = self._q_selection_box(
                eisf_axes,
                derived.q_bins,
            )
            eisf_axes.set_xlabel("Q (Å⁻¹)")
            eisf_axes.set_ylabel("EISF" if show_ylabels else "")
            eisf_axes.grid(True, color="#ededed", linewidth=0.5)
            self.eisf_axes_by_candidate[candidate] = eisf_axes

    @staticmethod
    def _establish_derived_q_extent(axes: Axes, derived: DerivedQENSResult) -> None:
        geometry = (
            derived.q_bins.edges
            if derived.q_bins.edges is not None
            else derived.q_bins.q_values
        )
        axes.update_datalim(
            np.column_stack((geometry, np.zeros_like(geometry))),
            updatex=True,
            updatey=False,
        )
        axes.autoscale_view(scalex=True, scaley=False)

    def _q_selection_box(self, axes: Axes, q_bins: QBins) -> Rectangle:
        cells = display_q_cell_bounds(q_bins, q_bins.q_values, narrow_single_q=True)
        left, right = cells[self.current_group_index]
        geometry_name = (
            "currentQBinSelection"
            if q_bins.edges is not None
            else "currentRepresentativeQSelection"
        )
        box = Rectangle(
            (left, 0.0),
            right - left,
            1.0,
            transform=axes.get_xaxis_transform(),
            fill=True,
            zorder=6,
            clip_on=True,
            label="_current_q_selection",
        )
        box.set_gid(geometry_name)
        self._style_q_selection(box, "drag" if self._q_drag_source else "default")
        axes.add_artist(box)  # Selection must not contribute to data limits.
        return box

    @staticmethod
    def _style_q_selection(marker: Rectangle, state: str) -> None:
        colors = Q_NAVIGATION_SELECTION
        fill_alpha, linewidth = {
            "default": (colors.default_fill_alpha, colors.default_linewidth),
            "hover": (colors.hover_fill_alpha, colors.hover_linewidth),
            "drag": (colors.drag_fill_alpha, colors.drag_linewidth),
        }[state]
        marker.set_facecolor(to_rgba(colors.fill, fill_alpha))
        marker.set_edgecolor(to_rgba(colors.outline, 0.95))
        marker.set_linewidth(linewidth)

    def _comparison_column_count(self, candidate_count: int) -> int:
        available_width = max(
            self.comparison_scroll_area.viewport().width(),
            _MIN_COMPARISON_PANEL_WIDTH,
        )
        width_columns = max(1, available_width // _MIN_COMPARISON_PANEL_WIDTH)
        return min(candidate_count, width_columns, _MAX_COMPARISON_COLUMNS)

    def _set_comparison_canvas_minimum(
        self,
        columns: int,
        rows: int,
        *,
        derived_row_count: int,
    ) -> None:
        if derived_row_count == 2:
            panel_height = _MIN_DOUBLE_DERIVED_COMPARISON_PANEL_HEIGHT
        elif derived_row_count == 1:
            panel_height = _MIN_SINGLE_DERIVED_COMPARISON_PANEL_HEIGHT
        else:
            panel_height = _MIN_COMPARISON_PANEL_HEIGHT
        self.preview_canvas.setMinimumSize(
            columns * _MIN_COMPARISON_PANEL_WIDTH,
            rows * panel_height,
        )

    @Slot()
    def _comparison_view_resized(self) -> None:
        if self._drawing_comparison:
            return
        candidate_count = len(self._comparison_entries())
        if not candidate_count:
            return
        columns = self._comparison_column_count(candidate_count)
        if columns == self._comparison_columns:
            return
        self._capture_view_state()
        self._draw_comparison()

    def _fit_comparison_left_margin(self, event: DrawEvent) -> None:
        """Keep rendered Y decorations in the figure at narrow panel widths."""

        figure = self.preview_canvas.figure
        if not figure.axes:
            return
        renderer = event.renderer
        leftmost_axes_x = min(axes.bbox.xmin for axes in figure.axes)
        decoration_x: list[float] = []
        for axes in figure.axes:
            if axes.get_ylabel():
                decoration_x.append(
                    float(axes.yaxis.label.get_window_extent(renderer).xmin)
                )
            for label in axes.get_yticklabels():
                if label.get_visible() and label.get_text():
                    decoration_x.append(float(label.get_window_extent(renderer).xmin))
            offset_label = axes.yaxis.get_offset_text()
            if offset_label.get_visible() and offset_label.get_text():
                decoration_x.append(
                    float(offset_label.get_window_extent(renderer).xmin)
                )
        if not decoration_x:
            return
        clearance = float(leftmost_axes_x - min(decoration_x))
        figure_width = float(figure.bbox.width)
        if figure_width <= 0.0:
            return
        target_left = max(
            _COMPARISON_BASE_LEFT_MARGIN,
            (clearance + self.preview_canvas.display_pixels(4)) / figure_width,
        )
        if abs(target_left - figure.subplotpars.left) * figure_width <= 1.0:
            return
        figure.subplots_adjust(left=target_left)
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _anchor_lorentzian_styles(
        self,
        candidate: CandidateFitResult,
    ) -> dict[ComponentIdentity, tuple[str, str]]:
        fit = candidate.fit
        if (
            not candidate.success
            or fit is None
            or not any(
                item is candidate
                for item in self.outcome.recommendation.candidate_results
            )
        ):
            return {}
        return {
            identity: (f"L{slot + 1}", series_color(slot))
            for identity, slot in fit_lorentzian_slots(fit).items()
        }

    def _component_style(
        self,
        candidate: StandardModelCandidate,
        identity: ComponentIdentity,
        *,
        fit_slots: dict[ComponentIdentity, int] | None = None,
    ) -> tuple[str, str]:
        if identity.family is ComponentFamily.ELASTIC:
            return "Elastic", SCIENTIFIC_ELASTIC_COLOR
        if identity.family is ComponentFamily.LORENTZIAN:
            if fit_slots is not None:
                slot = fit_slots[identity]
                return f"L{slot + 1}", series_color(slot)
            return self._lorentzian_styles_by_candidate.get(candidate, {}).get(
                identity,
                ("Lorentzian", SCIENTIFIC_LORENTZIAN_COLORS[0]),
            )
        return "Background", SCIENTIFIC_BACKGROUND_COLOR

    def _apply_or_establish_shared_limits(self) -> None:
        spectrum_axes = tuple(self.spectrum_axes_by_candidate.values())
        residual_axes = tuple(self.residual_axes_by_candidate.values())
        if not spectrum_axes:
            return
        if self._x_limits is None:
            x_limits = tuple(axes.get_xlim() for axes in spectrum_axes)
            self._x_limits = (
                min(float(limits[0]) for limits in x_limits),
                max(float(limits[1]) for limits in x_limits),
            )
        if self._y_limits is None:
            y_limits = tuple(axes.get_ylim() for axes in spectrum_axes)
            self._y_limits = (
                min(float(limits[0]) for limits in y_limits),
                max(float(limits[1]) for limits in y_limits),
            )
        for axes in spectrum_axes:
            axes.set_xlim(self._x_limits)
            if self.y_scale != "log" or min(self._y_limits) > 0.0:
                axes.set_ylim(self._y_limits)
        for axes in residual_axes:
            axes.set_xlim(self._x_limits)
        if self._residual_y_limits is None and residual_axes:
            residual_limits = tuple(axes.get_ylim() for axes in residual_axes)
            self._residual_y_limits = (
                min(float(limits[0]) for limits in residual_limits),
                max(float(limits[1]) for limits in residual_limits),
            )
        if self._residual_y_limits is not None:
            for axes in residual_axes:
                axes.set_ylim(self._residual_y_limits)

    def _apply_or_establish_derived_limits(self) -> None:
        fwhm_axes = tuple(self.fwhm_axes_by_candidate.values())
        eisf_axes = tuple(self.eisf_axes_by_candidate.values())
        all_axes = (*fwhm_axes, *eisf_axes)
        if not all_axes:
            return
        if self._derived_q_limits is None:
            q_limits = tuple(axes.get_xlim() for axes in all_axes)
            self._derived_q_limits = (
                min(float(limits[0]) for limits in q_limits),
                max(float(limits[1]) for limits in q_limits),
            )
        if self._fwhm_y_limits is None and fwhm_axes:
            y_limits = tuple(axes.get_ylim() for axes in fwhm_axes)
            self._fwhm_y_limits = (
                min(float(limits[0]) for limits in y_limits),
                max(float(limits[1]) for limits in y_limits),
            )
        if self._eisf_y_limits is None and eisf_axes:
            self._eisf_y_limits = (-0.1, 1.1)
        for axes in all_axes:
            axes.set_xlim(self._derived_q_limits)
        for axes in fwhm_axes:
            if self._fwhm_y_limits is not None and (
                self.fwhm_y_scale != "log" or min(self._fwhm_y_limits) > 0.0
            ):
                axes.set_ylim(self._fwhm_y_limits)
        if self._eisf_y_limits is not None:
            for axes in eisf_axes:
                axes.set_ylim(self._eisf_y_limits)

    def _measurement_for_group(
        self, group_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if group_index == self.outcome.group_index:
            return (
                self.outcome.measured_energy,
                self.outcome.measured_intensity,
                self.outcome.measured_uncertainty,
            )
        selection = self.outcome.scientific_context.selection
        spectrum = selection.dataset.spectra[group_index]
        retained = selection.retained_mask(group_index)
        return (
            spectrum.energy[retained],
            spectrum.intensity[retained],
            spectrum.uncertainty[retained],
        )

    def _group_count(self) -> int:
        return len(self.outcome.scientific_context.selection.dataset.spectra)

    def run_selected_across_q(self) -> bool:
        """Run only checked candidates without cached branches."""

        self._run_events.flush()
        if (
            self._finalized
            or self._running
            or self._project is None
            or self._draft is None
        ):
            return False
        pending = tuple(
            candidate.candidate
            for candidate in self.checked_candidates
            if candidate.candidate not in self._executed_branches
        )
        if not pending:
            return False
        self._running = True
        self.running_changed.emit()
        self._run_candidates = pending
        self._run_result = None
        self._run_error = None
        self._run_generation += 1
        self._active_run_generation = self._run_generation
        self._live_processed_groups.clear()
        self._cancel_event = Event()
        self.progress_label.show()
        self.progress_bar.show()
        self.cancel_button.setText("Cancel Run")
        self._sync_controls()

        thread = QThread()
        worker = _SelectedCandidatesWorker(
            self._project,
            self._draft,
            self.outcome,
            pending,
            self._cancel_event,
            self._run_generation,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._execution_progress)
        worker.completed.connect(self._execution_completed)
        worker.failed.connect(self._on_worker_failed)
        worker.completed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(
            self._execution_thread_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker_thread = thread
        self._worker = worker
        thread.start()
        return True

    def request_cancel(self) -> bool:
        """Request cooperative cancellation through the public core contract."""

        self._run_events.flush()
        if (
            not self._running
            or self._cancel_event is None
            or self._run_result is not None
            or self._run_error is not None
        ):
            return False
        self._save_after_run = False
        self._cancel_event.set()
        self.cancel_button.setText("Canceling…")
        self.cancel_button.setEnabled(False)
        return True

    @Slot(int, object)
    def _execution_progress(self, generation: int, event: object) -> None:
        if self._run_events.defer(partial(self._execution_progress, generation, event)):
            return
        if (
            generation != self._active_run_generation
            or not self._running
            or self._run_result is not None
            or self._run_error is not None
            or not isinstance(event, SelectedAutoFitProgressEvent)
            or event.candidate not in self._run_candidates
            or event.outcome.status is MultiQFitStatus.NOT_RUN
            or not 0 <= event.outcome.group_index < self._group_count()
        ):
            return
        self._live_processed_groups.setdefault(event.candidate, set()).add(
            event.outcome.group_index
        )
        self._update_calculated_groups()

    @Slot(object)
    def _execution_completed(self, result: object) -> None:
        if self._run_events.defer(partial(self._execution_completed, result)):
            return
        if not isinstance(result, SelectedAutoFitMultiQResult):
            self._run_error = WorkerFailure(
                "selected-candidate worker returned an unexpected result"
            )
            self._publish_terminal_status(f"Run failed: {self._run_error.message}")
            return
        self._run_result = result
        for branch in result.branches:
            self._executed_branches[branch.candidate] = branch
            self._derived_results.pop(branch.candidate, None)
        self._publish_terminal_status(
            "Run canceled. Finished candidates were kept."
            if result.status is MultiQExecutionStatus.CANCELLED
            else "Selected candidates are available across Q."
        )

    @Slot(object)
    def _on_worker_failed(self, failure: WorkerFailure) -> None:
        failure.show_report()
        self._execution_failed(failure)

    def _execution_failed(self, failure: WorkerFailure) -> None:
        if self._run_events.defer(partial(self._execution_failed, failure)):
            return
        self._run_error = failure
        self._publish_terminal_status(f"Run failed: {failure.message}")

    def _publish_terminal_status(self, message: str) -> None:
        self._live_processed_groups.clear()
        try:
            self._update_calculated_groups()
            self.selection_status_label.setText(message)
        except Exception:
            self._save_after_run = False
            raise

    def dispose_after_execution(self) -> None:
        if self._worker_thread is None:
            self.deleteLater()
        else:
            self._dispose_after_run = True

    @Slot()
    def _execution_thread_finished(self) -> None:
        # Physical lifetime does not wait for presentation replay.
        thread = self._worker_thread
        if thread is not None:
            thread.wait()
        self._worker = None
        self._worker_thread = None
        if self._dispose_after_run:
            self.deleteLater()
            return
        self._finish_execution_presentation()

    def _finish_execution_presentation(self) -> None:
        if self._run_events.defer(self._finish_execution_presentation):
            return
        self._running = False
        self.running_changed.emit()
        self._cancel_event = None
        self._active_run_generation = None
        self._live_processed_groups.clear()
        self.progress_bar.hide()
        self.cancel_button.setText("Cancel")
        self.cancel_button.setEnabled(True)
        save_after_run, self._save_after_run = self._save_after_run, False
        try:
            self._update_candidate_rows()
        finally:
            self._sync_controls()
        if self._run_error is not None:
            self.selection_status_label.setText(
                f"Run failed: {self._run_error.message}"
            )
        elif self._run_result is not None:
            self.selection_status_label.setText(
                "Run canceled. Finished candidates were kept."
                if self._run_result.status is MultiQExecutionStatus.CANCELLED
                else "Selected candidates are available across Q."
            )
        self._draw_comparison()
        if (
            save_after_run
            and self._run_error is None
            and self._run_result is not None
            and self._run_result.status is MultiQExecutionStatus.COMPLETED
        ):
            self._save_checked_branches()

    def _record_cancel_press(self) -> None:
        self._cancel_pressed_running = self._running

    def _cancel_or_reject(self) -> None:
        pressed_running, self._cancel_pressed_running = (
            self._cancel_pressed_running,
            None,
        )
        presented_running = (
            self._running if pressed_running is None else pressed_running
        )
        self._run_events.flush()
        if self._finalized:
            return
        if presented_running:
            self.request_cancel()
        else:
            self.reject()

    def _request_finalization(self) -> None:
        self._run_events.flush()
        if self._finalized:
            return
        if not self.primary_button.isEnabled():
            return
        checked = self.checked_candidates
        pending = tuple(
            item for item in checked if item.candidate not in self._executed_branches
        )
        if len(checked) == 1 and pending:
            self.finalization_requested.emit("apply", checked)
            return
        if pending:
            prompt = QMessageBox(self)
            prompt.setWindowTitle("Save AutoFit Results")
            prompt.setText(
                f"{len(pending)} selected candidates have not completed Fit to All Q"
            )
            run = prompt.addButton("Fit to All Q", QMessageBox.ButtonRole.AcceptRole)
            discard = prompt.addButton(
                "Discard them and Save", QMessageBox.ButtonRole.DestructiveRole
            )
            discard.setProperty("destructive", True)
            cancel = prompt.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            prompt.setDefaultButton(run)
            prompt.setEscapeButton(cancel)
            try:
                prompt.exec()
                clicked = prompt.clickedButton()
            finally:
                prompt.deleteLater()
            if clicked is run:
                self._save_after_run = True
                if not self.run_selected_across_q():
                    self._save_after_run = False
                return
            if clicked is not discard:
                return
        self._save_checked_branches()

    def _save_checked_branches(self) -> None:
        # Only exact evaluation evidence owns a branch, never a display label.
        branches = tuple(
            branch
            for candidate in self.checked_candidates
            if (branch := self._executed_branches.get(candidate.candidate)) is not None
            and branch.anchor_evidence is candidate
        )
        if not branches:
            self.selection_status_label.setText(
                "No selected candidates remain to save."
            )
            return
        self.finalization_requested.emit("save", branches)

    def _capture_view_state(self) -> None:
        if self.spectrum_axes is not None:
            x_limits = self.spectrum_axes.get_xlim()
            y_limits = self.spectrum_axes.get_ylim()
            self._x_limits = (float(x_limits[0]), float(x_limits[1]))
            self._y_limits = (float(y_limits[0]), float(y_limits[1]))
        residual_axes = next(iter(self.residual_axes_by_candidate.values()), None)
        if residual_axes is not None:
            residual_y_limits = residual_axes.get_ylim()
            self._residual_y_limits = (
                float(residual_y_limits[0]),
                float(residual_y_limits[1]),
            )
        fwhm_axes = next(iter(self.fwhm_axes_by_candidate.values()), None)
        eisf_axes = next(iter(self.eisf_axes_by_candidate.values()), None)
        if fwhm_axes is not None:
            q_limits = fwhm_axes.get_xlim()
            y_limits = fwhm_axes.get_ylim()
            self._derived_q_limits = (float(q_limits[0]), float(q_limits[1]))
            self._fwhm_y_limits = (float(y_limits[0]), float(y_limits[1]))
        if eisf_axes is not None:
            y_limits = eisf_axes.get_ylim()
            self._eisf_y_limits = (float(y_limits[0]), float(y_limits[1]))

    def _on_scroll(self, event: MouseEvent) -> None:
        if self.preview_canvas.gesture.active or event.x is None or event.y is None:
            return
        touched = event.inaxes
        spectrum_axes = tuple(self.spectrum_axes_by_candidate.values())
        residual_axes = tuple(self.residual_axes_by_candidate.values())
        fwhm_axes = tuple(self.fwhm_axes_by_candidate.values())
        eisf_axes = tuple(self.eisf_axes_by_candidate.values())
        if touched not in (*spectrum_axes, *residual_axes, *fwhm_axes, *eisf_axes):
            self._scroll_comparison_area(event)
            return
        assert touched is not None
        x_cursor, y_cursor = touched.transData.inverted().transform((event.x, event.y))
        scale = 0.8 if event.button == "up" else 1.25
        if touched in (*spectrum_axes, *residual_axes):
            current_x_limits = self._x_limits or touched.get_xlim()
            self._x_limits = zoom_limits(current_x_limits, float(x_cursor), scale)
        else:
            current_x_limits = self._derived_q_limits or touched.get_xlim()
            self._derived_q_limits = zoom_limits(
                current_x_limits,
                float(x_cursor),
                scale,
            )
        if touched in spectrum_axes:
            current_y_limits = self._y_limits or touched.get_ylim()
            self._y_limits = zoom_limits(current_y_limits, float(y_cursor), scale)
        elif touched in residual_axes:
            current_y_limits = self._residual_y_limits or touched.get_ylim()
            self._residual_y_limits = zoom_limits(
                current_y_limits,
                float(y_cursor),
                scale,
            )
        elif touched in fwhm_axes:
            current_y_limits = self._fwhm_y_limits or touched.get_ylim()
            self._fwhm_y_limits = zoom_limits(
                current_y_limits,
                float(y_cursor),
                scale,
            )
        elif touched in eisf_axes:
            current_y_limits = self._eisf_y_limits or touched.get_ylim()
            self._eisf_y_limits = zoom_limits(
                current_y_limits,
                float(y_cursor),
                scale,
            )
        self._apply_or_establish_shared_limits()
        self._apply_or_establish_derived_limits()
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _scroll_comparison_area(self, event: MouseEvent) -> None:
        if self.preview_canvas.pointer_capture_active:
            return
        gui_event = getattr(event, "guiEvent", None)
        if not isinstance(gui_event, QWheelEvent):
            return
        pixel_delta = gui_event.pixelDelta().y()
        scrollbar = self.comparison_scroll_area.verticalScrollBar()
        if pixel_delta:
            scroll_delta = pixel_delta
        else:
            angle_delta = gui_event.angleDelta().y()
            if not angle_delta:
                return
            scroll_delta = round(
                angle_delta
                / 120.0
                * QApplication.wheelScrollLines()
                * scrollbar.singleStep()
            )
        scrollbar.setValue(scrollbar.value() - scroll_delta)
        gui_event.accept()

    def _on_button_press(self, event: MouseEvent) -> None:
        gesture = self.preview_canvas.gesture
        with gesture.cleanup_on_error():
            if gesture.allows_press(event):
                self._handle_button_press(event)

    def _handle_button_press(self, event: MouseEvent) -> None:
        touched = event.inaxes
        draggable_axes = (
            *self.spectrum_axes_by_candidate.values(),
            *self.residual_axes_by_candidate.values(),
            *self.fwhm_axes_by_candidate.values(),
            *self.eisf_axes_by_candidate.values(),
        )
        if touched is None or touched not in draggable_axes:
            return
        if getattr(event, "dblclick", False):
            if touched in self.eisf_axes_by_candidate.values():
                self._autoscale_eisf_y()
            else:
                self.reset_view()
            return
        selector = self._q_selector_at(event)
        if selector is not None:
            if not self.preview_canvas.gesture.arm(
                touched, self._cancel_q_selection_drag, policy="self-redrawing"
            ):
                return
            self._capture_view_state()
            self._q_drag_source = selector
            self._q_drag_start_group = self.current_group_index
            self._q_drag_press_x = float(event.x)
            self._q_hover_marker = None
            self._style_all_q_selections("drag")
            self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]
            return
        if event.xdata is None or event.ydata is None:
            return
        display_point = self._event_display_point(event, touched)
        if display_point is None:
            return
        start = (float(event.xdata), float(event.ydata))
        if not self.preview_canvas.gesture.arm(touched, self._clear_zoom):
            return
        self._zoom_start = start
        self._zoom_start_display = display_point
        self._zoom_axes = touched
        self._zoom_rectangle = Rectangle(
            start,
            0.0,
            0.0,
            facecolor=SCIENTIFIC_RESIDUAL_COLOR,
            edgecolor=SCIENTIFIC_FOCUS_COLOR,
            alpha=0.16,
            linewidth=1.0,
            zorder=7,
        )
        touched.add_artist(self._zoom_rectangle)
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _autoscale_eisf_y(self) -> None:
        """Reveal all plotted EISF values and uncertainty extents, leaving Q fixed."""

        limits: list[tuple[float, float]] = []
        for axes in self.eisf_axes_by_candidate.values():
            if not np.all(np.isfinite(axes.dataLim.intervaly)):
                continue
            axes.autoscale(enable=True, axis="y")
            axes.autoscale_view(scalex=False, scaley=True)
            lower, upper = axes.get_ylim()
            limits.append((float(lower), float(upper)))
        if not limits:
            return
        self._eisf_y_limits = (
            min(lower for lower, _upper in limits),
            max(upper for _lower, upper in limits),
        )
        self._apply_or_establish_derived_limits()
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _q_selector_at(
        self, event: MouseEvent
    ) -> tuple[StandardModelCandidate, str] | None:
        event_x = getattr(event, "x", None)
        event_y = getattr(event, "y", None)
        if event_x is None or event_y is None:
            return None
        touched = getattr(event, "inaxes", None)
        for plot, axes_by_candidate, markers in (
            (
                "fwhm",
                self.fwhm_axes_by_candidate,
                self.fwhm_current_markers_by_candidate,
            ),
            (
                "eisf",
                self.eisf_axes_by_candidate,
                self.eisf_current_markers_by_candidate,
            ),
        ):
            for candidate, axes in axes_by_candidate.items():
                marker = markers[candidate]
                if axes is touched and marker.contains_point((event_x, event_y)):
                    return candidate, plot
        return None

    def _style_all_q_selections(self, state: str) -> None:
        for marker in (
            *self.fwhm_current_markers_by_candidate.values(),
            *self.eisf_current_markers_by_candidate.values(),
        ):
            self._style_q_selection(marker, state)

    def _update_q_selection_hover(self, event: MouseEvent) -> None:
        selector = self._q_selector_at(event)
        hovered: Rectangle | None = None
        if selector is not None:
            candidate, plot = selector
            markers = (
                self.fwhm_current_markers_by_candidate
                if plot == "fwhm"
                else self.eisf_current_markers_by_candidate
            )
            hovered = markers[candidate]
        if hovered is self._q_hover_marker:
            return
        if self._q_hover_marker is not None and self._q_hover_marker.axes is not None:
            self._style_q_selection(self._q_hover_marker, "default")
        self._q_hover_marker = hovered
        if hovered is not None:
            self._style_q_selection(hovered, "hover")
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    @staticmethod
    def _group_at_q_coordinate(q_bins: QBins, q_coordinate: float) -> int:
        if q_bins.edges is not None:
            group = int(np.searchsorted(q_bins.edges, q_coordinate, side="right")) - 1
        else:
            group = int(np.argmin(np.abs(q_bins.q_values - q_coordinate)))
        return max(0, min(group, q_bins.q_values.size - 1))

    def _move_q_selection(self, event: MouseEvent) -> None:
        source = self._q_drag_source
        axes = self._q_drag_axes()
        event_x = getattr(event, "x", None)
        if (
            source is None
            or axes is None
            or not self.preview_canvas.gesture.is_painted(axes)
            or event_x is None
            or event_x == self._q_drag_press_x
        ):
            return
        self._q_drag_press_x = None
        candidate, _plot = source
        derived = self._derived_result(candidate)
        if derived is None:
            return
        display_x = float(np.clip(event_x, axes.bbox.xmin, axes.bbox.xmax))
        display_y = float(axes.bbox.ymin + axes.bbox.height / 2.0)
        q_coordinate = float(
            axes.get_xaxis_transform().inverted().transform((display_x, display_y))[0]
        )
        group = self._group_at_q_coordinate(derived.q_bins, q_coordinate)
        self._set_current_group(group, from_scrub=True)

    def _q_drag_axes(self) -> Axes | None:
        if self._q_drag_source is None:
            return None
        candidate, plot = self._q_drag_source
        return (
            self.fwhm_axes_by_candidate
            if plot == "fwhm"
            else self.eisf_axes_by_candidate
        ).get(candidate)

    def _finish_q_selection_drag(self) -> None:
        """Accept the projected Group and settle the shared spectrum view."""

        start, self._q_drag_start_group = self._q_drag_start_group, None
        self.preview_canvas.gesture.finish()
        if start is not None and start != self.current_group_index:
            self._y_limits = None
            if not self._drawing_comparison:
                self._draw_comparison()

    def _cancel_q_selection_drag(self) -> None:
        start, self._q_drag_start_group = self._q_drag_start_group, None
        self._q_drag_source = None
        self._q_drag_press_x = None
        if start is not None and self._set_current_group(start, from_scrub=True):
            return
        self._style_all_q_selections("default")
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        gesture = self.preview_canvas.gesture
        with gesture.cleanup_on_error():
            if gesture.active:
                axes = self._q_drag_axes() or self._zoom_axes
                if axes is None or (
                    self._q_drag_source is None
                    and (self._zoom_start is None or self._zoom_rectangle is None)
                ):
                    self._finish_q_selection_drag()
                    return
                if not gesture.motion_ready(event, axes):
                    return
            self._handle_mouse_motion(event)

    def _handle_mouse_motion(self, event: MouseEvent) -> None:
        if self._q_drag_source is not None:
            self._move_q_selection(event)
            return
        self._update_q_selection_hover(event)
        axes = self._zoom_axes
        if self._zoom_start is None or self._zoom_rectangle is None or axes is None:
            return
        display_point = self._event_display_point(event, axes)
        if display_point is None:
            return
        start_x, start_y = self._zoom_start
        (end_x, end_y), _clamped_display = clamped_axes_data_point(
            axes,
            display_point,
        )
        self._zoom_rectangle.set_bounds(
            min(start_x, end_x),
            min(start_y, end_y),
            abs(end_x - start_x),
            abs(end_y - start_y),
        )
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _on_button_release(self, event: MouseEvent) -> None:
        gesture = self.preview_canvas.gesture
        with gesture.cleanup_on_error():
            if gesture.owns_release(event):
                self._handle_button_release(event)

    def _handle_button_release(self, event: MouseEvent) -> None:
        if self._q_drag_source is not None:
            self._move_q_selection(event)
            self._finish_q_selection_drag()
            return
        start = self._zoom_start
        start_display = self._zoom_start_display
        zoom_axes = self._zoom_axes
        if start is None or start_display is None or zoom_axes is None:
            self.preview_canvas.gesture.finish()
            return
        display_point = self._event_display_point(event, zoom_axes)
        if display_point is None:
            self.preview_canvas.gesture.finish()
            return
        end, end_display = clamped_axes_data_point(zoom_axes, display_point)
        self.preview_canvas.gesture.finish()
        if end_display is None or max(
            abs(end_display[0] - start_display[0]),
            abs(end_display[1] - start_display[1]),
        ) < self.preview_canvas.display_pixels(_ZOOM_DRAG_THRESHOLD_PX):
            self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]
            return
        x_limits = (min(start[0], end[0]), max(start[0], end[0]))
        y_limits = (min(start[1], end[1]), max(start[1], end[1]))
        if x_limits[0] == x_limits[1] or y_limits[0] == y_limits[1]:
            self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]
            return
        if zoom_axes in self.spectrum_axes_by_candidate.values():
            self._x_limits = x_limits
            self._y_limits = y_limits
        elif zoom_axes in self.residual_axes_by_candidate.values():
            self._x_limits = x_limits
            self._residual_y_limits = y_limits
        elif zoom_axes in self.fwhm_axes_by_candidate.values():
            self._derived_q_limits = x_limits
            self._fwhm_y_limits = y_limits
        elif zoom_axes in self.eisf_axes_by_candidate.values():
            self._derived_q_limits = x_limits
            self._eisf_y_limits = y_limits
        self._apply_or_establish_shared_limits()
        self._apply_or_establish_derived_limits()
        self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _event_display_point(
        self,
        event: MouseEvent,
        axes: Axes,
    ) -> tuple[float, float] | None:
        event_x = getattr(event, "x", None)
        event_y = getattr(event, "y", None)
        if event_x is not None and event_y is not None:
            return float(event_x), float(event_y)
        if event.xdata is None or event.ydata is None:
            return None
        point = axes.transData.transform((event.xdata, event.ydata))
        return float(point[0]), float(point[1])

    def _clear_zoom(self) -> None:
        rectangle = self._zoom_rectangle
        self._zoom_rectangle = None
        self._zoom_start = None
        self._zoom_start_display = None
        self._zoom_axes = None
        if rectangle is not None and rectangle.axes is not None:
            rectangle.remove()
            self.preview_canvas.draw_idle()  # type: ignore[no-untyped-call]

    def _spectrum_display_values(self, values: np.ndarray) -> np.ndarray:
        return log_display_values(values) if self.y_scale == "log" else values

    def _has_positive_spectrum_value(
        self,
        fit: FitResult | None,
    ) -> bool:
        _energy, intensity, _uncertainty = self._measurement_for_group(
            self.current_group_index
        )
        arrays = [intensity]
        if fit is not None:
            arrays.append(fit.evaluation.total)
            arrays.extend(curve.values for curve in fit.evaluation.component_curves)
        return any(np.any(np.isfinite(values) & (values > 0.0)) for values in arrays)
