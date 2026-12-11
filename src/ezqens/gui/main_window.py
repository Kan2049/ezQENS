"""Native main-window shell for ezQENS."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PureWindowsPath
from threading import Event
from uuid import uuid4

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QObject,
    QRect,
    QSettings,
    QSignalBlocker,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from ezqens import __version__
from ezqens.batch import (
    MultiQFitOutcome,
    MultiQFitStatus,
)
from ezqens.domain import (
    DiagnosticSeverity,
    ImportDiagnostic,
    ImportValidationError,
    QBins,
    ReducedDataset,
    SpectrumRole,
)
from ezqens.fitting import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    BackgroundModel,
    CandidateFitResult,
    ComponentIdentity,
    FitResult,
    FittingError,
    ManualModelPreview,
    ParameterFamily,
    ParameterMetadata,
    ParameterReference,
    manual_parameter_metadata,
)
from ezqens.gui import masking
from ezqens.gui.auto_fit import AutoFitCandidateDialog, ResultNamesDialog
from ezqens.gui.dataset_view import FitDisplayStatus, ReducedDatasetView
from ezqens.gui.dialogs import (
    DialogChoice,
    RunEventQueue,
    busy_feedback,
    choose_dialog,
    choose_resolution,
    choose_save_path,
    confirm_dialog,
    show_message_dialog,
)
from ezqens.gui.display_format import dataset_units_are_unknown, format_number
from ezqens.gui.export_gui import (
    ExportDialog,
    ExportFile,
    ExportTarget,
    ResultItem,
    choose_destinations,
    confirm_measured_only,
    export_filename_part,
    plan_files,
    save_figure,
    write_exports,
)
from ezqens.gui.icons import (
    IconName,
    apply_disclosure_icon,
    icon_tool_button,
    load_icon,
)
from ezqens.gui.manual_fit import (
    ManualFitEditor,
    ManualFitLifecycle,
    TieSlots,
    add_inspector_disclosure,
    add_inspector_section,
    allocate_tie_slots,
)
from ezqens.gui.manual_fit_all_q import (
    FitAllQTransferDialog,
    FitAllQWorker,
    TransferDefaultsStore,
)
from ezqens.gui.masking import MaskTaskDraft
from ezqens.gui.path_display import display_file_error, display_path
from ezqens.gui.project_menu import (
    WELCOME_LEVEL_GAP,
    WelcomeEntry,
    WelcomePane,
    WelcomeRecentList,
)
from ezqens.gui.q_dependence import ParameterViewer
from ezqens.gui.q_editor import QAssignmentDraft
from ezqens.gui.q_rebin import QRebinDialog, QRebinPreview
from ezqens.gui.result_presentation import (
    lorentzian_slots,
    model_display_label,
    saved_result_has_changes,
)
from ezqens.gui.theme import (
    DEFAULT_LAYOUT_TOKENS,
    Appearance,
    application_appearance_controller,
    indicator_tokens_for,
    tokens_for,
)
from ezqens.gui.unexpected_error import WorkerFailure
from ezqens.gui.units_editor import SourceUnitsDialog
from ezqens.gui.workspace import (
    DatasetState,
    ProjectState,
    QMethodState,
    WorkspaceSidebar,
)
from ezqens.io import parse_dave_q_bins
from ezqens.io.importers import import_reduced_data
from ezqens.preprocessing import BoundarySide, FittingSelection
from ezqens.workflow import (
    PROJECT_SUFFIX,
    AutoFitCandidateBranchResult,
    DocumentDataset,
    DocumentFitting,
    DocumentPreservedSource,
    DocumentQMethod,
    FittingWorkspaceState,
    ManualComponentKind,
    ManualFitContext,
    ManualFitDraft,
    ManualFitExecutionOutcome,
    ManualMultiQFitExecutionOutcome,
    ManualParameterEdit,
    MultiQConstraintTransferPolicy,
    PendingManualInteraction,
    ProjectDataset,
    ProjectDocument,
    ProjectFileError,
    ResultDisplayStatus,
    ResultSnapshot,
    ResultWorkingCopy,
    SavedFitResult,
    SingleQAutoFitOutcome,
    TransferConflict,
    WorkflowDiagnostic,
    WorkflowDiagnosticCode,
    WorkflowError,
    WorkflowProject,
    active_manual_draft,
    active_transferable_constraints,
    add_project_dataset,
    adopt_selected_auto_fit_branch,
    adopt_single_q_auto_fit_candidate,
    append_saved_result,
    applied_resolution,
    apply_resolution,
    begin_component_interaction,
    commit_fitting_selection,
    complete_background_interaction,
    complete_elastic_interaction,
    complete_lorentzian_interaction,
    create_parameter_tie,
    create_project,
    derive_result_in_context,
    draft_edit_items,
    export_data,
    export_parameters,
    fit_evidence_is_current,
    fresh_analysis,
    join_center_group,
    join_parameter_tie,
    load_saved_result,
    manual_workflow_readiness,
    materialize_manual_setup,
    measured_point_correspondence_exactly_unchanged,
    open_manual_fit_draft,
    open_project,
    preflight_apply_resolution,
    preview_fit_all_q_transfer_conflicts,
    preview_manual_fit,
    preview_pending_background_interaction,
    preview_pending_elastic_interaction,
    preview_pending_lorentzian_interaction,
    remove_manual_component,
    remove_project_dataset,
    remove_saved_result,
    rename_saved_result,
    replace_current_q_result,
    replace_project_dataset,
    resolve_manual_fit_context,
    result_q_display_status,
    revert_saved_result,
    run_and_adopt_manual_fit,
    run_single_q_auto_fit,
    save_current_result,
    save_current_result_as,
    save_project,
    set_best_saved_result,
    set_current_result,
    swap_current_lorentzian_positions,
    unsaved_result_items,
    untie_center_group_parameter,
    untie_parameter,
    update_manual_parameter,
    update_working_draft,
)

WORKSPACE_PREFERRED_WIDTH = 260
INSPECTOR_PREFERRED_WIDTH = 420
INSPECTOR_BASE_MINIMUM_WIDTH = 220
SUPPORTED_REDUCED_DATA_SUFFIXES = frozenset({".csv", ".dat", ".grp", ".txt"})


@dataclass(frozen=True)
class ImportBatchFailure:
    """One file skipped during a GUI import operation."""

    path: Path
    detail: str


@dataclass(frozen=True)
class ImportBatchResult:
    """The compact outcome of importing one or more reduced-data files."""

    imported: tuple[DatasetState, ...]
    failures: tuple[ImportBatchFailure, ...]
    q_methods: tuple[QMethodState, ...] = ()

    @property
    def summary(self) -> str:
        """Return a small user-facing result summary."""

        if not self.q_methods:
            return f"{len(self.imported)} imported · {len(self.failures)} skipped"
        return (
            f"{len(self.imported)} data · {len(self.q_methods)} Q Methods · "
            f"{len(self.failures)} skipped"
        )


@dataclass(eq=False, slots=True)
class ManualFitExecutionState:
    """Transient run diagnostics and overlay visibility, never Result truth."""

    session: ManualFitSession
    group_index: int
    running: bool = False
    overlay_hidden: bool = False
    diagnostics: tuple[WorkflowDiagnostic, ...] = ()

    @property
    def fit_result(self) -> FitResult | None:
        current = self.session.result_workspace.current_result
        if current is None or self.overlay_hidden or self.running:
            return None
        point = current.point(self.group_index)
        model = self.session.draft.setup(self.group_index).model
        fitted_state = point.working_state
        # Match visible component sections only, not scientific validity. This
        # also keeps structural-overlay dismissal on a cached entry's reload.
        if model is None or fitted_state is None:
            return None
        if (
            (model.elastic_area is None) != (fitted_state.elastic_area is None)
            or model.background is not fitted_state.background
            or {item.identity for item in model.lorentzians}
            != {item.identity for item in fitted_state.lorentzians}
        ):
            return None
        return point.fit_result

    @property
    def lifecycle(self) -> ManualFitLifecycle:
        if self.running:
            return ManualFitLifecycle.FITTING
        status = self.session.display_status(self.group_index)
        if status is ResultDisplayStatus.FITTED_CURRENT:
            return ManualFitLifecycle.CURRENT
        if status is ResultDisplayStatus.NEEDS_FIT:
            return ManualFitLifecycle.NEEDS_FIT
        return ManualFitLifecycle.READY


class ManualFitSession:
    """Project the active workflow working copy into the Manual editor."""

    def __init__(
        self,
        owner: tuple[ProjectState, str],
        draft: ManualFitDraft,
        group_index: int,
        *,
        opened_for_editing: bool = False,
    ) -> None:
        self.owner = owner
        self._template = draft
        self.group_index = group_index
        self.result_workspace = FittingWorkspaceState()
        self.execution_by_group: dict[int, ManualFitExecutionState] = {}
        self.tie_slots: TieSlots = {}
        self.context_for: Callable[[int], ManualFitContext | None] = lambda _index: None
        self.draft_available = True
        self.editor_expanded = True
        self.result_expanded = False
        if any(setup.model is not None for setup in draft.setups):
            self.result_workspace = update_working_draft(self.result_workspace, draft)
        self._initial_contents = (
            (draft, self.result_workspace) if opened_for_editing else None
        )

    @property
    def is_pristine(self) -> bool:
        initial = self._initial_contents
        return (
            initial is not None
            and self.draft_available
            and self.result_workspace is initial[1]
            and self.draft is initial[0]
        )

    @property
    def draft(self) -> ManualFitDraft:
        if self.draft_available:
            self._template = active_manual_draft(self.result_workspace, self._template)
        return self._template

    @draft.setter
    def draft(self, draft: ManualFitDraft) -> None:
        self.result_workspace = update_working_draft(self.result_workspace, draft)
        self._template = draft

    def refresh_tie_slots(self) -> TieSlots:
        ids: dict[str | None, None] = {}
        had_legacy_slot = None in self.tie_slots
        for setup in self.draft.setups:
            model = setup.model
            if model is not None:
                ids.update(dict.fromkeys(tie.group_id for tie in model.parameter_ties))
                ids.update(dict.fromkeys(tie.group_id for tie in model.center_groups))
                if (
                    had_legacy_slot
                    and None not in ids
                    and model.energy_shift is not None
                    and any(
                        tie.identity.group_id is None
                        for tie in active_transferable_constraints(model).ties
                    )
                ):
                    ids[None] = None
        slots = {key: value for key, value in self.tie_slots.items() if key in ids}
        allocate_tie_slots(slots, ids)
        self.tie_slots = slots
        return slots

    def display_status(self, group_index: int) -> ResultDisplayStatus:
        return result_q_display_status(
            self.result_workspace,
            self.draft,
            group_index,
            self.context_for(group_index),
        )

    def resume(self, template: ManualFitDraft) -> None:
        """Re-open editing after a consent-gated role/topology retirement."""
        self.result_workspace, self._template = fresh_analysis(
            self.result_workspace, template, discard_untitled=True
        )
        self.draft_available = True

    def execution_state(
        self,
        group_index: int | None = None,
    ) -> ManualFitExecutionState:
        """Return the retained execution state for one validated draft Group."""

        target = self.group_index if group_index is None else group_index
        self.draft.setup(target)
        return self.execution_by_group.setdefault(
            target, ManualFitExecutionState(self, target)
        )

    @property
    def lifecycle(self) -> ManualFitLifecycle:
        return self.execution_state().lifecycle

    @lifecycle.setter
    def lifecycle(self, lifecycle: ManualFitLifecycle) -> None:
        self.execution_state().running = lifecycle is ManualFitLifecycle.FITTING

    @property
    def fit_result(self) -> FitResult | None:
        return self.execution_state().fit_result

    @property
    def execution_diagnostics(self) -> tuple[WorkflowDiagnostic, ...]:
        return self.execution_state().diagnostics

    @execution_diagnostics.setter
    def execution_diagnostics(
        self,
        diagnostics: tuple[WorkflowDiagnostic, ...],
    ) -> None:
        self.execution_state().diagnostics = diagnostics


@dataclass(frozen=True, slots=True)
class FitAllQRunContext:
    """Immutable application identity captured for one worker generation."""

    generation: int
    session: ManualFitSession
    owner: tuple[ProjectState, str]
    draft: ManualFitDraft
    anchor_group: int
    anchor_fit: FitResult
    dataset: ReducedDataset
    selection: FittingSelection | None


@dataclass(frozen=True)
class _ProjectContents:
    """References to the same committed inputs used for Save and comparison."""

    name: str
    workflow: WorkflowProject
    datasets: tuple[DatasetState, ...]
    q_methods: tuple[QMethodState, ...]
    fittings: tuple[tuple[str, ManualFitDraft, FittingWorkspaceState, bool], ...]
    preserved_sources: tuple[tuple[str, ReducedDataset], ...]

    def document(self) -> ProjectDocument:
        return ProjectDocument(
            self.name,
            self.workflow,
            tuple(
                DocumentDataset(
                    row.workflow_dataset_id,
                    row.name,
                    row.source_order,
                    None if row.source_path is None else str(row.source_path),
                    row.auto_mask,
                )
                for row in self.datasets
            ),
            tuple(DocumentQMethod(row.name, row.q_bins) for row in self.q_methods),
            tuple(DocumentFitting(*row) for row in self.fittings),
            tuple(DocumentPreservedSource(*row) for row in self.preserved_sources),
        )

    def key(self) -> tuple[object, ...]:
        # Keeping the saved contents alive prevents reuse of these identities.
        fittings = []
        for dataset_id, _draft, workspace, retired in self.fittings:
            untitled = workspace.untitled
            untitled_content = (
                (id(untitled.snapshot), untitled.draft_states)
                if untitled is not None
                and (untitled.has_result or untitled.has_draft_edits)
                else None
            )
            if (
                retired
                or workspace.saved_results
                or untitled_content is not None
                or workspace.saved_methods
                or workspace.working_method is not None
            ):
                fittings.append(
                    (
                        dataset_id,
                        retired,
                        tuple(
                            (
                                entry.name,
                                entry.best,
                                id(entry.snapshot),
                                entry.draft_states,
                                (
                                    id(entry.working_copy.snapshot),
                                    entry.working_copy.draft_states,
                                )
                                if saved_result_has_changes(entry)
                                else None,
                            )
                            for entry in workspace.saved_results
                        ),
                        untitled_content,
                        id(workspace.working_method),
                        tuple(id(method) for method in workspace.saved_methods),
                    )
                )
        return (
            self.name,
            id(self.workflow),
            tuple(
                (
                    row.workflow_dataset_id,
                    row.name,
                    row.source_order,
                    row.source_path,
                    id(row.auto_mask),
                )
                for row in self.datasets
            ),
            tuple((row.name, id(row.q_bins)) for row in self.q_methods),
            tuple(fittings),
            tuple(
                (dataset_id, id(dataset))
                for dataset_id, dataset in self.preserved_sources
            ),
        )


@dataclass(slots=True)
class SampleViewSession:
    """Presentation-only scientific-view state retained for one Sample."""

    group_index: int = 0
    y_scale: str = "linear"
    heatmap_scale: str = "linear"


@dataclass(frozen=True, eq=False)
class _FigureView:
    """Display identity to recheck after the file picker's nested event loop."""

    role: str
    project: ProjectState
    dataset_id: str
    stem: str
    group: int | None
    figure: Figure
    result_entry: SavedFitResult | ResultWorkingCopy | None
    viewer: ParameterViewer | None
    viewer_result: object | None

    def matches(self, other: _FigureView | None) -> bool:
        return (
            other is not None
            and self.role == other.role
            and self.project is other.project
            and self.dataset_id == other.dataset_id
            and self.stem == other.stem
            and self.group == other.group
            and self.figure is other.figure
            and self.result_entry is other.result_entry
            and self.viewer is other.viewer
            and self.viewer_result is other.viewer_result
        )


def _changed_fitting_selection_groups(
    before: FittingSelection | None,
    after: FittingSelection | None,
    group_count: int,
) -> tuple[int, ...]:
    """Identify Groups whose public effective fitting selection changed."""

    if before is None or after is None:
        return () if before is after else tuple(range(group_count))
    if (
        len(before.dataset.spectra) != group_count
        or len(after.dataset.spectra) != group_count
    ):
        return tuple(range(group_count))
    return tuple(
        group_index
        for group_index in range(group_count)
        if before.ranges[group_index] != after.ranges[group_index]
        or not np.array_equal(
            before.excluded_mask(group_index),
            after.excluded_mask(group_index),
        )
    )


def _active_application() -> QApplication:
    """Return the process QApplication required to construct this window."""
    application = QApplication.instance()
    if not isinstance(application, QApplication):
        message = "ezQENS MainWindow requires an active QApplication."
        raise RuntimeError(message)
    return application


def inspector_outward_expansion_width(
    window_geometry: QRect,
    available_geometry: QRect,
    requested_width: int,
    *,
    is_maximized: bool,
) -> int:
    """Return a bounded rightward Inspector expansion, or zero when unavailable."""
    if is_maximized or requested_width <= 0:
        return 0
    if not available_geometry.contains(window_geometry):
        return 0
    if window_geometry.width() + requested_width > available_geometry.width():
        return 0
    right_space = (
        available_geometry.x()
        + available_geometry.width()
        - (window_geometry.x() + window_geometry.width())
    )
    return requested_width if right_space >= requested_width else 0


class _DatasetTitleLabel(QLabel):
    """Keep the full Dataset title while drawing it in the header's available space."""

    def display_text(self) -> str:
        return self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width()
        )

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt virtual.
        with QPainter(self) as painter:
            self.style().drawItemText(
                painter,
                self.contentsRect(),
                self.alignment(),
                self.palette(),
                self.isEnabled(),
                self.display_text(),
                self.foregroundRole(),
            )


class _InspectorResolutionRow(QWidget):
    """Keep the filename and replacement action on one line."""

    def __init__(self, title: QLabel, name: QLabel, button: QToolButton) -> None:
        super().__init__()
        self._title = title
        self._name = name
        self._button = button
        self._display_name = ""
        name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.installEventFilter(self)
        self._row_layout = QHBoxLayout(self)
        self._row_layout.setContentsMargins(0, 0, 0, 0)
        self._row_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.row_spacing)
        self._row_layout.addWidget(title)
        self._row_layout.addWidget(name, 1)
        self._row_layout.addWidget(button)

    def set_name(self, text: str, *, tooltip: str | None = None) -> None:
        self._name.setToolTip(text if tooltip is None else tooltip)
        self._name.setAccessibleName(text)
        self._display_name = re.sub(r"\r\n|[\r\n\t\v\f\x85\u2028\u2029]", " ", text)
        self._elide_name()

    def content_minimum_width(self) -> int:
        font = self._name.fontMetrics()
        name = self._display_name
        short_name = f"{name[:2]}…{name[-2:]}"
        name_width = min(
            font.horizontalAdvance(name), font.horizontalAdvance(short_name)
        )
        margins = self._row_layout.contentsMargins()
        return (
            self._title.sizeHint().width()
            + name_width
            + self._button.sizeHint().width()
            + 2 * self._row_layout.spacing()
            + margins.left()
            + margins.right()
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._name and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.FontChange,
        ):
            self._elide_name()
        return super().eventFilter(watched, event)

    def _elide_name(self) -> None:
        label = self._name
        label.setText(
            label.fontMetrics().elidedText(
                self._display_name,
                Qt.TextElideMode.ElideMiddle,
                label.contentsRect().width(),
            )
        )


_MASK_TOOL_HINTS = {
    "boundary": ("Drag a dashed boundary line.", "Click its number to type a value."),
    "rectangle": ("Drag a box", "to exclude points."),
    "rectangle-restore": ("Drag a box", "to restore points."),
    "lasso": ("Draw around points", "to exclude them."),
    "lasso-restore": ("Draw around points", "to restore them."),
    "zoom": ("Drag a box to zoom in.", "Double-click to reset."),
    "pan": ("Drag to move the view.", "Double-click to reset."),
}


class _MaskToolbar(QFrame):
    """Centre the controls with room for wider gaps or the current tool hint."""

    def __init__(self, history: tuple[QToolButton, QToolButton]) -> None:
        super().__init__()
        self.setObjectName("maskTaskBar")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._history = history
        self._labelled_width = 0
        self._width_state = 0
        self._hint_widths = (0, 0)
        self._hint_lines = _MASK_TOOL_HINTS["boundary"]
        tokens = DEFAULT_LAYOUT_TOKENS
        columns = QWidget(self)
        columns.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.grid = QGridLayout(columns)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(tokens.toolbar_spacing)
        self._hint_slot = QWidget(self)
        hint_layout = QVBoxLayout(self._hint_slot)
        hint_layout.setContentsMargins(tokens.mask_toolbar_hint_spacing, 0, 0, 0)
        hint_layout.setSpacing(tokens.toolbar_spacing)
        self.tool_hint = QLabel()
        self.tool_hint_second_line = QLabel()
        for label in (self.tool_hint, self.tool_hint_second_line):
            label.setProperty("muted", True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFixedHeight(tokens.control_height)
            hint_layout.addWidget(label)
        self._hint_slot.hide()

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, tokens.row_spacing)
        row.setSpacing(0)
        row.addStretch()
        row.addWidget(columns)
        row.addWidget(self._hint_slot)
        row.addStretch()

    def update_history_width(self) -> None:
        for button in self._history:
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.grid.setHorizontalSpacing(DEFAULT_LAYOUT_TOKENS.toolbar_spacing)
        self._labelled_width = self.grid.sizeHint().width()
        self.tool_hint.ensurePolished()
        advance = self.tool_hint.fontMetrics().horizontalAdvance
        hints = _MASK_TOOL_HINTS.values()
        gap = DEFAULT_LAYOUT_TOKENS.mask_toolbar_hint_spacing
        self._hint_widths = (
            gap + max(advance(line) for hint in hints for line in hint),
            gap + max(advance(" ".join(hint)) for hint in hints),
        )
        self._update_width_state()

    def set_tool_hint(self, tool: str) -> None:
        self._hint_lines = _MASK_TOOL_HINTS[tool]
        self._update_hint()

    def _update_hint(self) -> None:
        first, second = self._hint_lines
        self.tool_hint.setText(f"{first} {second}" if self._width_state == 3 else first)
        self.tool_hint_second_line.setText(second)
        self.tool_hint_second_line.setVisible(self._width_state == 2)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_width_state()

    def _update_width_state(self) -> None:
        if not self._labelled_width:
            return
        tokens = DEFAULT_LAYOUT_TOKENS
        widths = (
            self._labelled_width,
            self._labelled_width + self._hint_widths[0],
            self._labelled_width + self._hint_widths[1],
        )
        state = self._width_state
        while state < len(widths) and self.width() >= (
            widths[state] + tokens.mask_toolbar_hint_hysteresis
        ):
            state += 1
        while state and self.width() < widths[state - 1]:
            state -= 1
        self._width_state = state
        if state >= 2:
            self._hint_slot.setFixedWidth(self._hint_widths[state - 2])
        self._hint_slot.setVisible(state >= 2)
        self._update_hint()

        gaps = self.grid.columnCount() - 1
        extra = (
            max(
                0,
                self.width() - widths[state - 1] - tokens.mask_toolbar_hint_hysteresis,
            )
            if state
            else 0
        )
        self.grid.setHorizontalSpacing(
            min(tokens.mask_toolbar_max_spacing, tokens.toolbar_spacing + extra // gaps)
        )
        style = (
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            if state
            else Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        for button in self._history:
            button.setToolButtonStyle(style)


class MainWindow(QMainWindow):
    """Responsive application shell with workspace, canvas, and inspector."""

    @property
    def _manual_owner(self) -> tuple[ProjectState, str] | None:
        session = self._active_manual_session
        return None if session is None else session.owner

    @property
    def _manual_draft(self) -> ManualFitDraft | None:
        session = self._active_manual_session
        return None if session is None else session.draft

    @_manual_draft.setter
    def _manual_draft(self, draft: ManualFitDraft) -> None:
        if self._active_manual_session is None:
            raise RuntimeError("Manual draft assignment requires an active session")
        session = self._active_manual_session
        if draft is not session.draft:
            self._discard_pending_manual_interaction()
        session.draft = draft

    @property
    def _manual_fit_result(self) -> FitResult | None:
        session = self._active_manual_session
        return None if session is None else session.fit_result

    @property
    def _manual_fit_lifecycle(self) -> ManualFitLifecycle:
        session = self._active_manual_session
        return ManualFitLifecycle.READY if session is None else session.lifecycle

    @_manual_fit_lifecycle.setter
    def _manual_fit_lifecycle(self, lifecycle: ManualFitLifecycle) -> None:
        if self._active_manual_session is None:
            if lifecycle is ManualFitLifecycle.READY:
                return
            raise RuntimeError("Manual lifecycle assignment requires an active session")
        self._active_manual_session.lifecycle = lifecycle

    @property
    def _manual_execution_diagnostics(self) -> tuple[WorkflowDiagnostic, ...]:
        session = self._active_manual_session
        return () if session is None else session.execution_diagnostics

    @_manual_execution_diagnostics.setter
    def _manual_execution_diagnostics(
        self,
        diagnostics: tuple[WorkflowDiagnostic, ...],
    ) -> None:
        if self._active_manual_session is None:
            if not diagnostics:
                return
            raise RuntimeError(
                "Manual diagnostics assignment requires an active session"
            )
        self._active_manual_session.execution_diagnostics = diagnostics

    def __init__(self, *, export_settings: QSettings | None = None) -> None:
        super().__init__()
        self._export_settings = (
            export_settings
            if export_settings is not None
            else QSettings("ezQENS", "ezQENS")
        )
        self.parameter_viewer: ParameterViewer | None = None
        self._parameter_viewer_key: tuple[object, ...] | None = None
        self.setObjectName("mainWindow")
        self._configure_native_window_chrome()
        self.resize(1200, 760)
        self.setMinimumSize(760, 520)
        self._inspector_expansion_width = 0
        self._inspector_preopen_width: int | None = None
        self._inspector_preopen_minimum_width: int | None = None
        self._inspector_forced_minimum_width: int | None = None
        self._appearance_controller = application_appearance_controller(
            _active_application(),
        )
        self._appearance_listener_connected = False
        self._last_inspector_width = INSPECTOR_PREFERRED_WIDTH
        self._manual_inspector_minimum_width = INSPECTOR_BASE_MINIMUM_WIDTH

        self.workspace = WorkspaceSidebar()
        self._apply_workspace_state_colors()
        self.dataset_view = ReducedDatasetView()
        self._apply_dataset_view_theme()
        self.scientific_canvas = self.dataset_view.canvas
        self._open_project: ProjectState | None = None
        self._open_dataset: DatasetState | None = None
        self._mask_draft: MaskTaskDraft | None = None
        self._mask_draft_owner: DatasetState | None = None
        self._workflow_projects: dict[ProjectState, WorkflowProject] = {}
        self._project_paths: dict[ProjectState, Path] = {}
        self._saved_projects: dict[ProjectState, _ProjectContents] = {}
        self._q_drafts: dict[tuple[ProjectState, str], QAssignmentDraft] = {}
        self._auto_fit_owners: dict[AutoFitCandidateDialog, ProjectState] = {}
        self._preserved_q_sources: dict[tuple[ProjectState, str], ReducedDataset] = {}
        self.q_rebin_dialog: QRebinDialog | None = None
        self._manual_sessions: dict[tuple[ProjectState, str], ManualFitSession] = {}
        self._active_manual_session: ManualFitSession | None = None
        self._sample_view_sessions: dict[
            tuple[ProjectState, str], SampleViewSession
        ] = {}
        self._pending_manual_interaction: PendingManualInteraction | None = None
        self._manual_preview: ManualModelPreview | None = None
        self._transfer_defaults = TransferDefaultsStore(self._export_settings)
        self._fit_all_q_events = RunEventQueue(self)
        self._fit_all_q_generation = 0
        self._active_fit_all_q_generation: int | None = None
        self._fit_all_q_worker: FitAllQWorker | None = None
        self._fit_all_q_thread: QThread | None = None
        self._fit_all_q_cancel_event: Event | None = None
        self._fit_all_q_anchor_group: int | None = None
        self._fit_all_q_session: ManualFitSession | None = None
        self._fit_all_q_run_context: FitAllQRunContext | None = None
        self._fit_all_q_live_statuses: list[FitDisplayStatus] | None = None
        self._fit_all_q_display_outcome: MultiQFitOutcome | None = None
        self._fit_all_q_close_pending = False
        self.workspace.set_scientific_replacement_resolver(
            self._resolve_scientific_dataset_replacement,
        )
        self.workspace.set_dataset_replacement_guard(self._approve_dataset_replacement)
        self.workspace.set_project_close_resolver(self._can_close_project)
        self.workspace.result_mutation_blocked = self._fit_all_q_mutation_blocked
        self.workspace.set_fitting_started_resolver(self._dataset_fitting_started)
        self.workspace.set_saved_results_resolver(self._workspace_saved_results)
        self.workspace.set_active_result_resolver(self._workspace_active_result)
        self.workspace.set_export_resolvers(
            self._export_allowed,
            lambda project, dataset: bool(self._export_result_items(project, dataset)),
        )
        self.inspector = self._build_inspector()
        self._create_actions()
        self.central_workspace = self._build_central_workspace()
        self._apply_control_icons()
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("workspaceSplitter")
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(8)
        self.splitter.addWidget(self.workspace)
        self.splitter.addWidget(self.central_workspace)
        self.splitter.addWidget(self.inspector)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.splitterMoved.connect(self._remember_inspector_width)
        self.inspector.hide()

        self._create_menus()
        self.workspace.project_created.connect(self._on_project_created)
        self.workspace.project_selected.connect(
            self.manual_fit_editor.commit_pending_parameter_edit
        )
        self.workspace.project_selected.connect(self._sync_project_actions)
        self.workspace.q_methods_changed.connect(self._refresh_project_modified)
        self.workspace.project_renamed.connect(self._on_project_renamed)
        self.workspace.import_files_requested.connect(self._prompt_import_files)
        self.workspace.import_folder_requested.connect(self._prompt_import_folder)
        self.workspace.export_requested.connect(self.show_export)
        self.workspace.export_rows_requested.connect(self._export_workspace_rows)
        self.workspace.dataset_analysis_changed.connect(self._sync_export_actions)
        self.workspace.dataset_analysis_changed.connect(self._refresh_parameter_viewer)
        self.workspace.dataset_open_requested.connect(self._open_workspace_dataset)
        self.workspace.dataset_fresh_requested.connect(self._fresh_workspace_dataset)
        self.workspace.saved_result_open_requested.connect(self._open_saved_result)
        self.workspace.saved_result_delete_requested.connect(self._delete_saved_result)
        self.workspace.saved_results_delete_requested.connect(
            self._delete_saved_results
        )
        self.workspace.saved_result_rename_requested.connect(self._rename_saved_result)
        self.workspace.saved_result_best_requested.connect(self._best_saved_result)
        self.workspace.saved_result_revert_requested.connect(self._revert_saved_result)
        self.workspace.dataset_added.connect(self._on_dataset_added)
        self.workspace.dataset_role_changed.connect(self._on_dataset_role_changed)
        self.workspace.dataset_role_change_requested.connect(self.change_dataset_role)
        self.workspace.dataset_renamed.connect(self._on_dataset_renamed)
        self.workspace.dataset_updated.connect(self._on_dataset_updated)
        self.workspace.units_requested.connect(self.show_units_editor)
        self.workspace.q_assignment_requested.connect(self.show_q_editor)
        self.workspace.mask_edit_requested.connect(self.show_mask_editor)
        self.workspace.manual_fit_requested.connect(self.show_manual_fit)
        self.workspace.auto_fit_requested.connect(self.show_auto_fit)
        self.workspace.auto_fit_availability = self._auto_fit_entry_for
        self.workspace.apply_resolution_requested.connect(
            self.apply_resolution_for_sample
        )
        self.workspace.q_method_dropped.connect(self._apply_q_method)
        self.workspace.project_removal_requested.connect(self.remove_project)
        self.workspace.dataset_removal_requested.connect(self.remove_dataset)
        self.workspace.q_method_removal_requested.connect(self.remove_q_method)
        self.dataset_view.group_changed.connect(self._refresh_inspector_context)
        self.dataset_view.group_changed.connect(self._sync_mask_controls)
        self.dataset_view.group_changed.connect(self._on_sample_group_changed)
        self.dataset_view.y_scale_changed.connect(self._on_y_scale_changed)
        self.dataset_view.heatmap_scale_changed.connect(self._on_heatmap_scale_changed)
        self.dataset_view.q_assignment_requested.connect(self.show_q_editor)
        self.dataset_view.units_requested.connect(self.show_units_editor)
        self.dataset_view.q_method_dropped.connect(self._apply_dragged_q_method)
        self.dataset_view.mask_edit_requested.connect(self.enter_mask_task)
        self.dataset_view.manual_fit_requested.connect(self.show_manual_fit)
        self.dataset_view.manual_component_completed.connect(
            self._complete_manual_component_interaction,
        )
        self.dataset_view.manual_component_preview_requested.connect(
            self._preview_manual_component_interaction,
        )
        self.dataset_view.manual_component_cancelled.connect(
            self._cancel_manual_component_interaction,
        )
        self.dataset_view.group_changed.connect(self._on_manual_group_changed)
        self.dataset_view.group_changing.connect(
            self.manual_fit_editor.commit_pending_parameter_edit
        )
        self.manual_fit_editor.series_swap_requested.connect(self._swap_result_series)
        self.dataset_view.mask_rectangle_requested.connect(self._exclude_rectangle)
        self.dataset_view.mask_lasso_requested.connect(self._exclude_lasso)
        self.dataset_view.mask_boundary_preview_started.connect(
            self._refresh_manual_result_actions
        )
        self.dataset_view.mask_boundary_previewed.connect(self._preview_auto_boundary)
        self.dataset_view.mask_boundary_requested.connect(self._edit_auto_boundary)
        self.dataset_view.mask_boundary_value_requested.connect(
            self._edit_auto_boundary_value
        )
        self.dataset_view.save_spectrum_requested.connect(
            lambda: self._save_displayed_figure("spectrum")
        )
        self.dataset_view.save_overview_requested.connect(
            lambda: self._save_displayed_figure("overview")
        )
        self.dataset_view.mask_boundary_preview_cancelled.connect(
            self._refresh_manual_result_actions,
        )
        self.dataset_view.mask_operation_feedback_changed.connect(
            self._set_mask_operation_feedback,
        )
        self.dataset_view.q_editor.set_apply_handler(self._apply_q_editor_draft)
        self.dataset_view.q_editor.close_handler = self._close_q_editor
        self.dataset_view.q_editor.save_q_method_requested.connect(self._save_q_method)
        self.dataset_view.q_editor.q_file_imported.connect(
            self._save_imported_q_method,
        )
        self.dataset_view.q_editor.draft_state_changed.connect(
            self._refresh_manual_result_actions,
        )
        self._appearance_controller.theme_changed.connect(self._on_theme_changed)
        self._appearance_listener_connected = True

        shell = QWidget()
        shell.setObjectName("applicationShell")
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.splitter)
        self.setCentralWidget(shell)
        self._apply_layout_defaults()
        self._sync_project_actions()
        self._sync_header_controls()
        self._restore_window_layout()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt virtual.
        """Cancel active work and close only after its QThread has stopped."""

        event.ignore()
        try:
            if not self._prepare_window_close():
                return
        except Exception as error:  # noqa: BLE001 - prevent closing on prompt errors
            sys.excepthook(type(error), error, error.__traceback__)
            return
        if isValid(self.dataset_view):
            self.dataset_view.cancel_canvas_gestures()
        if self._appearance_listener_connected:
            self._appearance_controller.theme_changed.disconnect(self._on_theme_changed)
            self._appearance_listener_connected = False
        if self.parameter_viewer is not None:
            self.parameter_viewer.close()
        super().closeEvent(event)
        if event.isAccepted():
            self._save_window_layout()

    def _prepare_window_close(self) -> bool:
        self.manual_fit_editor.commit_pending_parameter_edit()
        thread = self._fit_all_q_thread
        if (
            thread is not None
            and thread.isRunning()
            and not self._fit_all_q_close_pending
        ):
            if (
                choose_dialog(
                    self,
                    "Fit to All Q",
                    "Stop Fit to All Q and quit?",
                    (
                        DialogChoice("Stop and Quit", "stop", destructive=True),
                        DialogChoice("Cancel", "cancel", default=True),
                    ),
                    cancel_value="cancel",
                )
                != "stop"
            ):
                return False
        thread = self._fit_all_q_thread
        if thread is not None:
            self._fit_all_q_close_pending = True
            self._fit_all_q_generation += 1
            self._active_fit_all_q_generation = None
            self._fit_all_q_run_context = None
            self._fit_all_q_live_statuses = None
            self._fit_all_q_display_outcome = None
            self.setEnabled(False)
            if self._fit_all_q_cancel_event is not None:
                self._fit_all_q_cancel_event.set()
            return False

        self.setEnabled(True)
        return self._resolve_quit()

    def _restore_window_layout(self) -> None:
        settings = self._export_settings
        geometry = settings.value("window/geometry")
        self._clamp_restored_frame_on_show = isinstance(
            geometry, QByteArray
        ) and self.restoreGeometry(geometry)
        self.splitter.setSizes(
            [
                WORKSPACE_PREFERRED_WIDTH,
                self.width() - WORKSPACE_PREFERRED_WIDTH - self.splitter.handleWidth(),
                0,
            ]
        )
        splitter_state = settings.value("window/splitter")
        if isinstance(splitter_state, QByteArray):
            self.splitter.restoreState(splitter_state)
        inspector_width = settings.value(
            "window/inspectorWidth", INSPECTOR_PREFERRED_WIDTH, type=int
        )
        if (
            isinstance(inspector_width, int)
            and inspector_width >= INSPECTOR_BASE_MINIMUM_WIDTH
        ):
            self._last_inspector_width = inspector_width

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt virtual.
        super().showEvent(event)
        if self._clamp_restored_frame_on_show:
            self._clamp_restored_frame_on_show = False
            # Frame decorations can become available only after the first show.
            QTimer.singleShot(0, self, self._clamp_restored_frame)

    def _clamp_restored_frame(self) -> None:
        screen = self.screen()
        if screen is None or self.isMaximized() or self.isFullScreen():
            return
        frame = self.frameGeometry()
        available = screen.availableGeometry()
        if available.contains(frame):
            return
        client = self.geometry()
        width = min(frame.width(), available.width())
        height = min(frame.height(), available.height())
        x = max(available.left(), min(frame.left(), available.right() + 1 - width))
        y = max(available.top(), min(frame.top(), available.bottom() + 1 - height))
        self.setGeometry(
            x + client.left() - frame.left(),
            y + client.top() - frame.top(),
            width - (frame.width() - client.width()),
            height - (frame.height() - client.height()),
        )

    def _save_window_layout(self) -> None:
        if not self.isVisible():
            return
        self._remember_inspector_width(0, 0)
        settings = self._export_settings
        settings.setValue("window/geometry", self.saveGeometry())
        settings.setValue("window/splitter", self.splitter.saveState())
        settings.setValue("window/inspectorWidth", self._last_inspector_width)

    def set_scientific_figure_visible(self, visible: bool) -> None:
        """Reveal the white Matplotlib surface only for an actual scientific view."""
        self.scientific_canvas_container.setVisible(visible)
        self._sync_empty_workspace()

    def _toggle_inspector(self, visible: bool) -> None:
        if (
            visible
            and not self.auto_fit_button.isHidden()
            and self.auto_fit_action.isEnabled()
        ):
            self.show_manual_fit()
        else:
            self.set_inspector_visible(visible)

    def set_inspector_visible(self, visible: bool) -> None:
        """Reveal Inspector outward when possible, otherwise resize internally."""
        if visible == (not self.inspector.isHidden()):
            self._sync_inspector_controls(visible)
            return

        if visible:
            self._inspector_preopen_width = self.width()
            self._inspector_preopen_minimum_width = self.minimumWidth()
            workspace_width = self.workspace.width()
            desired_width = max(
                self.inspector.minimumWidth(),
                self._last_inspector_width,
            )
            self._inspector_expansion_width = self._expand_for_inspector()
            self.inspector.show()
            self._enforce_inspector_minimum_width()
            self.splitter.setSizes(
                [
                    workspace_width,
                    max(
                        self.central_workspace.minimumWidth(),
                        self.width()
                        - workspace_width
                        - desired_width
                        - 2 * self.splitter.handleWidth(),
                    ),
                    desired_width,
                ],
            )
        else:
            self._last_inspector_width = max(
                self.inspector.minimumWidth(),
                self.inspector.width(),
            )
            self.inspector.hide()
            restore_width = self._inspector_preopen_width
            restore_minimum = self._inspector_preopen_minimum_width or 760
            current_minimum = self.minimumWidth()
            if current_minimum != self._inspector_forced_minimum_width:
                restore_minimum = max(restore_minimum, current_minimum)
            self.setMinimumWidth(restore_minimum)
            self._inspector_expansion_width = 0
            if restore_width is not None:
                self.resize(max(restore_width, self.minimumWidth()), self.height())
            self._inspector_preopen_width = None
            self._inspector_preopen_minimum_width = None
            self._inspector_forced_minimum_width = None
        self._sync_inspector_controls(visible)

    def _enforce_inspector_minimum_width(self) -> None:
        """Grow the shell before its sidebar can overlap the scientific area."""

        required = (
            self.workspace.minimumWidth()
            + self.central_workspace.minimumWidth()
            + self.inspector.minimumWidth()
            + 2 * self.splitter.handleWidth()
        )
        self._inspector_forced_minimum_width = required
        self.setMinimumWidth(required)

    def _create_actions(self) -> None:
        self.new_project_action = QAction("New Project", self)
        self.new_project_action.setShortcuts(QKeySequence.StandardKey.New)
        self.new_project_action.triggered.connect(self.workspace.new_project)

        self.open_project_action = QAction("Open Project…", self)
        self.open_project_action.setShortcuts(QKeySequence.StandardKey.Open)
        self.open_project_action.triggered.connect(self._prompt_open_project)

        self.close_project_action = QAction("Close Project", self)
        self.close_project_action.setShortcuts(QKeySequence.StandardKey.Close)
        self.close_project_action.triggered.connect(self._close_selected_project)

        self.save_project_action = QAction("Save Project", self)
        self.save_project_action.setShortcuts(QKeySequence.StandardKey.Save)
        self.save_project_action.triggered.connect(lambda: self.save_project())

        self.save_project_as_action = QAction("Save Project As…", self)
        save_as_shortcuts = QKeySequence.keyBindings(QKeySequence.StandardKey.SaveAs)
        if sys.platform == "win32" and not save_as_shortcuts:
            save_as_shortcuts = [QKeySequence("Ctrl+Shift+S")]
        self.save_project_as_action.setShortcuts(save_as_shortcuts)
        self.save_project_as_action.triggered.connect(
            lambda: self.save_project(save_as=True)
        )

        self.undo_mask_action = QAction("Undo Mask Edit", self)
        self.undo_mask_action.setShortcuts(QKeySequence.StandardKey.Undo)
        self.undo_mask_action.setEnabled(False)
        self.undo_mask_action.triggered.connect(self._undo_mask)

        self.redo_mask_action = QAction("Redo Mask Edit", self)
        self.redo_mask_action.setShortcuts(QKeySequence.StandardKey.Redo)
        self.redo_mask_action.setEnabled(False)
        self.redo_mask_action.triggered.connect(self._redo_mask)

        self.import_data_action = QAction("Import Data…", self)
        self.import_data_action.setShortcut("Ctrl+I")
        self.import_data_action.setEnabled(False)
        self.import_data_action.triggered.connect(self._prompt_import_files)

        self.export_action = QAction("Export…", self)
        self.export_action.setShortcut("Ctrl+E")
        self.export_action.setEnabled(False)
        self.export_action.triggered.connect(self.show_export)

        self.edit_mask_action = QAction("Edit Mask…", self)
        self.edit_mask_action.setEnabled(False)
        self.edit_mask_action.triggered.connect(
            lambda _checked=False: self.enter_mask_task(),
        )

        self.q_rebin_action = QAction("Q Rebin…", self)
        self.q_rebin_action.setEnabled(False)
        self.q_rebin_action.triggered.connect(
            lambda _checked=False: self.show_q_rebin(),
        )

        self.manual_fit_action = QAction("Fitting Parameters", self)
        self.manual_fit_action.setEnabled(False)
        self.manual_fit_action.triggered.connect(
            lambda _checked=False: self.show_manual_fit(),
        )

        self.auto_fit_action = QAction("AutoFit…", self)
        self.auto_fit_action.setEnabled(False)
        self.auto_fit_action.triggered.connect(
            lambda _checked=False: self.show_auto_fit(),
        )

        self.toggle_inspector_action = QAction("Inspector", self)
        self.toggle_inspector_action.setCheckable(True)
        self.toggle_inspector_action.setShortcut("Ctrl+Shift+I")
        self.toggle_inspector_action.toggled.connect(self._toggle_inspector)

        self.appearance_action_group = QActionGroup(self)
        self.appearance_action_group.setExclusive(True)
        self.system_appearance_action = self._appearance_action(
            "System",
            Appearance.SYSTEM,
            self._appearance_controller.appearance,
        )
        self.light_appearance_action = self._appearance_action(
            "Light",
            Appearance.LIGHT,
            self._appearance_controller.appearance,
        )
        self.dark_appearance_action = self._appearance_action(
            "Dark",
            Appearance.DARK,
            self._appearance_controller.appearance,
        )

        self.quit_action = QAction(
            "Exit" if sys.platform == "win32" else "Quit ezQENS", self
        )
        self.quit_action.setShortcuts(QKeySequence.StandardKey.Quit)
        self.quit_action.setMenuRole(QAction.MenuRole.QuitRole)
        self.quit_action.triggered.connect(QApplication.closeAllWindows)

        self.about_action = QAction("About ezQENS", self)
        self.about_action.setMenuRole(QAction.MenuRole.AboutRole)
        self.about_action.triggered.connect(self._show_about)

    def _appearance_action(
        self,
        text: str,
        appearance: Appearance,
        current_appearance: Appearance,
    ) -> QAction:
        action = QAction(text, self)
        action.setCheckable(True)
        action.setChecked(appearance is current_appearance)
        action.triggered.connect(
            lambda: self._appearance_controller.set_appearance(appearance),
        )
        self.appearance_action_group.addAction(action)
        return action

    def _create_menus(self) -> None:
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")
        assert file_menu is not None
        file_menu.addAction(self.new_project_action)
        file_menu.addAction(self.open_project_action)
        recent_menu = file_menu.addMenu("Open Recent")
        assert recent_menu is not None
        self.open_recent_menu = recent_menu
        recent_menu.setEnabled(False)
        recent_menu.setToolTipsVisible(True)
        with suppress(Exception):
            self._refresh_recent_projects()
        file_menu.addSeparator()
        file_menu.addAction(self.close_project_action)
        file_menu.addAction(self.save_project_action)
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.import_data_action)
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)

        edit_menu = menu_bar.addMenu("&Edit")
        assert edit_menu is not None
        edit_menu.addAction(self.undo_mask_action)
        edit_menu.addAction(self.redo_mask_action)

        analysis_menu = menu_bar.addMenu("&Analysis")
        assert analysis_menu is not None
        # Q Rebin is hidden for v1.0; re-enable with the resolution energy cut in v1.1.
        analysis_menu.addAction(self.edit_mask_action)
        analysis_menu.addAction(self.auto_fit_action)
        analysis_menu.addAction(self.manual_fit_action)

        view_menu = menu_bar.addMenu("&View")
        assert view_menu is not None
        view_menu.addAction(self.toggle_inspector_action)
        appearance_menu = view_menu.addMenu("Appearance")
        assert appearance_menu is not None
        appearance_menu.addAction(self.system_appearance_action)
        appearance_menu.addAction(self.light_appearance_action)
        appearance_menu.addAction(self.dark_appearance_action)

        help_menu = menu_bar.addMenu("&Help")
        assert help_menu is not None
        guide_action = help_menu.addAction("ezQENS User Guide")
        guide_action.setMenuRole(QAction.MenuRole.NoRole)
        guide_action.triggered.connect(
            lambda: QDesktopServices.openUrl(
                QUrl(
                    f"https://github.com/Kan2049/ezQENS/blob/v{__version__}/docs/user_guide.md"
                )
            )
        )
        help_menu.addAction(self.about_action)
        for menu in (
            file_menu,
            edit_menu,
            analysis_menu,
            view_menu,
            appearance_menu,
            help_menu,
        ):
            menu.aboutToShow.connect(self.dataset_view.cancel_canvas_gestures)

    def _build_central_workspace(self) -> QWidget:
        central_workspace = QWidget()
        central_workspace.setObjectName("centralScientificWorkspace")
        central_workspace.setMinimumWidth(
            DEFAULT_LAYOUT_TOKENS.scientific_workspace_min_width,
        )
        central_header = QFrame()
        central_header.setObjectName("centralHeader")
        central_header.setMinimumHeight(38)

        self.project_context_label = _DatasetTitleLabel()
        self.project_context_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.project_context_label.setTextFormat(Qt.TextFormat.PlainText)
        self.project_context_label.setObjectName("projectContextLabel")
        title_policy = self.project_context_label.sizePolicy()
        title_policy.setRetainSizeWhenHidden(True)
        self.project_context_label.setSizePolicy(title_policy)
        self.project_context_label.setVisible(False)

        self.assign_q_button = QToolButton()
        self.assign_q_button.setText("Assign Q…")
        self.assign_q_button.clicked.connect(lambda: self.show_q_editor())
        self.set_units_button = QToolButton()
        self.set_units_button.setText("Set Units…")
        self.set_units_button.clicked.connect(lambda: self.show_units_editor())

        self.apply_resolution_button = QToolButton()
        self.apply_resolution_button.setText("Apply Resolution…")
        self.apply_resolution_button.clicked.connect(
            lambda _checked=False: self.apply_resolution_for_sample(),
        )

        self.auto_fit_button = QToolButton()
        self.auto_fit_button.setObjectName("centralAutoFitButton")
        self.auto_fit_button.setText("AutoFit…")
        self.auto_fit_button.setEnabled(False)
        self.auto_fit_button.setToolTip(
            "Evaluate Single-Q AutoFit candidates for the current Group",
        )
        self.auto_fit_button.clicked.connect(
            lambda _checked=False: self.show_auto_fit(),
        )
        self.parameter_viewer_button = QToolButton()
        self.parameter_viewer_button.setText("Parameter Viewer")
        self.parameter_viewer_button.setObjectName("parameterViewerButton")
        self.parameter_viewer_button.clicked.connect(self.show_parameter_viewer)

        self.inspector_button = QToolButton()
        self.inspector_button.setObjectName("inspectorButton")
        self.inspector_button.setCheckable(True)
        self.inspector_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.inspector_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.inspector_button.toggled.connect(self._toggle_inspector)

        header_layout = QHBoxLayout(central_header)
        header_layout.setContentsMargins(12, 5, 8, 5)
        header_layout.setSpacing(8)
        header_layout.addWidget(self.project_context_label, 1)
        header_layout.addWidget(self.assign_q_button)
        header_layout.addWidget(self.set_units_button)
        header_layout.addWidget(self.apply_resolution_button)
        header_layout.addWidget(self.auto_fit_button)
        header_layout.addWidget(self.parameter_viewer_button)
        header_layout.addWidget(self.inspector_button)
        self._central_header_layout = header_layout

        canvas_container = QWidget()
        canvas_container.setObjectName("scientificCanvasContainer")
        canvas_layout = QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(12, 12, 12, 12)
        canvas_layout.setSpacing(0)
        canvas_surface = QWidget()
        canvas_surface.setObjectName("scientificCanvasSurface")
        surface_layout = QVBoxLayout(canvas_surface)
        surface_layout.setContentsMargins(0, 0, 0, 0)
        surface_layout.setSpacing(0)
        surface_layout.addWidget(self.dataset_view)
        self.mask_task_bar = self._build_mask_task_bar()
        self.dataset_view.content_layout.insertWidget(3, self.mask_task_bar)
        canvas_layout.addWidget(canvas_surface, 1)

        layout = QVBoxLayout(central_workspace)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(central_header, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(canvas_container, 1)
        self.empty_workspace = self._build_empty_workspace()
        layout.addWidget(self.empty_workspace, 1)

        self.central_header = central_header
        self.scientific_canvas_container = canvas_container
        self.scientific_canvas_container.hide()
        self._sync_inspector_controls(False)
        return central_workspace

    def _build_empty_workspace(self) -> QWidget:
        empty = QWidget()
        self._empty_workspace_stack = QStackedLayout(empty)
        self.empty_welcome = QWidget()
        welcome = QVBoxLayout(self.empty_welcome)
        welcome.setSpacing(0)
        wordmark = QLabel(
            '<b><span style="font-size:28px">ezQENS</span>&nbsp; '
            '<span style="font-size:16px">v1.0</span></b>'
        )
        wordmark.setObjectName("welcomeWordmark")
        wordmark.setAccessibleName("ezQENS v1.0")
        welcome.addWidget(wordmark, alignment=Qt.AlignmentFlag.AlignHCenter)
        welcome.addSpacing(WELCOME_LEVEL_GAP)
        entries = QWidget()
        entry_layout = QVBoxLayout(entries)
        entry_layout.setContentsMargins(0, 0, 0, 0)
        entry_layout.setSpacing(6)
        open_button = WelcomeEntry(
            self.open_project_action.text(),
            IconName.FOLDER_OPEN,
            self._appearance_controller,
        )
        open_button.clicked.connect(self.open_project_action.trigger)
        self.empty_recent_button = WelcomeEntry(
            "Open Recent", IconName.CLOCK, self._appearance_controller, submenu=True
        )
        for button in (open_button, self.empty_recent_button):
            entry_layout.addWidget(button)
        welcome.addWidget(entries, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.empty_recent_list = WelcomeRecentList(self._appearance_controller)
        self.empty_recent_list.open_requested.connect(
            lambda path: self.open_project(Path(path), recent=True)
        )
        self.empty_recent_list.clear_requested.connect(self._clear_recent_projects)
        self._welcome_pane = WelcomePane(
            self.empty_welcome, self.empty_recent_button, self.empty_recent_list
        )
        self._empty_workspace_stack.addWidget(self._welcome_pane)
        self.empty_dataset_message = QLabel(
            "Import data or select a dataset in the Workspace"
        )
        self.empty_dataset_message.setProperty("muted", True)
        self.empty_dataset_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_workspace_stack.addWidget(self.empty_dataset_message)
        return empty

    def _sync_empty_workspace(self) -> None:
        has_project = bool(self.workspace.projects)
        if has_project:
            self.empty_recent_button.setChecked(False)
        self.empty_workspace.setVisible(self.scientific_canvas_container.isHidden())
        self._empty_workspace_stack.setCurrentWidget(
            self.empty_dataset_message if has_project else self._welcome_pane
        )

    def _build_mask_task_bar(self) -> _MaskToolbar:
        """Create the compact local controls for the Mask editing task."""

        self.mask_boundary_button = icon_tool_button(
            "Boundary", "Boundary · Drag a visible Mask boundary"
        )
        self.mask_boundary_all_button = QToolButton()
        self.mask_boundary_all_button.setText("Apply to All Q")
        self.mask_boundary_all_button.setToolTip(
            "Apply the current energy boundary to every Q",
        )
        self.mask_boundary_all_button.clicked.connect(
            lambda _checked=False: self._apply_mask_boundary_to_all_groups(),
        )
        self.mask_rectangle_button = icon_tool_button(
            "Rectangle", "Rectangle · Exclude or restore points in a rectangle"
        )
        self.mask_lasso_button = icon_tool_button(
            "Lasso", "Lasso · Exclude or restore points in a lasso"
        )
        for button, tool in self._mask_tool_buttons():
            button.setCheckable(True)
            self.dataset_view.drag_tool_group.addButton(button)
            button.clicked.connect(
                lambda checked, value=tool: self._set_mask_tool(value, checked),
            )
        self.dataset_view.drag_tool_changed.connect(self._sync_mask_operation_controls)
        self.mask_exclude_button = QToolButton()
        self.mask_exclude_button.setText("Exclude")
        self.mask_exclude_button.setToolTip("Exclude selected points")
        self.mask_exclude_button.setCheckable(True)
        self.mask_exclude_button.clicked.connect(
            lambda checked: self._set_mask_operation("exclude", checked),
        )
        self.mask_restore_button = QToolButton()
        self.mask_restore_button.setText("Restore")
        self.mask_restore_button.setToolTip("Restore selected points")
        self.mask_restore_button.setCheckable(True)
        self.mask_restore_button.clicked.connect(
            lambda checked: self._set_mask_operation("restore", checked),
        )
        self.mask_undo_button = QToolButton()
        self.mask_undo_button.setText("Undo")
        self.mask_undo_button.setToolTip("Undo the last Mask edit")
        self.mask_undo_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.mask_undo_button.clicked.connect(self._undo_mask)
        self.mask_redo_button = QToolButton()
        self.mask_redo_button.setText("Redo")
        self.mask_redo_button.setToolTip("Redo the last Mask edit")
        self.mask_redo_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.mask_redo_button.clicked.connect(self._redo_mask)
        self.mask_disable_auto_button = QToolButton()
        self.mask_disable_auto_button.setText("Disable AutoMask")
        self.mask_disable_auto_button.setToolTip(
            "Include every point AutoMask excluded",
        )
        self.mask_disable_auto_button.clicked.connect(self._disable_auto_mask)
        self.mask_reset_group_button = QToolButton()
        self.mask_reset_group_button.setText("Reset Q")
        self.mask_reset_group_button.setToolTip("Reset the mask for the current Q")
        self.mask_reset_group_button.clicked.connect(self._reset_mask_group)
        self.mask_reset_all_button = QToolButton()
        self.mask_reset_all_button.setText("Reset All")
        self.mask_reset_all_button.clicked.connect(
            lambda _checked=False: self._reset_mask_all(),
        )
        self.mask_rerun_button = QToolButton()
        self.mask_rerun_button.setText("Run AutoMask")
        self.mask_rerun_button.clicked.connect(
            lambda _checked=False: self.rerun_auto_mask(),
        )
        # Keep task actions on one native control family so their text baselines
        # and compact heights remain consistent across themes.
        self.mask_save_button = QToolButton()
        self.mask_save_button.setProperty("primary", True)
        self.mask_save_button.setText("Save")
        self.mask_save_button.setToolTip("Save Mask changes")
        self.mask_save_button.clicked.connect(self.save_mask_task)
        self.mask_close_button = QToolButton()
        self.mask_close_button.setText("Close")
        self.mask_close_button.setToolTip("Close Mask editing")
        self.mask_close_button.clicked.connect(lambda: self.close_mask_task())

        operations = QButtonGroup(self)
        operations.addButton(self.mask_exclude_button)
        operations.addButton(self.mask_restore_button)
        self.mask_exclude_button.setChecked(True)
        bar = _MaskToolbar((self.mask_undo_button, self.mask_redo_button))
        tools = QWidget(bar)
        tool_layout = QHBoxLayout(tools)
        tool_layout.setContentsMargins(0, 0, 0, 0)
        tool_layout.setSpacing(DEFAULT_LAYOUT_TOKENS.toolbar_spacing)
        tool_layout.addStretch()
        for button, _tool in self._mask_tool_buttons():
            tool_layout.addWidget(button)
        tool_layout.addStretch()

        separator = QFrame(bar)
        separator.setObjectName("maskToolbarSeparator")
        separator.setFrameShape(QFrame.Shape.VLine)
        bar.grid.addWidget(separator, 0, 2, 2, 1)
        for column, (top, bottom) in (
            (0, (self.mask_exclude_button, self.mask_restore_button)),
            (1, (tools, self.mask_boundary_all_button)),
            (3, (self.mask_rerun_button, self.mask_disable_auto_button)),
            (4, (self.mask_reset_group_button, self.mask_reset_all_button)),
            (5, (self.mask_undo_button, self.mask_redo_button)),
            (6, (self.mask_save_button, self.mask_close_button)),
        ):
            for row, control in enumerate((top, bottom)):
                control.setFixedHeight(DEFAULT_LAYOUT_TOKENS.control_height)
                control.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
                )
                bar.grid.addWidget(control, row, column)
        bar.hide()
        return bar

    def _mask_tool_buttons(self) -> tuple[tuple[QToolButton, str], ...]:
        return (
            (self.mask_rectangle_button, "rectangle"),
            (self.mask_lasso_button, "lasso"),
            (self.mask_boundary_button, "boundary"),
        )

    def _build_inspector(self) -> QWidget:
        inspector = QWidget()
        inspector.setObjectName("inspectorPanel")
        inspector.setMinimumWidth(INSPECTOR_BASE_MINIMUM_WIDTH)

        self.inspector_context_label = QLabel("Open a dataset to view its details.")
        self.inspector_context_label.setObjectName("inspectorContextLabel")
        self.inspector_context_label.setProperty("secondary", True)
        self.inspector_context_label.setWordWrap(True)
        self.inspector_dataset_toggle = QToolButton()
        self.inspector_dataset_toggle.setObjectName("inspectorDatasetToggle")
        self.inspector_dataset_toggle.setText("Dataset")
        self.inspector_dataset_toggle.setCheckable(True)
        self.inspector_dataset_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.inspector_dataset_toggle.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft,
        )
        self.inspector_dataset_toggle.toggled.connect(
            self._set_inspector_dataset_expanded,
        )
        self.inspector_dataset_toggle.hide()
        self.inspector_source_title = QLabel("Source")
        self.inspector_source_title.setObjectName("inspectorSourceTitle")
        self.inspector_source_title.setProperty("inspectorHeading", True)
        self.inspector_source_title.hide()
        self.inspector_source_metadata_label = QLabel()
        self.inspector_source_metadata_label.setObjectName("inspectorSourceMetadata")
        self.inspector_source_metadata_label.setProperty("secondary", True)
        self.inspector_source_metadata_label.setWordWrap(True)
        self.inspector_source_metadata_label.hide()
        self.inspector_source_toggle = QToolButton()
        self.inspector_source_toggle.setObjectName("inspectorSourceToggle")
        self.inspector_source_toggle.setText("Source")
        self.inspector_source_toggle.setCheckable(True)
        self.inspector_source_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.inspector_source_toggle.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft,
        )
        self.inspector_source_toggle.toggled.connect(
            self._set_inspector_source_expanded,
        )
        self.inspector_source_toggle.hide()
        self._inspector_source_details_available = False
        self.inspector_resolution_title = QLabel("Resolution")
        self.inspector_resolution_title.setObjectName("inspectorResolutionTitle")
        self.inspector_resolution_title.setProperty("inspectorHeading", True)
        self.inspector_resolution_label = QLabel()
        self.inspector_resolution_label.setObjectName("inspectorResolution")
        self.inspector_resolution_label.setProperty("secondary", True)
        self.inspector_resolution_button = QToolButton()
        self.inspector_resolution_button.setObjectName("inspectorResolutionButton")
        self.inspector_resolution_button.setFixedHeight(
            DEFAULT_LAYOUT_TOKENS.control_height
        )
        self.inspector_resolution_button.clicked.connect(
            lambda _checked=False: self.apply_resolution_for_sample(),
        )
        self.manual_fit_editor = ManualFitEditor()
        self.manual_fit_editor.hide()
        self.manual_fit_editor.component_interaction_requested.connect(
            self._begin_manual_component_interaction,
        )
        self.manual_fit_editor.parameter_edit_requested.connect(
            self._update_manual_parameter,
        )
        self.manual_fit_editor.parameter_focused.connect(
            self._emphasize_manual_parameter,
        )
        self.manual_fit_editor.chain_requested.connect(self._handle_manual_chain)
        self.manual_fit_editor.new_tie_group_requested.connect(
            self._begin_new_manual_tie_group,
        )
        self.manual_fit_editor.join_tie_requested.connect(self._join_manual_tie)
        self.manual_fit_editor.component_removal_requested.connect(
            self._remove_manual_component,
        )
        self.manual_fit_editor.apply_resolution_requested.connect(
            self.apply_resolution_for_sample,
        )
        self.manual_fit_editor.run_requested.connect(self._run_manual_fit)
        self.manual_fit_editor.fit_all_q_requested.connect(self._show_fit_all_q)
        self.manual_fit_editor.cancel_fit_all_q_requested.connect(
            self._cancel_fit_all_q
        )
        self.manual_fit_editor.save_result_requested.connect(self._save_manual_result)
        self.manual_fit_editor.save_result_as_requested.connect(
            self._save_manual_result_as
        )
        self.manual_fit_editor.clear_model_requested.connect(
            self.clear_manual_model,
        )
        self.manual_fit_editor.expanded_changed.connect(
            self._on_manual_fit_expanded_changed,
        )

        self.inspector_scroll_area = QScrollArea(inspector)
        self.inspector_scroll_area.setObjectName("inspectorScrollArea")
        self.inspector_scroll_area.setWidgetResizable(True)
        self.inspector_scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.inspector_scroll_area.viewport().setObjectName(
            "inspectorScrollViewport",
        )
        self.inspector_scroll_body = QWidget()
        self.inspector_scroll_body.setObjectName("inspectorScrollBody")
        self.inspector_scroll_body.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Maximum,
        )
        layout = QVBoxLayout(self.inspector_scroll_body)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(5)
        add_inspector_section(layout, self.manual_fit_editor)
        self._inspector_resolution_row = _InspectorResolutionRow(
            self.inspector_resolution_title,
            self.inspector_resolution_label,
            self.inspector_resolution_button,
        )
        self._inspector_resolution_row.hide()
        layout.addWidget(self._inspector_resolution_row)
        add_inspector_disclosure(layout, self.inspector_dataset_toggle)
        layout.addWidget(self.inspector_context_label)
        add_inspector_disclosure(layout, self.inspector_source_toggle)
        layout.addWidget(self.inspector_source_title)
        layout.addWidget(self.inspector_source_metadata_label)
        layout.addStretch(1)
        self.inspector_scroll_area.setWidget(self.inspector_scroll_body)
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(0)
        inspector_layout.addWidget(self.inspector_scroll_area)
        self._inspector_layout = layout
        return inspector

    def _expand_for_inspector(self) -> int:
        screen = self.screen()
        if screen is None:
            return 0
        expansion_width = inspector_outward_expansion_width(
            self.geometry(),
            screen.availableGeometry(),
            INSPECTOR_PREFERRED_WIDTH,
            is_maximized=self.isMaximized(),
        )
        if expansion_width:
            self.resize(self.width() + expansion_width, self.height())
        return expansion_width

    def _remember_inspector_width(self, _position: int, _index: int) -> None:
        """Retain the user's splitter width across ordinary visibility changes."""

        if not self.inspector.isHidden():
            self._last_inspector_width = max(
                self.inspector.minimumWidth(),
                self.inspector.width(),
            )

    def _set_manual_inspector_mode(self, active: bool) -> None:
        """Prioritize the active Manual task while retaining collapsible context."""

        self.inspector_dataset_toggle.setVisible(active)
        self.inspector_source_toggle.setVisible(active)
        if active:
            self.inspector_dataset_toggle.setChecked(False)
            self.inspector_source_toggle.setChecked(False)
            self.inspector_context_label.hide()
            self.inspector_source_title.hide()
            self.inspector_source_metadata_label.hide()
            self.inspector_source_toggle.setEnabled(
                self._inspector_source_details_available,
            )
            return
        self.inspector_context_label.show()
        self.inspector_source_title.setVisible(
            self._inspector_source_details_available,
        )
        self.inspector_source_metadata_label.setVisible(
            self._inspector_source_details_available,
        )

    def _set_inspector_dataset_expanded(self, expanded: bool) -> None:
        active = self._manual_draft is not None
        apply_disclosure_icon(
            self.inspector_dataset_toggle,
            expanded=expanded,
            color=tokens_for(
                self._appearance_controller.current_scheme,
            ).text_secondary,
        )
        self.inspector_context_label.setVisible(active and expanded)

    def _set_inspector_source_expanded(self, expanded: bool) -> None:
        active = self._manual_draft is not None
        apply_disclosure_icon(
            self.inspector_source_toggle,
            expanded=expanded,
            color=tokens_for(
                self._appearance_controller.current_scheme,
            ).text_secondary,
        )
        self.inspector_source_metadata_label.setVisible(
            active and expanded and self._inspector_source_details_available,
        )

    def _sync_inspector_context_visibility(self) -> None:
        """Update Inspector disclosures and the width required by its context."""

        self._sync_inspector_minimum_width()
        active = self._manual_draft is not None
        self.inspector_dataset_toggle.setVisible(active)
        self.inspector_source_toggle.setVisible(active)
        self.inspector_source_toggle.setEnabled(
            self._inspector_source_details_available,
        )
        if active:
            self.inspector_context_label.setVisible(
                self.inspector_dataset_toggle.isChecked(),
            )
            self.inspector_source_title.hide()
            self.inspector_source_metadata_label.setVisible(
                self.inspector_source_toggle.isChecked()
                and self._inspector_source_details_available,
            )
            return
        self.inspector_context_label.show()
        self.inspector_source_title.setVisible(
            self._inspector_source_details_available,
        )
        self.inspector_source_metadata_label.setVisible(
            self._inspector_source_details_available,
        )

    def _sync_inspector_controls(self, visible: bool) -> None:
        action_blocker = QSignalBlocker(self.toggle_inspector_action)
        self.toggle_inspector_action.setChecked(visible)
        del action_blocker
        button_blocker = QSignalBlocker(self.inspector_button)
        self.inspector_button.setChecked(visible)
        icon_name = IconName.INSPECTOR_HIDE if visible else IconName.INSPECTOR_SHOW
        icon_color = tokens_for(
            self._appearance_controller.current_scheme,
        ).text_secondary
        self.inspector_button.setIcon(load_icon(icon_name, icon_color))
        self.inspector_button.setText("" if visible else "More Info")
        self.inspector_button.setFixedWidth(
            DEFAULT_LAYOUT_TOKENS.control_height
            if visible
            else self.inspector_button.sizeHint().width()
        )
        tooltip = "Hide more info" if visible else "Show more info"
        self.inspector_button.setToolTip(tooltip)
        self.inspector_button.setAccessibleName(tooltip)
        del button_blocker

    def _on_project_created(self, project: ProjectState) -> None:
        self._workflow_project_for(project)
        self._saved_projects[project] = self._project_contents(project)
        self._refresh_project_modified()

    def _sync_project_actions(self) -> None:
        project = self.workspace.current_project
        selected = project is not None
        self.import_data_action.setEnabled(selected)
        self.save_project_action.setEnabled(selected)
        self.save_project_as_action.setEnabled(selected)
        self.close_project_action.setEnabled(
            project is not None and self._can_close_project(project)
        )
        self._sync_empty_workspace()

    def _project_contents(self, project: ProjectState) -> _ProjectContents:
        return _ProjectContents(
            project.name,
            self._workflow_projects[project],
            tuple(project.datasets),
            tuple(project.q_methods),
            tuple(
                (
                    dataset_id,
                    session.draft,
                    session.result_workspace,
                    not session.draft_available,
                )
                for (owner, dataset_id), session in self._manual_sessions.items()
                if owner is project and not session.is_pristine
            ),
            tuple(
                (dataset_id, dataset)
                for (owner, dataset_id), dataset in self._preserved_q_sources.items()
                if owner is project
            ),
        )

    def _project_is_modified(self, project: ProjectState) -> bool:
        saved = self._saved_projects.get(project)
        return (
            saved is not None and saved.key() != self._project_contents(project).key()
        )

    def _refresh_project_modified(self) -> None:
        modified = False
        for project in self.workspace.projects:
            dirty = self._project_is_modified(project)
            self.workspace.set_project_file_state(
                project, self._project_paths.get(project), dirty
            )
            modified |= dirty
        self.setWindowModified(modified)

    def _project_at_path(self, path: Path) -> ProjectState | None:
        return next(
            (
                project
                for project, saved in self._project_paths.items()
                if _same_project_file(saved, path)
            ),
            None,
        )

    def _recent_projects(self) -> list[str]:
        paths = self._export_settings.value("project/recent", [], type=list)
        return (
            [path for path in paths if isinstance(path, str)][:10]
            if isinstance(paths, list)
            else []
        )

    def _last_project_folder(self) -> str:
        value = self._export_settings.value("project/lastFolder", "", type=str)
        return value if isinstance(value, str) else ""

    def _refresh_recent_projects(self) -> None:
        paths = self._recent_projects()
        self._welcome_pane.set_recent_paths(paths)
        menu = self.open_recent_menu
        menu.clear()
        menu.setEnabled(bool(paths))
        for path in paths:
            action = menu.addAction(display_path(path, posix="home").replace("&", "&&"))
            action.setToolTip(display_path(path))
            action.triggered.connect(
                lambda _checked=False, path=path: self.open_project(
                    Path(path), recent=True
                )
            )
        if paths:
            menu.addSeparator()
            menu.addAction("Clear Menu", self._clear_recent_projects)

    def _clear_recent_projects(self) -> None:
        with suppress(Exception):
            self._export_settings.remove("project/recent")
            self._refresh_recent_projects()

    def _remember_project_path(self, path: Path) -> None:
        # A document operation has already succeeded. Recent files are optional
        # preferences and their paths are labels, not file identity checks.
        with suppress(Exception):
            text = str(path)
            recent = [item for item in self._recent_projects() if item != text]
            self._export_settings.setValue("project/recent", [text, *recent[:9]])
            self._export_settings.setValue("project/lastFolder", str(path.parent))
            self._refresh_recent_projects()

    def _prompt_open_project(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Open Project",
            self._last_project_folder(),
            "ezQENS Project (*.ezqens)",
        )
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path, *, recent: bool = False) -> ProjectState | None:
        """Read a complete Project before publishing it to the Workspace."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        try:
            path = path.absolute()
            existing = self._project_at_path(path)
            if existing is not None:
                self.workspace.select_project(existing)
                self._remember_project_path(path)
                return existing
            with busy_feedback(self, "Opening Project…"):
                document = open_project(path)
        except (ProjectFileError, OSError, RuntimeError) as error:
            if recent:
                with suppress(Exception):
                    self._export_settings.setValue(
                        "project/recent",
                        [item for item in self._recent_projects() if item != str(path)],
                    )
                    self._refresh_recent_projects()
            show_message_dialog(self, "Open Project Failed", display_file_error(error))
            return None

        datasets = {
            entry.dataset_id: entry.dataset for entry in document.project.datasets
        }
        project = ProjectState(
            document.name,
            [
                DatasetState(
                    row.name,
                    datasets[row.dataset_id],
                    row.source_order,
                    None if row.source_path is None else Path(row.source_path),
                    row.auto_mask,
                    row.dataset_id,
                )
                for row in document.datasets
            ],
            [QMethodState(row.name, row.q_bins) for row in document.q_methods],
        )
        self._workflow_projects[project] = document.project
        for row in document.fittings:
            owner = (project, row.dataset_id)
            session = ManualFitSession(owner, row.draft, 0)
            session.result_workspace = row.workspace
            session.draft_available = not row.editing_retired
            session.context_for = partial(self._manual_context, session)
            self._manual_sessions[owner] = session
        for source in document.preserved_sources:
            self._preserved_q_sources[project, source.dataset_id] = source.dataset
        self._project_paths[project] = path
        self._saved_projects[project] = self._project_contents(project)
        self.workspace.add_project(project)
        self._sync_export_actions()
        self._remember_project_path(path)
        return project

    def _choose_project_destination(self, project: ProjectState) -> Path | None:
        folder = self._last_project_folder()
        return choose_save_path(
            self,
            "Save Project As",
            project.name + PROJECT_SUFFIX,
            {f"ezQENS Project (*{PROJECT_SUFFIX})": PROJECT_SUFFIX.removeprefix(".")},
            directory=Path(folder) if folder else None,
        )

    def _flush_project_run_events(self) -> None:
        self._fit_all_q_events.flush()
        for dialog in tuple(self._auto_fit_owners):
            if isValid(dialog):
                dialog._run_events.flush()

    def save_project(
        self, project: ProjectState | None = None, *, save_as: bool = False
    ) -> bool:
        """Save the selected Project's committed state at its document path."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        project = project if project is not None else self.workspace.current_project
        if project is None or project not in self.workspace.projects:
            return False
        self._flush_project_run_events()
        if (
            project is self._open_project
            and self._mask_draft is not None
            and self._mask_draft.is_dirty
        ):
            choice = choose_dialog(
                self,
                "Unapplied Mask Changes",
                "Save the Mask changes before saving this Project?",
                (
                    DialogChoice("Save Mask and Project", "both", default=True),
                    DialogChoice("Save Project Only", "project"),
                    DialogChoice("Cancel", "cancel"),
                ),
                cancel_value="cancel",
            )
            self._flush_project_run_events()
            if choice == "cancel" or (choice == "both" and not self.save_mask_task()):
                return False
        path = self._project_paths.get(project)
        if save_as or path is None:
            path = self._choose_project_destination(project)
            self._flush_project_run_events()
            if path is None:
                return False
        try:
            path = path.absolute()
            existing = self._project_at_path(path)
            if existing is not None and existing is not project:
                raise ValueError(f"This file is already open as “{existing.name}”.")
            with busy_feedback(self, "Saving Project…"):
                contents = self._project_contents(project)
                save_project(path.resolve(), contents.document())
        except (ValueError, OSError, RuntimeError) as error:
            show_message_dialog(self, "Save Project Failed", display_file_error(error))
            return False
        self._saved_projects[project] = contents
        self._project_paths[project] = path
        self._refresh_project_modified()
        self._remember_project_path(path)
        return True

    def _maybe_save_project(self, project: ProjectState) -> bool:
        if not self._project_is_modified(project):
            return True
        choice = choose_dialog(
            self,
            f"Do you want to save the changes to “{project.name}”?",
            "Your changes will be lost if you don't save them.",
            (
                DialogChoice("Save", "save", default=True),
                DialogChoice("Don't Save", "discard", destructive=True),
                DialogChoice("Cancel", "cancel"),
            ),
            cancel_value="cancel",
        )
        self._flush_project_run_events()
        if choice == "save":
            return self.save_project(project)
        return choice == "discard"

    def _workflow_project_for(self, project: ProjectState) -> WorkflowProject:
        """Synchronize small GUI identity state into the immutable workflow Project."""

        workflow = self._workflow_projects.get(project)
        if workflow is None:
            workflow = create_project(project.name)
        states = {state.workflow_dataset_id: state for state in project.datasets}
        # Explicit removal owns deletion. Some workflow Resolutions have no row.
        for reference in workflow.datasets:
            state = states.pop(reference.dataset_id, None)
            if state is not None and reference.dataset is not state.dataset:
                workflow, _ = replace_project_dataset(
                    workflow,
                    reference,
                    state.dataset,
                )
        added_states = tuple(states.values())
        for state in added_states:
            workflow, _ = add_project_dataset(
                workflow,
                state.dataset,
                dataset_id=state.workflow_dataset_id,
            )
        # A selection enters workflow state only with a newly added dataset or an
        # explicit mask-baseline update. Dataset replacement owns preservation or
        # invalidation; recommitting GUI-rebound state here would resurrect a
        # selection intentionally invalidated by unit/scientific replacement.
        for state in added_states:
            reference = self._workflow_dataset(workflow, state)
            selection = None if state.auto_mask is None else state.auto_mask.selection
            if (
                reference.dataset.role is SpectrumRole.SAMPLE
                and selection is not None
                and selection.dataset is reference.dataset
            ):
                workflow = commit_fitting_selection(workflow, reference, selection)
        self._workflow_projects[project] = workflow
        return workflow

    def _manual_context_uses_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> bool:
        """Return whether a dataset participates in the open Manual context."""

        if self._manual_owner is None or self._manual_owner[0] is not project:
            return False
        sample_id = self._manual_owner[1]
        if dataset.workflow_dataset_id == sample_id:
            return True
        workflow = self._workflow_projects.get(project)
        return workflow is not None and any(
            item.sample_id == sample_id
            and item.resolution_id == dataset.workflow_dataset_id
            for item in workflow.resolution_associations
        )

    def _manual_sessions_using_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> tuple[ManualFitSession, ...]:
        """Return retained Sample sessions scientifically using one dataset."""

        workflow = self._workflow_projects.get(project)
        associated_sample_ids = (
            set()
            if workflow is None
            else {
                item.sample_id
                for item in workflow.resolution_associations
                if item.resolution_id == dataset.workflow_dataset_id
            }
        )
        associated_sample_ids.add(dataset.workflow_dataset_id)
        return tuple(
            session
            for owner, session in self._manual_sessions.items()
            if owner[0] is project and owner[1] in associated_sample_ids
        )

    def _dataset_fitting_started(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> bool:
        """Return whether any Group has a model in the Sample's retained draft."""

        session = self._manual_sessions.get(
            (project, dataset.workflow_dataset_id),
        )
        return (
            session is not None
            and session.draft_available
            and any(setup.model is not None for setup in session.draft.setups)
        )

    def _store_open_sample_view_state(self) -> None:
        """Retain current display-only state under stable Sample identity."""

        if (
            self._open_project is None
            or self._open_dataset is None
            or self._open_dataset.dataset.role is not SpectrumRole.SAMPLE
        ):
            return
        owner = (
            self._open_project,
            self._open_dataset.workflow_dataset_id,
        )
        session = self._sample_view_sessions.setdefault(owner, SampleViewSession())
        session.group_index = self.dataset_view.current_group_index
        session.y_scale = self.dataset_view.y_scale
        session.heatmap_scale = self.dataset_view.heatmap_scale

    def _on_sample_group_changed(self, group_index: int) -> None:
        """Write through Group navigation independently of fitting state."""

        session = self._open_sample_view_session()
        if session is not None:
            session.group_index = group_index

    def _on_y_scale_changed(self, scale: str) -> None:
        """Write through one display-only scale change to the open Sample session."""

        session = self._open_sample_view_session()
        if session is not None:
            session.y_scale = scale

    def _on_heatmap_scale_changed(self, scale: str) -> None:
        """Write through one overview color-scale change to its Sample session."""

        session = self._open_sample_view_session()
        if session is not None:
            session.heatmap_scale = scale

    def _open_sample_view_session(self) -> SampleViewSession | None:
        if (
            self._open_project is None
            or self._open_dataset is None
            or self._open_dataset.dataset.role is not SpectrumRole.SAMPLE
        ):
            return None
        owner = (self._open_project, self._open_dataset.workflow_dataset_id)
        return self._sample_view_sessions.setdefault(owner, SampleViewSession())

    def _commit_explicit_fitting_selection(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> None:
        """Commit only a newly produced AutoMask/Mask baseline."""

        workflow = self._workflow_project_for(project)
        reference = self._workflow_dataset(workflow, dataset)
        selection = None if dataset.auto_mask is None else dataset.auto_mask.selection
        if (
            reference.dataset.role is SpectrumRole.SAMPLE
            and selection is not None
            and selection.dataset is reference.dataset
        ):
            self._workflow_projects[project] = commit_fitting_selection(
                workflow,
                reference,
                selection,
            )

    @staticmethod
    def _workflow_dataset(
        workflow: WorkflowProject,
        state: DatasetState,
    ) -> ProjectDataset:
        """Resolve a stable GUI dataset identity through the public workflow Project."""

        return next(
            item
            for item in workflow.datasets
            if item.dataset_id == state.workflow_dataset_id
        )

    def import_data(
        self,
        path: str | Path,
        *,
        project: ProjectState | None = None,
    ) -> DatasetState:
        """Import ordinary Data through the core without opening it."""

        target_project = project or self.workspace.current_project
        if target_project is None:
            raise RuntimeError("create or select a Project before importing data")
        source_path = Path(path)
        dataset = self._import_reduced_dataset(source_path)
        return self.workspace.add_dataset(
            target_project,
            dataset,
            source_path=source_path,
        )

    def import_paths(
        self,
        paths: tuple[str | Path, ...],
        *,
        project: ProjectState | None = None,
    ) -> ImportBatchResult:
        """Import every selected source, retaining successful files on failures."""

        target_project = project or self.workspace.current_project
        if target_project is None:
            raise RuntimeError("select a Project before importing data")
        imported: list[DatasetState] = []
        q_methods: list[QMethodState] = []
        failures: list[ImportBatchFailure] = []
        for source in paths:
            path = Path(source)
            try:
                imported_dataset, imported_method = self._route_import_path(
                    path,
                    target_project,
                )
                if imported_dataset is not None:
                    imported.append(imported_dataset)
                if imported_method is not None:
                    q_methods.append(imported_method)
            except ImportValidationError as error:
                failures.append(
                    ImportBatchFailure(
                        path,
                        _format_import_diagnostics(error.diagnostics),
                    ),
                )
            except OSError as error:
                failures.append(ImportBatchFailure(path, display_file_error(error)))
        return ImportBatchResult(tuple(imported), tuple(failures), tuple(q_methods))

    def _route_import_path(
        self,
        path: Path,
        project: ProjectState,
    ) -> tuple[DatasetState | None, QMethodState | None]:
        """Route a file only after supported parsers establish its content type."""

        reduced_dataset = None
        reduced_error: ImportValidationError | None = None
        try:
            reduced_dataset = self._import_reduced_dataset(path)
        except ImportValidationError as error:
            reduced_error = error
        dave_result = None
        dave_error: ImportValidationError | None = None
        try:
            dave_result = parse_dave_q_bins(path)
        except ImportValidationError as error:
            dave_error = error
        if reduced_dataset is not None and dave_result is not None:
            raise ImportValidationError(
                (
                    ImportDiagnostic(
                        code="gui_import_ambiguous_type",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "File is valid as both reduced data and DAVE Q-bin "
                            "parameters; choose an explicit import path."
                        ),
                    ),
                ),
            )
        if dave_result is not None:
            method = self.workspace.save_q_method(
                project,
                dave_result.q_bins,
                name=path.stem or None,
            )
            return None, method
        if reduced_dataset is not None:
            return (
                self.workspace.add_dataset(
                    project,
                    reduced_dataset,
                    source_path=path,
                ),
                None,
            )
        if reduced_error is not None:
            raise reduced_error
        if dave_error is not None:
            raise dave_error
        raise OSError("no supported importer accepted the selected file")

    @staticmethod
    def _import_reduced_dataset(path: Path) -> ReducedDataset:
        """Use one metadata default policy for direct and batch GUI imports."""

        return import_reduced_data(
            path,
            role=SpectrumRole.SAMPLE,
            intensity_unit="arb. unit",
            uncertainty_unit="arb. unit",
        )

    def open_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
        *,
        mask_task_decision: str | None = None,
    ) -> bool:
        """Open an imported Workspace dataset, or preserve an exact open match."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked() and (
            project is not self._open_project or dataset is not self._open_dataset
        ):
            return False
        self.workspace.validate_dataset_membership(project, dataset)
        if project is self._open_project and dataset is self._open_dataset:
            return True
        if (
            project is not self._open_project or dataset is not self._open_dataset
        ) and not self._resolve_mask_task_transition(mask_task_decision):
            return False
        self._store_open_sample_view_state()
        self._deactivate_manual_fit()
        editor = self.dataset_view.q_editor
        if self._open_project is not None and self._open_dataset is not None:
            current_owner = (self._open_project, self._open_dataset.workflow_dataset_id)
            if editor.dataset is self._open_dataset.dataset:
                draft = editor.capture_draft()
                if draft is not None:
                    self._q_drafts[current_owner] = draft
        owner = (project, dataset.workflow_dataset_id)
        view_session = (
            self._sample_view_sessions.setdefault(owner, SampleViewSession())
            if dataset.dataset.role is SpectrumRole.SAMPLE
            else None
        )
        self._open_project = project
        self._open_dataset = dataset
        self.dataset_view.open_dataset(
            dataset.dataset,
            overview_source=self._preserved_q_sources.get(owner),
            group_index=0 if view_session is None else view_session.group_index,
            y_scale="linear" if view_session is None else view_session.y_scale,
            heatmap_scale=(
                "linear" if view_session is None else view_session.heatmap_scale
            ),
            q_draft=None if editor.isHidden() else self._q_drafts.pop(owner, None),
        )
        if not editor.isHidden():
            editor.set_available_methods(
                tuple((method.name, method.q_bins) for method in project.q_methods)
            )
        self.dataset_view.set_selection(
            None if dataset.auto_mask is None else dataset.auto_mask.selection,
            preserve_view=False,
        )
        self.dataset_view.set_mask_edit_available(dataset.mask_editable)
        self.workspace.set_active_dataset(project, dataset)
        self.set_scientific_figure_visible(True)
        self.edit_mask_action.setEnabled(
            dataset.mask_editable and not self._fit_all_q_mutation_blocked()
        )
        self._sync_manual_fit_entry()
        self._refresh_context_label()
        self._refresh_inspector_context()
        session = self._manual_sessions.get(owner)
        if session is not None and session.draft_available:
            session.group_index = self.dataset_view.current_group_index
            self._activate_manual_session(session)
        else:
            self._refresh_result_status_projection()
        self.dataset_view.recompute_spectrum_y_view()
        return True

    def _open_workspace_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> None:
        """Restore the last active item, then Best, save order, or raw data."""

        if self.open_dataset(project, dataset):
            session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
            if session is not None and session.draft_available:
                self._default_result_view(session)
                self._refresh_manual_fit()
                self.dataset_view.recompute_spectrum_y_view()

    def show_q_rebin(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
    ) -> QRebinDialog | None:
        """Open one modal, preview-first Q-rebin task for the selected Sample."""

        if self._fit_all_q_mutation_blocked():
            return None

        if self.q_rebin_dialog is not None:
            self.q_rebin_dialog.raise_()
            self.q_rebin_dialog.activateWindow()
            return self.q_rebin_dialog
        target_project, target_dataset = self._editing_target(project, dataset)
        if (
            target_project is None
            or target_dataset is None
            or target_dataset.dataset.role is not SpectrumRole.SAMPLE
        ):
            return None
        if (
            target_project is not self._open_project
            or target_dataset is not self._open_dataset
        ) and not self.open_dataset(target_project, target_dataset):
            return None
        workflow = self._workflow_project_for(target_project)
        sample = self._workflow_dataset(workflow, target_dataset)
        resolution = applied_resolution(workflow, sample)
        preserved_sample = self._preserved_q_sources.get(
            (target_project, sample.dataset_id),
            sample.dataset,
        )
        preserved_resolution = (
            None
            if resolution is None
            else self._preserved_q_sources.get(
                (target_project, resolution.dataset_id),
                resolution.dataset,
            )
        )
        dialog = QRebinDialog(
            workflow,
            sample,
            sample_name=target_dataset.name,
            preserved_sample=preserved_sample,
            preserved_resolution=preserved_resolution,
            resolution_name=(
                None
                if resolution is None
                else self._dataset_name_for_workflow_id(
                    target_project,
                    resolution.dataset_id,
                )
            ),
            apply_handler=lambda preview: self._apply_q_rebin_preview(
                target_project,
                target_dataset,
                preview,
            ),
            parent=self,
        )
        self.q_rebin_dialog = dialog
        dialog.finished.connect(lambda _result: self._q_rebin_finished(dialog))
        dialog.open()
        return dialog

    def _q_rebin_finished(self, dialog: QRebinDialog) -> None:
        if self.q_rebin_dialog is dialog:
            self.q_rebin_dialog = None

    def _apply_q_rebin_preview(
        self,
        project: ProjectState,
        sample_state: DatasetState,
        preview: QRebinPreview,
    ) -> bool:
        """Adopt one already-validated workflow transaction without replaying it."""

        if self._fit_all_q_mutation_blocked():
            return False

        if (
            project is self._open_project
            and sample_state is self._open_dataset
            and not self._resolve_mask_task_transition()
        ):
            return False
        if project is self._open_project and sample_state is not self._open_dataset:
            return False
        if project is self._open_project and self._open_dataset is not None:
            sample_state = self._open_dataset
        if sample_state not in project.datasets:
            return False
        if self._workflow_projects.get(project) is None:
            return False
        visible_resolution = (
            None
            if preview.resolution is None
            else next(
                (
                    state
                    for state in project.datasets
                    if state.workflow_dataset_id == preview.resolution.dataset_id
                ),
                None,
            )
        )

        def publish_workflow() -> None:
            self._workflow_projects[project] = preview.workflow
            self._preserved_q_sources.setdefault(
                (project, preview.sample.dataset_id), preview.sample_source
            )
            if preview.resolution is not None and preview.resolution_source is not None:
                self._preserved_q_sources.setdefault(
                    (project, preview.resolution.dataset_id), preview.resolution_source
                )

        transaction = self.workspace.apply_q_rebin_transaction(
            project,
            sample_state,
            preview.sample.dataset,
            resolution=visible_resolution,
            rebinned_resolution=(
                None
                if visible_resolution is None or preview.resolution is None
                else preview.resolution.dataset
            ),
            before_publish=publish_workflow,
        )
        if transaction is None:
            return False
        current_sample, _current_resolution = transaction
        view_session = self._sample_view_sessions.setdefault(
            (project, current_sample.workflow_dataset_id),
            SampleViewSession(),
        )
        view_session.group_index = (
            self.dataset_view.current_group_index
            if project is self._open_project and current_sample is self._open_dataset
            else 0
        )
        self._commit_explicit_fitting_selection(project, current_sample)
        self._sync_manual_fit_entry()
        return True

    def show_manual_fit(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
    ) -> None:
        """Open group-local Fitting Parameters without requiring a Resolution."""

        if self._fit_all_q_mutation_blocked():
            return
        target_project, target_dataset = self._editing_target(project, dataset)
        if target_project is None or target_dataset is None:
            return
        if (
            target_project is not self._open_project
            or target_dataset is not self._open_dataset
        ) and not self.open_dataset(target_project, target_dataset):
            return
        owner = (target_project, target_dataset.workflow_dataset_id)
        workflow = self._workflow_project_for(target_project)
        session = self._manual_sessions.get(owner)
        if session is None or not session.draft_available:
            try:
                draft = open_manual_fit_draft(
                    workflow,
                    self._workflow_dataset(workflow, target_dataset),
                )
            except WorkflowError as error:
                self._sync_manual_fit_entry()
                self._show_workflow_error("Fitting Parameters", error)
                return
            if session is None:
                session = ManualFitSession(
                    owner,
                    draft,
                    self.dataset_view.current_group_index,
                    opened_for_editing=True,
                )
                self._manual_sessions[owner] = session
            else:
                session.resume(draft)
                session.group_index = self.dataset_view.current_group_index
                session.execution_by_group.clear()
                session.draft_available = True
            self.manual_fit_editor.reset_result_disclosure()
            self._manual_inspector_minimum_width = INSPECTOR_BASE_MINIMUM_WIDTH
        self._activate_manual_session(session, expand=True)

    def show_auto_fit(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
    ) -> None:
        """Evaluate and explicitly adopt one candidate for the current Group."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        target_project, target_dataset = self._editing_target(project, dataset)
        if target_project is None or target_dataset is None:
            return
        if not self._auto_fit_entry_for(target_project, target_dataset)[0]:
            return
        if (
            target_project is not self._open_project
            or target_dataset is not self._open_dataset
        ) and not self.open_dataset(target_project, target_dataset):
            return
        owner = (target_project, target_dataset.workflow_dataset_id)
        workflow = self._workflow_project_for(target_project)
        session = self._manual_sessions.get(owner)
        try:
            draft = (
                session.draft
                if session is not None and session.draft_available
                else open_manual_fit_draft(
                    workflow,
                    self._workflow_dataset(workflow, target_dataset),
                )
            )
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                outcome = run_single_q_auto_fit(
                    workflow,
                    draft,
                    self.dataset_view.current_group_index,
                )
            finally:
                QApplication.restoreOverrideCursor()
        except WorkflowError as error:
            self._show_workflow_error("AutoFit", error)
            return
        except (FittingError, ValueError) as error:
            show_message_dialog(self, "AutoFit", str(error))
            return

        dialog = self._create_auto_fit_dialog(
            target_project, target_dataset, workflow, draft, outcome
        )
        try:
            dialog.exec()
        finally:
            dialog.dispose_after_execution()

    def _create_auto_fit_dialog(
        self,
        project: ProjectState,
        dataset: DatasetState,
        workflow: WorkflowProject,
        draft: ManualFitDraft,
        outcome: SingleQAutoFitOutcome,
    ) -> AutoFitCandidateDialog:
        owner = (project, dataset.workflow_dataset_id)
        dialog = AutoFitCandidateDialog(
            outcome,
            self,
            project=workflow,
            draft=draft,
        )
        dialog.finalization_requested.connect(
            lambda action, selections: self._finalize_auto_fit(
                dialog, owner, draft, action, selections
            )
        )
        self._auto_fit_owners[dialog] = project
        dialog.destroyed.connect(lambda: self._auto_fit_owners.pop(dialog, None))
        dialog.running_changed.connect(self._sync_export_actions)
        return dialog

    def _finalize_auto_fit(
        self,
        dialog: AutoFitCandidateDialog,
        owner: tuple[ProjectState, str],
        original_draft: ManualFitDraft,
        action: str,
        selections: tuple[CandidateFitResult | AutoFitCandidateBranchResult, ...],
    ) -> None:
        """Validate all selections before atomically changing application state."""

        if self._fit_all_q_mutation_blocked() or dialog.is_running or not selections:
            return
        session = self._manual_sessions.get(owner)
        workspace = (
            FittingWorkspaceState() if session is None else session.result_workspace
        )
        if (
            action not in {"apply", "save"}
            or (
                action == "apply"
                and (
                    len(selections) != 1
                    or not isinstance(selections[0], CandidateFitResult)
                )
            )
            or (
                action == "save"
                and any(
                    not isinstance(item, AutoFitCandidateBranchResult)
                    for item in selections
                )
            )
        ):
            return
        names: tuple[str, ...] = ()
        if action == "save":
            taken = {entry.name for entry in workspace.saved_results}
            defaults: list[str] = []
            for item in selections:
                base = (
                    model_display_label(item.anchor_evidence.candidate)
                    if isinstance(item, AutoFitCandidateBranchResult)
                    else model_display_label(item.candidate)
                )
                name = base
                suffix = 1
                while name in taken:
                    name = f"{base} ({suffix})"
                    suffix += 1
                taken.add(name)
                defaults.append(name)
            naming = ResultNamesDialog(
                tuple(defaults),
                dialog,
                save_as=False,
            )
            try:
                if naming.exec() != QDialog.DialogCode.Accepted:
                    return
                names = naming.names
            finally:
                naming.deleteLater()
            if not all(name.strip() for name in names):
                return
        retired = session is not None and not session.draft_available
        draft = original_draft if session is None or retired else session.draft
        if retired:
            workspace, draft = fresh_analysis(workspace, draft, discard_untitled=True)
        active_copy = workspace.active_working_copy
        load_first = active_copy is None or not (
            active_copy.has_result or active_copy.has_draft_edits
        )
        workflow = self._workflow_project_for(owner[0])
        adoptions: list[
            ManualFitExecutionOutcome | ManualMultiQFitExecutionOutcome
        ] = []
        adoption: ManualFitExecutionOutcome | ManualMultiQFitExecutionOutcome
        try:
            if (
                self._open_project is not owner[0]
                or self._open_dataset is None
                or self._open_dataset.workflow_dataset_id != owner[1]
            ):
                raise WorkflowError(
                    (
                        WorkflowDiagnostic(
                            WorkflowDiagnosticCode.AUTO_FIT_CONTEXT_CHANGED,
                            DiagnosticSeverity.ERROR,
                            "the active Dataset changed after AutoFit; "
                            "run AutoFit again",
                        ),
                    )
                )
            for selection in selections:
                if action == "apply" and isinstance(
                    selection, AutoFitCandidateBranchResult
                ):
                    selection = selection.anchor_evidence
                if isinstance(selection, AutoFitCandidateBranchResult):
                    adoption = adopt_selected_auto_fit_branch(
                        workflow,
                        draft,
                        dialog.outcome,
                        selection,
                        center_group_id=f"center-{uuid4().hex}",
                    )
                else:
                    single_adoption = adopt_single_q_auto_fit_candidate(
                        workflow,
                        draft,
                        dialog.outcome,
                        selection,
                        group_index=dialog.outcome.group_index,
                    )
                    if not single_adoption.success:
                        raise WorkflowError(single_adoption.diagnostics)
                    adoption = single_adoption
                adoptions.append(adoption)
            if action == "save":
                first_saved_index = len(workspace.saved_results)
                for name, adoption in zip(names, adoptions, strict=True):
                    assert adoption.snapshot is not None
                    workspace = append_saved_result(workspace, name, adoption.snapshot)
                if load_first:
                    workspace, _projected = load_saved_result(
                        workspace, draft, workspace.saved_results[first_saved_index]
                    )
            else:
                adoption = adoptions[0]
                assert adoption.snapshot is not None
                adopt_current = (
                    set_current_result
                    if isinstance(adoption, ManualMultiQFitExecutionOutcome)
                    else replace_current_q_result
                )
                workspace = adopt_current(
                    workspace,
                    adoption.snapshot,
                    draft=adoption.adopted_draft,
                )
        except WorkflowError as error:
            self._show_workflow_error("AutoFit", error)
            return
        except (FittingError, ValueError) as error:
            show_message_dialog(self, "AutoFit", str(error))
            return
        if session is None:
            session = ManualFitSession(
                owner, original_draft, dialog.outcome.group_index
            )
            self._manual_sessions[owner] = session
        if (action != "save" or load_first) and session is self._active_manual_session:
            self._discard_pending_manual_interaction()
        if retired:
            session._template = draft
            session.draft_available = True
            session.execution_by_group.clear()
        session.result_workspace = workspace
        if action == "save":
            self.workspace.refresh_dataset_analysis(owner[0])
            if load_first:
                session.execution_by_group.clear()
                self._activate_manual_session(session)
            self._refresh_manual_result_actions()
            dialog.accept()
            return
        adoption = adoptions[0]
        assert adoption.adopted_draft is not None and adoption.snapshot is not None
        self._discard_pending_manual_interaction()
        session.draft = adoption.adopted_draft
        session.group_index = dialog.outcome.group_index
        assert workspace.current is not None
        self._project_current_snapshot(
            session, workspace.current, group_indices=(dialog.outcome.group_index,)
        )
        self._activate_manual_session(session, expand=True)
        dialog.accept()

    def _activate_manual_session(
        self,
        session: ManualFitSession,
        *,
        expand: bool = False,
    ) -> None:
        """Bind one retained Sample session to the current editor and plot view."""

        if self._active_manual_session is not session:
            self._discard_pending_manual_interaction()
        self._active_manual_session = session
        session.context_for = lambda index: self._manual_context(session, index)
        self.set_inspector_visible(True)
        self.manual_fit_editor.show()
        self.manual_fit_editor.set_expanded(True if expand else session.editor_expanded)
        self.manual_fit_editor.result_toggle_button.setChecked(
            session.result_expanded,
        )
        self._set_manual_inspector_mode(True)
        self._sync_manual_fit_entry()
        self._refresh_manual_fit()

    def _deactivate_manual_fit(self, *, discard_session: bool = False) -> None:
        """Unbind the active editor while optionally deleting its Sample session."""

        session = self._active_manual_session
        if session is None:
            return
        if (
            self._open_project is session.owner[0]
            and self._open_dataset is not None
            and self._open_dataset.workflow_dataset_id == session.owner[1]
        ):
            session.group_index = self.dataset_view.current_group_index
        session.editor_expanded = self.manual_fit_editor.collapse_button.isChecked()
        session.result_expanded = (
            self.manual_fit_editor.result_toggle_button.isChecked()
        )
        self._discard_pending_manual_interaction()
        self._manual_preview = None
        self.dataset_view.set_manual_preview(None)
        self.dataset_view.set_manual_fit_result(None)
        self._active_manual_session = None
        if discard_session:
            self._manual_sessions.pop(session.owner, None)
        if hasattr(self, "manual_fit_editor"):
            self.manual_fit_editor.hide()
            self._manual_inspector_minimum_width = INSPECTOR_BASE_MINIMUM_WIDTH
            self._set_manual_inspector_mode(False)
            self._sync_manual_fit_entry()
            self._refresh_inspector_context()
        self.workspace.refresh_dataset_analysis(session.owner[0])

    def close_manual_fit(self, *, discard_session: bool = False) -> None:
        """Hide the local editor without losing its Sample working state."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        self._deactivate_manual_fit(discard_session=discard_session)

    def apply_resolution_for_sample(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
        resolution: DatasetState | None = None,
        *,
        replace_confirmed: bool | None = None,
    ) -> bool:
        """Associate one selected Resolution through the transactional workflow seam."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return False

        target_project, target_dataset = self._editing_target(project, dataset)
        if (
            target_project is None
            or target_dataset is None
            or target_dataset.dataset.role is not SpectrumRole.SAMPLE
        ):
            return False
        candidates = tuple(
            item
            for item in target_project.datasets
            if item.dataset.role is SpectrumRole.RESOLUTION
        )
        candidate = resolution
        if candidate is None:
            if not candidates:
                show_message_dialog(
                    self,
                    "Apply Resolution",
                    "Add or mark a reduced dataset as Resolution first.",
                )
                return False
            names = tuple(item.name for item in candidates)
            choice = choose_resolution(self, names)
            if choice is None:
                return False
            candidate = candidates[choice]
        if candidate not in candidates:
            return False
        workflow = self._workflow_project_for(target_project)
        sample_reference = self._workflow_dataset(workflow, target_dataset)
        resolution_reference = self._workflow_dataset(workflow, candidate)
        preflight = preflight_apply_resolution(
            workflow,
            sample_reference,
            resolution_reference,
        )
        confirmed = bool(replace_confirmed)
        if preflight.replacement_confirmation_required and replace_confirmed is None:
            existing = self._dataset_name_for_workflow_id(
                target_project,
                preflight.existing_resolution.dataset_id
                if preflight.existing_resolution is not None
                else "",
            )
            confirmed = confirm_dialog(
                self,
                "Replace Resolution",
                f"{existing} is currently applied. Replace it with {candidate.name}?",
                accept_text="Replace Resolution",
            )
        if preflight.replacement_confirmation_required and not confirmed:
            return False
        try:
            updated_workflow = apply_resolution(
                workflow,
                sample_reference,
                resolution_reference,
                replace_confirmed=confirmed,
            )
        except WorkflowError as error:
            self._show_workflow_error("Apply Resolution", error)
            return False
        replayed = applied_resolution(updated_workflow, sample_reference)
        synchronized_resolution = None
        if replayed is not None and replayed.dataset is not candidate.dataset:
            if replayed.dataset_id == candidate.workflow_dataset_id:
                synchronized_resolution = (
                    self.workspace.synchronize_replayed_resolution(
                        target_project,
                        candidate,
                        replayed.dataset,
                    )
                )
            self._preserved_q_sources.setdefault(
                (target_project, replayed.dataset_id),
                self._preserved_q_sources.get(
                    (target_project, candidate.workflow_dataset_id),
                    candidate.dataset,
                ),
            )
        association_changed = (
            updated_workflow.resolution_associations != workflow.resolution_associations
        )
        if association_changed and self._manual_owner == (
            target_project,
            target_dataset.workflow_dataset_id,
        ):
            self._discard_pending_manual_interaction()
        self._workflow_projects[target_project] = updated_workflow
        if synchronized_resolution is not None:
            self.workspace.dataset_updated.emit(
                target_project,
                candidate,
                synchronized_resolution,
            )
        target_session = self._manual_sessions.get(
            (
                target_project,
                target_dataset.workflow_dataset_id,
            )
        )
        if association_changed and target_session is not None:
            self._invalidate_manual_session(target_session)
        self._sync_manual_fit_entry()
        self._refresh_inspector_context()
        self._refresh_manual_fit()
        return True

    def _invalidate_manual_session(
        self,
        session: ManualFitSession,
        group_indices: Iterable[int] | None = None,
        *,
        retain_fit_result: bool = False,
    ) -> None:
        """Mark the affected Groups in one retained Sample session stale."""

        if not session.draft_available:
            return

        targets = (
            range(len(session.draft.setups)) if group_indices is None else group_indices
        )
        for group_index in targets:
            execution = session.execution_state(group_index)
            if not retain_fit_result:
                execution.overlay_hidden = (
                    session.display_status(group_index)
                    is not ResultDisplayStatus.FITTED_CURRENT
                )
                execution.diagnostics = ()
        # Working-Method edits invalidate the editable per-Group projection only.
        # Current and Saved Results are immutable application lifecycle state.

    def _approve_dataset_replacement(
        self, project: ProjectState, previous: DatasetState, replacement: ReducedDataset
    ) -> bool:
        """Veto a retiring replacement before Workspace/workflow publication."""

        retires = previous.dataset.role is SpectrumRole.SAMPLE and (
            replacement.role is not SpectrumRole.SAMPLE
            or len(previous.dataset.spectra) != len(replacement.spectra)
        )
        if retires:
            if self._fit_all_q_mutation_blocked():
                return False
            session = self._manual_sessions.get((project, previous.workflow_dataset_id))
            if session is not None and not self._resolve_untitled(session):
                return False
        if self._open_project is project and self._open_dataset is previous:
            if replacement is previous.dataset:
                self.dataset_view.cancel_active_mask_gesture()
            else:
                self.dataset_view.cancel_canvas_gestures()
        if self._manual_context_uses_dataset(project, previous):
            self._discard_pending_manual_interaction()
        return True

    def _retire_manual_editing(self, session: ManualFitSession) -> None:
        """Retire a preflight-approved draft; notifications cannot offer a veto."""

        if session is self._active_manual_session:
            self._discard_pending_manual_interaction()
        session.result_workspace, _draft = fresh_analysis(
            session.result_workspace, session.draft, discard_untitled=True
        )
        session.draft = _draft
        session.draft_available = False
        session.execution_by_group.clear()
        if session is self._active_manual_session:
            self._deactivate_manual_fit()

    def _invalidate_manual_fit(self, *, retain_fit_result: bool = False) -> None:
        """Mark working edits stale, optionally retaining last fitted evidence."""

        if self._active_manual_session is not None:
            self._invalidate_manual_session(
                self._active_manual_session,
                (self.dataset_view.current_group_index,),
                retain_fit_result=retain_fit_result,
            )

    def _run_manual_fit(self) -> None:
        """Run and atomically adopt one group through the public workflow seam."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        if (
            self._fit_all_q_mutation_blocked()
            or (self._mask_draft is not None and self._mask_draft.is_dirty)
            or self._manual_fit_lifecycle is ManualFitLifecycle.FITTING
            or self._manual_draft is None
            or self._open_project is None
        ):
            return
        self._discard_pending_manual_interaction()
        with self.manual_fit_editor.batch_refresh():
            self._manual_fit_lifecycle = ManualFitLifecycle.FITTING
            self._manual_execution_diagnostics = ()
            self.manual_fit_editor.show_fitting()
            try:
                with busy_feedback(self, "Fitting…"):
                    workflow = self._workflow_project_for(self._open_project)
                    outcome = run_and_adopt_manual_fit(
                        workflow,
                        self._manual_draft,
                        self.dataset_view.current_group_index,
                    )
                    self._manual_execution_diagnostics = outcome.diagnostics
                    if outcome.success:
                        assert outcome.adopted_draft is not None
                        assert outcome.fit_result is not None
                        assert outcome.snapshot is not None
                        self._manual_draft = outcome.adopted_draft
                        session = self._active_manual_session
                        assert session is not None
                        session.result_workspace = replace_current_q_result(
                            session.result_workspace,
                            outcome.snapshot,
                            draft=outcome.adopted_draft,
                        )
                        assert session.result_workspace.current is not None
                        self._project_current_snapshot(
                            session,
                            session.result_workspace.current,
                            outcome.diagnostics,
                            group_indices=(self.dataset_view.current_group_index,),
                        )
            finally:
                self._manual_fit_lifecycle = ManualFitLifecycle.READY
                self._refresh_manual_fit()

    def _fit_all_q_available(self, session: ManualFitSession) -> bool:
        """Require the active authoritative Current Single-Q Result as anchor."""

        if (
            self._active_fit_all_q_generation is not None
            or self._fit_all_q_thread is not None
            or self._has_unresolved_fitting_context_draft()
        ):
            return False
        current = session.result_workspace.current_result
        if current is None:
            return False
        group_index = self.dataset_view.current_group_index
        current_fit = current.point(group_index).fit_result
        if current_fit is None:
            return False
        return (
            session.display_status(group_index) is ResultDisplayStatus.FITTED_CURRENT
            and current_fit.context_binding is not None
            and current_fit.context_binding.group_index == group_index
        )

    def _has_unresolved_fitting_context_draft(self) -> bool:
        """Keep worker inputs aligned with the scientific state visible in the GUI."""

        return (
            self._has_unsaved_mask_edits()
            or self._mask_boundary_preview_active
            or self.dataset_view.q_editor.has_unapplied_changes
        )

    def _fit_all_q_mutation_blocked(self) -> bool:
        """Return whether one captured Manual/scientific context owns execution."""

        return self._active_fit_all_q_generation is not None

    def _has_unsaved_mask_edits(self) -> bool:
        return self._mask_draft is not None and self._mask_draft.is_dirty

    def _set_fit_all_q_context_locked(self, locked: bool) -> None:
        """Disable the existing mutation entrances while a run owns its context."""

        self.manual_fit_editor.set_context_locked(locked)
        self.dataset_view.q_editor.setEnabled(not locked)
        self.mask_task_bar.setEnabled(not locked)
        self.dataset_view.set_mask_interaction_enabled(not locked)
        self.inspector_resolution_button.setEnabled(not locked)
        self._sync_manual_fit_entry()
        self.edit_mask_action.setEnabled(
            not locked
            and self._open_dataset is not None
            and self._open_dataset.mask_editable
        )

    def _fit_all_q_context_is_current(self, context: FitAllQRunContext) -> bool:
        """Verify exact application ownership before adopting worker evidence."""

        if self._active_manual_session is not context.session:
            return False
        if (
            self._open_project is not context.owner[0]
            or self._open_dataset is None
            or self._open_dataset.workflow_dataset_id != context.owner[1]
        ):
            return False
        if self._manual_sessions.get(context.owner) is not context.session:
            return False
        if context.session.draft is not context.draft:
            return False
        current = context.session.result_workspace.current_result
        if (
            current is None
            or current.point(context.anchor_group).fit_result is not context.anchor_fit
        ):
            return False
        dataset_state = next(
            (
                item
                for item in context.owner[0].datasets
                if item.workflow_dataset_id == context.owner[1]
            ),
            None,
        )
        if dataset_state is None or dataset_state.dataset is not context.dataset:
            return False
        selection = (
            None
            if dataset_state.auto_mask is None
            else dataset_state.auto_mask.selection
        )
        if selection is not context.selection:
            return False
        current_context = self._manual_context(context.session, context.anchor_group)
        return current_context is not None and fit_evidence_is_current(
            context.anchor_fit, current_context, context.anchor_group
        )

    def _show_fit_all_q(self) -> None:
        """Review the workflow's overwrite preview before starting the worker."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        session = self._active_manual_session
        if (
            session is None
            or self._open_project is None
            or self._open_dataset is None
            or not self._fit_all_q_available(session)
        ):
            return
        group_index = self.dataset_view.current_group_index
        draft = session.draft
        model = draft.setup(group_index).model
        current = session.result_workspace.current_result
        if model is None or current is None:
            return
        current_fit = current.point(group_index).fit_result
        if current_fit is None:
            return
        dataset = self._open_dataset.dataset
        if dataset.q_bins is None:
            return
        q_values = tuple(float(value) for value in dataset.q_bins.q_values)
        workflow = self._workflow_project_for(self._open_project)
        fit_excluded_groups: tuple[int, ...] = ()
        try:
            materialized = materialize_manual_setup(
                workflow,
                draft,
                group_index,
            )
        except WorkflowError as error:
            self._show_workflow_error("Fit to All Q", error)
            return
        spectrum = dataset.spectra[group_index]

        def preview(
            policy: MultiQConstraintTransferPolicy,
        ) -> tuple[TransferConflict, ...] | None:
            try:
                return preview_fit_all_q_transfer_conflicts(
                    workflow,
                    draft,
                    anchor_group_index=group_index,
                    policy=policy,
                    fit_excluded_groups=fit_excluded_groups,
                )
            except WorkflowError as error:
                self._show_workflow_error("Fit to All Q", error)
            except ValueError as error:
                show_message_dialog(dialog, "Fit to All Q", str(error))
            return None

        dialog = FitAllQTransferDialog(
            model,
            self,
            metadata=manual_parameter_metadata(
                materialized.fit_model,
                energy_unit=spectrum.energy_unit,
                intensity_unit=spectrum.intensity_unit,
            ),
            defaults=self._transfer_defaults,
            tie_slots=session.refresh_tie_slots(),
            preview_conflicts=preview,
            q_values=q_values,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            policy = dialog.transfer_policy()
        finally:
            dialog.deleteLater()
        if (
            self._active_manual_session is not session
            or session.draft is not draft
            or session.result_workspace.current_result is not current
            or self.dataset_view.current_group_index != group_index
        ):
            return
        current_context = self._manual_context(session, group_index)
        if current_context is None or not fit_evidence_is_current(
            current_fit, current_context, group_index
        ):
            return
        self._start_fit_all_q(
            session, current_fit, policy, fit_excluded_groups=fit_excluded_groups
        )

    def _start_fit_all_q(
        self,
        session: ManualFitSession,
        current_fit: FitResult,
        transfer_policy: MultiQConstraintTransferPolicy,
        *,
        fit_excluded_groups: tuple[int, ...] = (),
    ) -> None:
        """Start one generation-guarded Manual Multi-Q execution."""

        if (
            self._open_project is None
            or self._active_fit_all_q_generation is not None
            or self._fit_all_q_thread is not None
            or self._has_unresolved_fitting_context_draft()
        ):
            return
        self._discard_pending_manual_interaction()
        anchor = self.dataset_view.current_group_index
        self._fit_all_q_generation += 1
        generation = self._fit_all_q_generation
        cancel_event = Event()
        workflow = self._workflow_project_for(self._open_project)
        owner = session.owner
        dataset_state = next(
            item for item in owner[0].datasets if item.workflow_dataset_id == owner[1]
        )
        selection = (
            None
            if dataset_state.auto_mask is None
            else dataset_state.auto_mask.selection
        )
        worker = FitAllQWorker(
            workflow,
            session.draft,
            anchor,
            current_fit,
            transfer_policy,
            cancel_event,
            generation,
            fit_excluded_groups=fit_excluded_groups,
        )
        thread = QThread()
        worker.moveToThread(thread)
        worker.group_started.connect(self._on_fit_all_q_group_started)
        worker.progress.connect(self._on_fit_all_q_progress)
        worker.completed.connect(self._on_fit_all_q_completed)
        worker.failed.connect(self._on_fit_all_q_worker_failed)
        worker.completed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.started.connect(worker.run)
        thread.finished.connect(
            self._release_fit_all_q_thread, Qt.ConnectionType.QueuedConnection
        )
        self._active_fit_all_q_generation = generation
        self._fit_all_q_worker = worker
        self._fit_all_q_thread = thread
        self._fit_all_q_cancel_event = cancel_event
        self._fit_all_q_anchor_group = anchor
        self._fit_all_q_session = session
        self._fit_all_q_run_context = FitAllQRunContext(
            generation,
            session,
            owner,
            session.draft,
            anchor,
            current_fit,
            dataset_state.dataset,
            selection,
        )
        self._fit_all_q_live_statuses = list(self._result_fit_statuses(session))
        self._set_fit_all_q_context_locked(True)
        self.dataset_view.set_q_navigation_enabled(False)
        self.dataset_view.set_fit_statuses(
            tuple(self._fit_all_q_live_statuses),
        )
        self._refresh_manual_fit()
        thread.start()

    def _cancel_fit_all_q(self) -> None:
        self._fit_all_q_events.flush()
        if self._fit_all_q_cancel_event is not None:
            self._fit_all_q_cancel_event.set()

    def _on_fit_all_q_group_started(self, generation: int, group_index: int) -> None:
        if self._fit_all_q_events.defer(
            partial(self._on_fit_all_q_group_started, generation, group_index)
        ):
            return
        if generation != self._active_fit_all_q_generation:
            return
        statuses = self._fit_all_q_live_statuses
        if statuses is None:
            return
        if self._active_manual_session is self._fit_all_q_session:
            self.dataset_view.set_fit_statuses(
                tuple(statuses),
                processing_group_index=group_index,
            )

    def _on_fit_all_q_progress(
        self,
        generation: int,
        outcome: MultiQFitOutcome,
    ) -> None:
        if self._fit_all_q_events.defer(
            partial(self._on_fit_all_q_progress, generation, outcome)
        ):
            return
        if generation != self._active_fit_all_q_generation:
            return
        statuses = self._fit_all_q_live_statuses
        if statuses is None:
            return
        statuses[outcome.group_index] = outcome.status
        if self._active_manual_session is self._fit_all_q_session:
            self._fit_all_q_display_outcome = outcome
            self.dataset_view.set_fit_statuses(tuple(statuses))
            self.dataset_view.set_current_group(outcome.group_index, preserve_view=True)

    def _on_fit_all_q_completed(
        self,
        generation: int,
        outcome: ManualMultiQFitExecutionOutcome,
    ) -> None:
        if self._fit_all_q_events.defer(
            partial(self._on_fit_all_q_completed, generation, outcome)
        ):
            return
        if generation != self._active_fit_all_q_generation:
            return
        try:
            session = self._fit_all_q_session
            context = self._fit_all_q_run_context
            if (
                session is None
                or context is None
                or context.generation != generation
                or not self._fit_all_q_context_is_current(context)
            ):
                return
            if session is self._active_manual_session:
                self._discard_pending_manual_interaction()
            session.draft = outcome.adopted_draft
            session.result_workspace = set_current_result(
                session.result_workspace, outcome.snapshot, draft=outcome.adopted_draft
            )
            self._project_current_snapshot(session, outcome.snapshot)
        finally:
            self._finish_fit_all_q_run(generation)

    @Slot(int, object)
    def _on_fit_all_q_worker_failed(
        self, generation: int, failure: WorkerFailure
    ) -> None:
        failure.show_report()
        self._on_fit_all_q_failed(generation, failure)

    def _on_fit_all_q_failed(self, generation: int, failure: WorkerFailure) -> None:
        if self._fit_all_q_events.defer(
            partial(self._on_fit_all_q_failed, generation, failure)
        ):
            return
        if generation != self._active_fit_all_q_generation:
            return
        try:
            context = self._fit_all_q_run_context
            current = context is not None and self._fit_all_q_context_is_current(
                context
            )
        finally:
            self._finish_fit_all_q_run(generation)
        if failure.report is None and current and not self._fit_all_q_close_pending:
            show_message_dialog(self, "Fit to All Q", failure.message)

    def _finish_fit_all_q_run(self, generation: int) -> None:
        """Restore the anchor and discard only this run's presentation state."""

        if generation != self._active_fit_all_q_generation:
            return
        anchor = self._fit_all_q_anchor_group
        run_session = self._fit_all_q_session
        self._active_fit_all_q_generation = None
        self._fit_all_q_cancel_event = None
        self._fit_all_q_anchor_group = None
        self._fit_all_q_session = None
        self._fit_all_q_run_context = None
        self._fit_all_q_live_statuses = None
        self._fit_all_q_display_outcome = None
        self._set_fit_all_q_context_locked(False)
        self.dataset_view.set_q_navigation_enabled(True)
        if (
            anchor is not None
            and self.dataset_view.dataset is not None
            and self._active_manual_session is run_session
        ):
            self.dataset_view.set_current_group(anchor, preserve_view=True)
        self._refresh_result_status_projection()
        self._refresh_manual_fit()

    @Slot()
    def _release_fit_all_q_thread(self) -> None:
        thread = self._fit_all_q_thread
        if thread is None:
            return
        thread.wait()
        self._fit_all_q_worker = None
        self._fit_all_q_thread = None
        try:
            self._sync_export_actions()
            self._refresh_manual_result_actions()
            if self._fit_all_q_close_pending:
                anchor = self._fit_all_q_anchor_group
                self._fit_all_q_cancel_event = None
                self._fit_all_q_anchor_group = None
                self._fit_all_q_session = None
                self._fit_all_q_run_context = None
                self.setEnabled(True)
                self._set_fit_all_q_context_locked(False)
                self.dataset_view.set_q_navigation_enabled(True)
                if anchor is not None:
                    self.dataset_view.set_current_group(anchor, preserve_view=True)
                self._refresh_manual_fit()
        finally:
            if self._fit_all_q_close_pending:
                self._fit_all_q_close_pending = False
                QTimer.singleShot(0, self.close)

    @staticmethod
    def _project_current_snapshot(
        session: ManualFitSession,
        snapshot: ResultSnapshot,
        diagnostics: tuple[WorkflowDiagnostic, ...] = (),
        *,
        group_indices: tuple[int, ...] | None = None,
    ) -> None:
        """Project execution evidence only when an issued snapshot becomes Current."""

        for point in snapshot.result.points:
            outcome = point.outcome
            if group_indices is not None and outcome.group_index not in group_indices:
                continue
            execution = session.execution_state(outcome.group_index)
            execution.running = False
            execution.overlay_hidden = False
            execution.diagnostics = ()

    def _save_manual_result(self) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        session = self._active_manual_session
        if session is None or session.result_workspace.current_result is None:
            return
        if session.result_workspace.current_saved_result_index is None:
            return
        session.result_workspace = save_current_result(session.result_workspace)
        self.workspace.refresh_dataset_analysis(session.owner[0])
        self._refresh_manual_fit()

    def _save_manual_result_as(self) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        session = self._active_manual_session
        if session is None or session.result_workspace.current_result is None:
            return
        name, accepted = self._prompt_result_name(session)
        name = name.strip()
        if not accepted or not name:
            return
        session.result_workspace = save_current_result_as(
            session.result_workspace,
            name,
        )
        self.workspace.refresh_dataset_analysis(session.owner[0])
        self._refresh_manual_fit()

    @staticmethod
    def _current_result_model_label(session: ManualFitSession) -> str:
        result = session.result_workspace.current_result
        if result is None:
            return ""
        current = result.point(session.group_index).fit_result
        if current is None:
            current = next(
                (point.fit_result for point in result.points if point.fit_result),
                None,
            )
        return "" if current is None else model_display_label(current.configuration)

    def _prompt_result_name(self, session: ManualFitSession) -> tuple[str, bool]:
        return QInputDialog.getText(
            self,
            "Save Result As",
            "Result name",
            QLineEdit.EchoMode.Normal,
            self._current_result_model_label(session),
        )

    def _workspace_saved_results(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> tuple[SavedFitResult, ...]:
        """Project only explicitly saved snapshots from their owning session."""

        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None:
            return ()
        return session.result_workspace.saved_results

    def _workspace_active_result(
        self, project: ProjectState, dataset: DatasetState
    ) -> SavedFitResult | None:
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        return (
            None
            if session is None
            else session.result_workspace.associated_saved_result
        )

    def _manual_context(
        self, session: ManualFitSession, group_index: int
    ) -> ManualFitContext | None:
        dataset = next(
            (
                item
                for item in session.owner[0].datasets
                if item.workflow_dataset_id == session.owner[1]
            ),
            None,
        )
        if dataset is None or dataset.dataset.role is not SpectrumRole.SAMPLE:
            return None
        workflow = self._workflow_project_for(session.owner[0])
        return resolve_manual_fit_context(
            workflow, self._workflow_dataset(workflow, dataset), group_index
        ).context

    def _resolve_untitled(self, session: ManualFitSession) -> bool:
        """Obtain explicit consent before replacing unsaved untitled work."""

        item = session.result_workspace.untitled
        if item is None or not (item.has_result or item.has_draft_edits):
            return True
        choices = [DialogChoice("Discard", "discard", destructive=True)]
        if item.has_result:
            choices.insert(0, DialogChoice("Save", "save"))
            label = self._current_result_model_label(session)
            detail = f" ({label})" if label else ""
            message = f"Save the Untitled Result{detail} before replacing it?"
        else:
            message = (
                "Discard the unfitted edits? Setups without a fit cannot be saved."
            )
        choice = choose_dialog(
            self,
            "Replace Untitled",
            message,
            (*choices, DialogChoice("Cancel", "cancel", default=True)),
            cancel_value="cancel",
        )
        if choice == "cancel":
            return False
        if choice == "save":
            name, accepted = self._prompt_result_name(session)
            if not accepted or not name.strip():
                return False
            session.result_workspace = save_current_result_as(
                session.result_workspace, name.strip()
            )
        return True

    def _resolve_result_close(
        self,
        sessions: tuple[ManualFitSession, ...],
    ) -> bool:
        """Resolve all affected in-memory work in one explicit close decision."""
        lines: list[str] = []
        for session in sessions:
            workspace = session.result_workspace
            pending = (*unsaved_result_items(workspace), *draft_edit_items(workspace))
            dataset_name = self._dataset_name_for_workflow_id(
                session.owner[0], session.owner[1]
            )
            seen: set[int] = set()
            for item in pending:
                if id(item) in seen:
                    continue
                seen.add(id(item))
                name = item.name if isinstance(item, SavedFitResult) else "Untitled"
                kinds = []
                if item.modified:
                    kinds.append("unsaved fit")
                if item.has_draft_edits:
                    kinds.append("unfitted edits")
                lines.append(f"{dataset_name} · {name} · {' / '.join(kinds)}")
        if not lines:
            return True
        message = "\n".join(lines)
        message += "\nUnfitted Untitled setups cannot be saved and will be discarded."
        choice = choose_dialog(
            self,
            "Close Results",
            message.strip(),
            (
                DialogChoice("Save All", "save"),
                DialogChoice("Discard", "discard", destructive=True),
                DialogChoice("Cancel", "cancel", default=True),
            ),
            cancel_value="cancel",
        )
        self._fit_all_q_events.flush()
        if choice != "save":
            return choice == "discard"
        try:
            return (
                self._save_result_items(
                    {
                        session: unsaved_result_items(session.result_workspace)
                        for session in sessions
                    },
                    refresh_after_dialog=True,
                )
                is not None
            )
        except ValueError as error:
            show_message_dialog(self, "Save All", str(error))
            return False

    def _save_result_items(
        self,
        selected: dict[ManualFitSession, tuple[ResultItem, ...]],
        *,
        refresh_after_dialog: bool = False,
    ) -> dict[int, SavedFitResult] | None:
        """Save selected working copies atomically, without opening saved entries."""

        untitled_sessions = tuple(
            session
            for session, items in selected.items()
            if any(item is session.result_workspace.untitled for item in items)
        )
        names: tuple[str, ...] = ()
        if untitled_sessions:
            naming = ResultNamesDialog(
                tuple(
                    self._dataset_name_for_workflow_id(*session.owner) + " · Untitled"
                    for session in untitled_sessions
                ),
                self,
            )
            try:
                accepted = naming.exec() == QDialog.DialogCode.Accepted
                names = naming.names
            finally:
                naming.deleteLater()
            self._fit_all_q_events.flush()
            if not accepted or not all(name.strip() for name in names):
                return None
        if refresh_after_dialog:
            selected = {
                session: unsaved_result_items(session.result_workspace)
                for session in selected
            }
        if self._fit_all_q_mutation_blocked():
            return None
        updates: list[tuple[ManualFitSession, FittingWorkspaceState]] = []
        replacements: dict[int, SavedFitResult] = {}
        for session, items in selected.items():
            if not items:
                continue
            workspace = session.result_workspace
            pending = unsaved_result_items(workspace)
            if not all(any(item is current for current in pending) for item in items):
                return None
            if session in untitled_sessions:
                old = workspace.untitled
                assert old is not None
                workspace = save_current_result_as(
                    workspace, names[untitled_sessions.index(session)].strip()
                )
                replacements[id(old)] = workspace.saved_results[-1]
            active_index = workspace.current_saved_result_index
            active_item, untitled = workspace.active_item, workspace.untitled
            for index, entry in enumerate(workspace.saved_results):
                if entry.modified_copy is None or not any(entry is i for i in items):
                    continue
                # Save without loading historical Q topology into the editor.
                workspace = save_current_result(
                    replace(workspace, active_item=entry, untitled=None)
                )
                replacements[id(entry)] = workspace.saved_results[index]
            workspace = replace(
                workspace,
                active_item=(
                    workspace.saved_results[active_index]
                    if active_index is not None
                    else active_item
                ),
                untitled=untitled,
            )
            updates.append((session, workspace))
        # Publish all saves before updating any dependent GUI presentation.
        for session, workspace in updates:
            session.result_workspace = workspace
        for session, _ in updates:
            self.workspace.refresh_dataset_analysis(session.owner[0])
        return replacements

    def _default_result_view(self, session: ManualFitSession) -> None:
        workspace = session.result_workspace
        if workspace.active_item is not None:
            return
        entry = workspace.best_saved_result or next(iter(workspace.saved_results), None)
        if entry is not None and entry.result.total_count == len(session.draft.setups):
            if session is self._active_manual_session:
                self._discard_pending_manual_interaction()
            session.result_workspace, _draft = load_saved_result(
                workspace, session.draft, entry
            )

    def _fresh_workspace_dataset(
        self, project: ProjectState, dataset: DatasetState
    ) -> None:
        if self._fit_all_q_mutation_blocked() or not self.open_dataset(
            project, dataset
        ):
            return
        if dataset.dataset.role is not SpectrumRole.SAMPLE:
            return
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None:
            self.show_manual_fit(project, dataset)
            session = self._active_manual_session
        if session is None or not self._resolve_untitled(session):
            return
        self._discard_pending_manual_interaction()
        session.result_workspace, _draft = fresh_analysis(
            session.result_workspace, session.draft, discard_untitled=True
        )
        session.execution_by_group.clear()
        self._activate_manual_session(session)

    def _open_saved_result(
        self,
        project: ProjectState,
        dataset: DatasetState,
        entry: SavedFitResult,
    ) -> None:
        """Load the saved entry's editable, cached working copy."""

        if self._fit_all_q_mutation_blocked():
            return
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None or not any(
            item is entry for item in session.result_workspace.saved_results
        ):
            return
        if dataset.dataset.role is not SpectrumRole.SAMPLE:
            show_message_dialog(
                self,
                "Open Saved Result",
                "Results can only be loaded for a Sample Dataset.",
            )
            return
        if entry.result.total_count != len(dataset.dataset.spectra):
            show_message_dialog(
                self,
                "Open Saved Result",
                "This Result has a different Q-group count and cannot be loaded.",
            )
            return
        if not self.open_dataset(project, dataset):
            return
        if not self._resolve_untitled(session):
            return
        self._discard_pending_manual_interaction()
        session.result_workspace, _draft = load_saved_result(
            session.result_workspace, session.draft, entry, discard_untitled=True
        )
        session.execution_by_group.clear()
        self._activate_manual_session(session)
        self.dataset_view.recompute_spectrum_y_view()

    def _rename_saved_result(
        self, project: ProjectState, dataset: DatasetState, entry: SavedFitResult
    ) -> None:
        session = self._saved_result_session(project, dataset, entry)
        if session is None:
            return
        name, accepted = QInputDialog.getText(
            self, "Rename Result", "Result name", text=entry.name
        )
        if (
            accepted
            and name.strip()
            and self._saved_result_session(project, dataset, entry) is session
        ):
            session.result_workspace = rename_saved_result(
                session.result_workspace, entry, name.strip()
            )
            self.workspace.refresh_dataset_analysis(project)
            self._refresh_parameter_viewer()

    def _best_saved_result(
        self, project: ProjectState, dataset: DatasetState, entry: SavedFitResult
    ) -> None:
        session = self._saved_result_session(project, dataset, entry)
        if session is None:
            return
        session.result_workspace = set_best_saved_result(
            session.result_workspace, None if entry.best else entry
        )
        self.workspace.refresh_dataset_analysis(project)

    def _revert_saved_result(
        self, project: ProjectState, dataset: DatasetState, entry: SavedFitResult
    ) -> None:
        if self._fit_all_q_mutation_blocked():
            return
        session = self._saved_result_session(project, dataset, entry)
        if session is None:
            return
        active = session.result_workspace.active_item is entry
        if active and session is self._active_manual_session:
            self._discard_pending_manual_interaction()
        session.result_workspace, _draft = revert_saved_result(
            session.result_workspace, session.draft, entry
        )
        if active:
            session.execution_by_group.clear()
        self.workspace.refresh_dataset_analysis(project)
        if self._active_manual_session is session:
            self._refresh_manual_fit()

    def _saved_result_session(
        self, project: ProjectState, dataset: DatasetState, entry: SavedFitResult
    ) -> ManualFitSession | None:
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        return (
            session
            if session is not None
            and any(item is entry for item in session.result_workspace.saved_results)
            else None
        )

    def _delete_saved_result(
        self, project: ProjectState, dataset: DatasetState, entry: SavedFitResult
    ) -> None:
        if self._fit_all_q_mutation_blocked():
            return
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None or not any(
            item is entry for item in session.result_workspace.saved_results
        ):
            return
        if not confirm_dialog(
            self,
            "Delete Result",
            f'Delete Result "{entry.name}"?',
            accept_text="Delete Result",
            destructive=True,
        ):
            return
        # Recheck after the modal confirmation in case the row became stale.
        if not any(item is entry for item in session.result_workspace.saved_results):
            return
        was_active = session.result_workspace.active_item is entry
        if was_active and session is self._active_manual_session:
            self._discard_pending_manual_interaction()
        session.result_workspace = remove_saved_result(session.result_workspace, entry)
        if was_active:
            session.execution_by_group.clear()
            self._default_result_view(session)
        self.workspace.refresh_dataset_analysis(project)
        if self._active_manual_session is session:
            self._refresh_manual_fit()

    def _delete_saved_results(
        self,
        project: ProjectState,
        dataset: DatasetState,
        entries: tuple[SavedFitResult, ...],
    ) -> None:
        """Confirm one Dataset's selection, removing only still-present identities."""

        if self._fit_all_q_mutation_blocked():
            return
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None:
            return
        entries = tuple(
            entry
            for entry in entries
            if any(item is entry for item in session.result_workspace.saved_results)
        )
        if not entries:
            return
        modified = sum(entry.modified_copy is not None for entry in entries)
        if not confirm_dialog(
            self,
            "Delete Results",
            f"Delete {len(entries)} Results?\n"
            f"Entries with unsaved modifications: {modified}. "
            "Those modifications will be lost.",
            accept_text=f"Delete {len(entries)} Results",
            destructive=True,
        ):
            return
        if self._manual_sessions.get(session.owner) is not session:
            return
        workspace = session.result_workspace
        removed_active = False
        for entry in entries:
            if not any(item is entry for item in workspace.saved_results):
                continue
            removed_active |= workspace.active_item is entry
            workspace = remove_saved_result(workspace, entry)
        if removed_active and session is self._active_manual_session:
            self._discard_pending_manual_interaction()
        session.result_workspace = workspace
        if removed_active:
            session.execution_by_group.clear()
            self._default_result_view(session)
        self.workspace.refresh_dataset_analysis(project)
        if self._active_manual_session is session:
            self._refresh_manual_fit()

    def _begin_manual_component_interaction(self, kind: ManualComponentKind) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked() or self._manual_draft is None:
            return
        group_index = self.dataset_view.current_group_index
        if kind in {ManualComponentKind.ELASTIC, ManualComponentKind.LORENTZIAN}:
            if self._open_project is None or self._open_dataset is None:
                return
            workflow = self._workflow_project_for(self._open_project)
            sample = self._workflow_dataset(workflow, self._open_dataset)
            resolution = resolve_manual_fit_context(workflow, sample, group_index)
            if resolution.context is None:
                show_message_dialog(
                    self,
                    "Add Fitting Function",
                    _manual_interaction_blocker_message(resolution.diagnostics),
                )
                return
        pending = begin_component_interaction(
            self._manual_draft,
            group_index,
            kind,
        )
        self.dataset_view.begin_manual_component_interaction(kind)
        self._pending_manual_interaction = pending

    def _cancel_manual_component_interaction(self) -> None:
        """Forget pending geometry before another task can commit it."""

        self._pending_manual_interaction = None
        self.dataset_view.set_manual_pending_preview(None)

    def _discard_pending_manual_interaction(self) -> None:
        """Cancel both canvas geometry and its matching workflow token."""

        self.dataset_view.cancel_manual_component_interaction()
        self._pending_manual_interaction = None

    def _complete_manual_component_interaction(
        self,
        kind: ManualComponentKind,
        hints: dict[str, float],
    ) -> None:
        if self._fit_all_q_mutation_blocked():
            self._discard_pending_manual_interaction()
            return
        pending = self._pending_manual_interaction
        if (
            self._manual_draft is None
            or pending is None
            or pending.component_kind is not kind
        ):
            return
        if self._open_project is None:
            return
        workflow = self._workflow_project_for(self._open_project)
        try:
            if kind is ManualComponentKind.ELASTIC:
                updated = complete_elastic_interaction(
                    workflow,
                    self._manual_draft,
                    pending,
                    component_peak_center=hints["component_peak_center"],
                    component_peak_height=hints["component_peak_height"],
                )
            elif kind is ManualComponentKind.LORENTZIAN:
                updated = complete_lorentzian_interaction(
                    workflow,
                    self._manual_draft,
                    pending,
                    component_peak_center=hints["component_peak_center"],
                    component_peak_height=hints["component_peak_height"],
                    width_endpoint_energy=hints["width_endpoint_energy"],
                )
            else:
                updated = complete_background_interaction(
                    self._manual_draft,
                    pending,
                    first_energy=hints["first_energy"],
                    first_height=hints["first_height"],
                    second_energy=hints["second_energy"],
                    second_height=hints["second_height"],
                )
        except WorkflowError as error:
            self._show_workflow_error("Add Fitting Function", error)
        else:
            self._manual_draft = updated
            self._invalidate_manual_fit()
        finally:
            self._pending_manual_interaction = None
        self._refresh_manual_fit()

    def _preview_manual_component_interaction(
        self,
        kind: ManualComponentKind,
        hints: dict[str, float] | None,
    ) -> None:
        """Render only the public workflow's transient scientific evaluation."""

        with self.dataset_view.canvas.gesture.cleanup_on_error():
            self._render_manual_component_preview(kind, hints)

    def _render_manual_component_preview(
        self, kind: ManualComponentKind, hints: dict[str, float] | None
    ) -> None:
        pending = self._pending_manual_interaction
        if (
            self._manual_draft is None
            or pending is None
            or pending.component_kind is not kind
            or pending.group_index != self.dataset_view.current_group_index
            or self._open_project is None
            or self._open_dataset is None
        ):
            self._discard_pending_manual_interaction()
            return
        if hints is None:
            self.dataset_view.set_manual_pending_preview(None)
            return
        workflow = self._workflow_project_for(self._open_project)
        display_energy = self._open_dataset.dataset.spectra[pending.group_index].energy
        try:
            if kind is ManualComponentKind.ELASTIC:
                preview = preview_pending_elastic_interaction(
                    workflow,
                    self._manual_draft,
                    pending,
                    component_peak_center=hints["component_peak_center"],
                    component_peak_height=hints["component_peak_height"],
                    display_energy=display_energy,
                )
            elif kind is ManualComponentKind.LORENTZIAN:
                preview = preview_pending_lorentzian_interaction(
                    workflow,
                    self._manual_draft,
                    pending,
                    component_peak_center=hints["component_peak_center"],
                    component_peak_height=hints["component_peak_height"],
                    width_endpoint_energy=hints["width_endpoint_energy"],
                    display_energy=display_energy,
                )
            else:
                preview = preview_pending_background_interaction(
                    workflow,
                    self._manual_draft,
                    pending,
                    first_energy=hints["first_energy"],
                    first_height=hints["first_height"],
                    second_energy=hints["second_energy"],
                    second_height=hints["second_height"],
                    display_energy=display_energy,
                )
        except WorkflowError:
            self.dataset_view.set_manual_pending_preview(None)
            return
        self.dataset_view.set_manual_pending_preview(preview.evaluation, hints=hints)

    def _update_manual_parameter(
        self,
        reference: ParameterReference,
        edit: ManualParameterEdit,
    ) -> None:
        if self._fit_all_q_mutation_blocked():
            return
        self._discard_pending_manual_interaction()
        if self._manual_draft is None:
            return
        try:
            updated = update_manual_parameter(
                self._manual_draft,
                self.dataset_view.current_group_index,
                reference,
                edit,
            )
        except WorkflowError as error:
            self._show_workflow_error("Fitting Parameters", error)
        else:
            self._manual_draft = updated
            self._invalidate_manual_fit(retain_fit_result=True)
        self._refresh_manual_fit()

    def _handle_manual_chain(self, reference: ParameterReference) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return
        self._discard_pending_manual_interaction()
        if self._manual_draft is None:
            return
        group_index = self.dataset_view.current_group_index
        model = self._manual_draft.setup(group_index).model
        if model is None:
            return
        try:
            if model.tie_for(reference) is not None:
                updated = untie_parameter(
                    self._manual_draft,
                    group_index,
                    reference,
                )
            elif model.center_group_for(reference) is not None:
                updated = untie_center_group_parameter(
                    self._manual_draft,
                    group_index,
                    reference,
                )
            else:
                same_family = tuple(
                    group
                    for group in model.parameter_ties
                    if group.members[0].family is reference.family
                )
                if same_family:
                    updated = join_parameter_tie(
                        self._manual_draft,
                        group_index,
                        same_family[0].group_id,
                        reference,
                    )
                elif reference.family is ParameterFamily.CENTER and model.center_groups:
                    updated = join_center_group(
                        self._manual_draft,
                        group_index,
                        model.center_groups[0].group_id,
                        reference,
                    )
                else:
                    updated = create_parameter_tie(
                        self._manual_draft,
                        group_index,
                        (reference,),
                        source_member=reference,
                    )
        except WorkflowError as error:
            self._show_workflow_error("Fitting Parameters", error)
        else:
            self._manual_draft = updated
            self._invalidate_manual_fit(retain_fit_result=True)
        self._refresh_manual_fit()

    def _begin_new_manual_tie_group(self, reference: ParameterReference) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return
        self._discard_pending_manual_interaction()
        if self._manual_draft is None:
            return
        try:
            updated = create_parameter_tie(
                self._manual_draft,
                self.dataset_view.current_group_index,
                (reference,),
                source_member=reference,
            )
        except WorkflowError as error:
            self._show_workflow_error("Fitting Parameters", error)
        else:
            self._manual_draft = updated
            self._invalidate_manual_fit(retain_fit_result=True)
        self._refresh_manual_fit()

    def _join_manual_tie(self, reference: ParameterReference, group_id: str) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return
        self._discard_pending_manual_interaction()
        if self._manual_draft is None:
            return
        group_index = self.dataset_view.current_group_index
        model = self._manual_draft.setup(group_index).model
        if model is None:
            return
        try:
            if any(group.group_id == group_id for group in model.center_groups):
                updated = join_center_group(
                    self._manual_draft,
                    group_index,
                    group_id,
                    reference,
                )
            else:
                updated = join_parameter_tie(
                    self._manual_draft,
                    group_index,
                    group_id,
                    reference,
                )
        except WorkflowError as error:
            self._show_workflow_error("Fitting Parameters", error)
        else:
            self._manual_draft = updated
            self._invalidate_manual_fit(retain_fit_result=True)
        self._refresh_manual_fit()

    def _remove_manual_component(self, identity: ComponentIdentity) -> None:
        index = self.dataset_view.current_group_index
        self._apply_manual_component_removals(
            ((index, identity),), error_title="Fitting Parameters"
        )

    def _apply_manual_component_removals(
        self,
        removals: tuple[tuple[int, ComponentIdentity], ...],
        *,
        error_title: str,
    ) -> bool:
        """Apply validated removals atomically and refresh the editor once."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        session = self._active_manual_session
        if session is None or self._fit_all_q_mutation_blocked():
            return False
        self._discard_pending_manual_interaction()
        updated = session.draft
        try:
            for index, identity in removals:
                updated = remove_manual_component(updated, index, identity)
        except WorkflowError as error:
            self._show_workflow_error(error_title, error)
            return False
        self._manual_draft = updated
        self._invalidate_manual_session(session, dict.fromkeys(i for i, _ in removals))
        self._refresh_manual_fit()
        return True

    def clear_manual_model(self, *, confirmed: bool = False) -> bool:
        """Clear the models in the explicitly chosen Q scope."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        draft = self._manual_draft
        if self._fit_all_q_mutation_blocked() or draft is None:
            return False
        group_index = self.dataset_view.current_group_index
        models = tuple(
            (index, setup.model)
            for index, setup in enumerate(draft.setups)
            if setup.model is not None
        )
        if not models:
            return False
        scope = "current"
        if not confirmed:
            scope = choose_dialog(
                self,
                "Clear Model",
                "Clear the fitting model for the current Q or all Q? "
                "This can't be undone.",
                (
                    DialogChoice(
                        "Clear Current Q",
                        "current",
                        destructive=True,
                        enabled=draft.setup(group_index).model is not None,
                    ),
                    DialogChoice("Clear All Q", "all", destructive=True),
                    DialogChoice("Cancel", "cancel", default=True),
                ),
                cancel_value="cancel",
            )
        if scope == "cancel":
            return False
        removals = []
        for index, model in models:
            if scope == "current" and index != group_index:
                continue
            if model.elastic_area is not None:
                removals.append((index, ELASTIC_COMPONENT))
            removals.extend((index, item.identity) for item in model.lorentzians)
            if model.background is not BackgroundModel.NONE:
                removals.append((index, BACKGROUND_COMPONENT))
        return bool(removals) and self._apply_manual_component_removals(
            tuple(removals), error_title="Clear Model"
        )

    def _on_manual_fit_expanded_changed(self, expanded: bool) -> None:
        """Cancel only provisional interaction state when the editor collapses."""

        if self._active_manual_session is not None:
            self._active_manual_session.editor_expanded = expanded
        if not expanded:
            self._discard_pending_manual_interaction()

    def _on_manual_group_changed(self, _group_index: int) -> None:
        """Project one Group's retained draft and execution state without mutation."""

        if self._active_manual_session is not None:
            self._active_manual_session.group_index = (
                self.dataset_view.current_group_index
            )
        self._sync_manual_fit_entry()
        self._refresh_manual_fit()
        self._refresh_parameter_viewer()

    def _refresh_manual_fit(self) -> None:
        self._sync_export_actions()
        session = self._active_manual_session
        if (
            session is None
            or not session.draft_available
            or self._manual_draft is None
            or self._open_project is None
            or self._open_dataset is None
            or self._manual_owner
            != (self._open_project, self._open_dataset.workflow_dataset_id)
        ):
            self._refresh_parameter_viewer()
            return
        workflow = self._workflow_project_for(self._open_project)
        group_index = self.dataset_view.current_group_index
        readiness = manual_workflow_readiness(
            workflow,
            self._manual_draft,
            group_index,
        )
        auto_mask = self._open_dataset.auto_mask
        if auto_mask is not None and (
            diagnostic := masking.auto_mask_diagnostic(
                auto_mask, self._open_dataset.dataset
            )
        ):
            readiness = replace(
                readiness,
                workflow_diagnostics=tuple(
                    replace(item, message=diagnostic)
                    if item.code is WorkflowDiagnosticCode.FITTING_SELECTION_UNAVAILABLE
                    else item
                    for item in readiness.workflow_diagnostics
                ),
            )
        current_result = session.result_workspace.current_result
        model = self._manual_draft.setup(group_index).model
        slots = lorentzian_slots(current_result, model, group_index=group_index)
        self.dataset_view.series_slots = slots
        current_point = (
            current_result.point(group_index) if current_result is not None else None
        )
        branch_outcome = current_point.outcome if current_point is not None else None
        display_fit = self._manual_fit_result
        result_outcome = branch_outcome
        if (
            branch_outcome is not None
            and branch_outcome.status is MultiQFitStatus.SUCCESS
            and display_fit is None
        ):
            result_outcome = None
        live_outcome = self._fit_all_q_display_outcome
        if (
            self._fit_all_q_session is session
            and live_outcome is not None
            and live_outcome.group_index == group_index
        ):
            result_outcome = live_outcome
            display_fit = (
                live_outcome.fit_result
                if live_outcome.status is MultiQFitStatus.SUCCESS
                else None
            )
        else:
            live_outcome = None
        result_point = current_point if live_outcome is None else None
        model = self._manual_draft.setup(group_index).model
        spectrum = self._open_dataset.dataset.spectra[group_index]
        metadata: tuple[ParameterMetadata, ...] = ()
        if model is not None and readiness.context is not None:
            try:
                materialized = materialize_manual_setup(
                    workflow,
                    self._manual_draft,
                    group_index,
                )
            except WorkflowError:
                pass
            else:
                metadata = manual_parameter_metadata(
                    materialized.fit_model,
                    energy_unit=spectrum.energy_unit,
                    intensity_unit=spectrum.intensity_unit,
                )
        result_metadata = (
            manual_parameter_metadata(
                display_fit.configuration,
                energy_unit=spectrum.energy_unit,
                intensity_unit=spectrum.intensity_unit,
            )
            if display_fit is not None
            else metadata
        )
        self.manual_fit_editor.set_state(
            model,
            metadata,
            readiness,
            lifecycle=self._manual_fit_lifecycle,
            execution_diagnostics=self._manual_execution_diagnostics,
            fit_result=display_fit,
            result_outcome=result_outcome,
            result_metadata=result_metadata,
            series_slots=slots,
            diagnostic_q_bins=self._open_dataset.dataset.q_bins,
            result_point=result_point,
            tie_slots=session.refresh_tie_slots(),
            any_model=any(
                setup.model is not None for setup in self._manual_draft.setups
            ),
            swap_enabled=display_fit is not None
            and current_point is not None
            and current_point.working_state is model
            and session.display_status(group_index)
            is ResultDisplayStatus.FITTED_CURRENT
            and not self._fit_all_q_mutation_blocked(),
            swap_block_reason=(
                "Fit or revert this Q's changes before swapping"
                if current_point is not None
                and current_point.fit_result is not None
                and current_point.working_state is not model
                else ""
            ),
        )
        self._refresh_manual_result_actions()
        if self._active_fit_all_q_generation is None:
            self._refresh_result_status_projection()
        self._update_manual_inspector_minimum_width()
        QTimer.singleShot(
            0, self.manual_fit_editor, self._update_manual_inspector_minimum_width
        )
        try:
            preview = (
                None
                if live_outcome is not None
                or readiness.context is None
                or model is None
                else preview_manual_fit(
                    workflow,
                    self._manual_draft,
                    group_index,
                    display_energy=spectrum.energy,
                )
            )
        except WorkflowError:
            preview = None
        self._manual_preview = preview
        self.dataset_view.set_manual_display_state(
            preview,
            display_fit,
            result_point=result_point,
        )
        self.workspace.refresh_dataset_analysis(self._open_project)

    def _refresh_manual_result_actions(self) -> None:
        """Project Result actions from lifecycle state and unresolved GUI drafts."""

        session = self._active_manual_session
        if session is None:
            return
        workspace = session.result_workspace
        associated = workspace.associated_saved_result
        self.manual_fit_editor.set_result_actions(
            has_current_result=workspace.current_result is not None,
            associated=associated is not None,
            modified=(associated is not None and saved_result_has_changes(associated)),
            fit_all_q_enabled=self._fit_all_q_available(session),
            running=self._active_fit_all_q_generation is not None,
            run_fit_blocked=self._mask_draft is not None and self._mask_draft.is_dirty,
        )

    def _result_fit_statuses(
        self,
        session: ManualFitSession,
    ) -> tuple[ResultDisplayStatus | None, ...]:
        count = len(session.draft.setups)
        session.context_for = lambda index: self._manual_context(session, index)
        return tuple(session.display_status(index) for index in range(count))

    def _refresh_result_status_projection(self) -> None:
        self._refresh_parameter_viewer()
        session = self._active_manual_session
        if (
            session is None
            and self._open_project is not None
            and self._open_dataset is not None
        ):
            session = self._manual_sessions.get(
                (self._open_project, self._open_dataset.workflow_dataset_id)
            )
        if session is not None and not session.draft_available:
            session = None
        if self.dataset_view.dataset is None:
            return
        statuses = (
            tuple(None for _ in self.dataset_view.dataset.spectra)
            if session is None
            else self._result_fit_statuses(session)
        )
        self.dataset_view.set_fit_statuses(statuses)

    def show_parameter_viewer(self) -> None:
        if self.parameter_viewer is None:
            self.parameter_viewer = ParameterViewer(self)
            self.parameter_viewer.export_parameters_requested.connect(
                self._export_viewer_parameters
            )
            self.parameter_viewer.save_figure_requested.connect(
                lambda: self._save_displayed_figure("parameters")
            )
        if not self.parameter_viewer.isVisible():
            self._parameter_viewer_key = None
        self.parameter_viewer.show()
        self._refresh_parameter_viewer()
        self.parameter_viewer.raise_()
        self.parameter_viewer.activateWindow()

    def _refresh_parameter_viewer(self) -> None:
        view = self.parameter_viewer
        if view is None or not view.isVisible():
            self._parameter_viewer_key = None
            return
        dataset, project = self._open_dataset, self._open_project
        session = (
            None
            if dataset is None or project is None
            else self._manual_sessions.get((project, dataset.workflow_dataset_id))
        )
        if (
            session is None
            or not session.draft_available
            or session.result_workspace.current is None
            or dataset is None
            or project is None
            or dataset.dataset.q_bins is None
            or len(session.result_workspace.current.result.points)
            != dataset.dataset.q_bins.group_count
        ):
            if view.derived is not None:
                view.set_result(None, {}, (), 0, "No Result open")
            view.export_parameters_button.setEnabled(False)
            self._parameter_viewer_key = None
            return
        view.export_parameters_button.setEnabled(self._export_allowed())
        entry = session.result_workspace.associated_saved_result
        title = f"{dataset.name} · {entry.name if entry is not None else 'Untitled'}"
        workflow = self._workflow_project_for(project)
        # Immutable application/workflow objects own draft and context changes.
        # Reference comparison avoids array equality or all-Q context resolution
        # on navigation. Closed viewers are invalidated and recompute on open.
        key = (
            session,
            session.result_workspace.active_item,
            dataset.dataset,
            dataset.auto_mask,
            workflow,
        )
        if self._parameter_viewer_key is not None and all(
            before is after
            for before, after in zip(self._parameter_viewer_key, key, strict=True)
        ):
            view.set_title(title)
            view.set_current_group(self.dataset_view.current_group_index)
            return
        contexts = tuple(
            self._manual_context(session, index)
            for index in range(len(session.draft.setups))
        )
        derived = derive_result_in_context(
            session.result_workspace.current, dataset.dataset.q_bins, contexts
        )
        statuses = tuple(
            result_q_display_status(
                session.result_workspace, session.draft, index, context
            )
            for index, context in enumerate(contexts)
        )
        self._parameter_viewer_key = key
        view.set_result(
            derived,
            lorentzian_slots(
                session.result_workspace.current_result,
                group_index=self.dataset_view.current_group_index,
            ),
            statuses,
            self.dataset_view.current_group_index,
            title,
            tuple(
                manual_parameter_metadata(
                    point.fit_result.configuration,
                    energy_unit=dataset.dataset.energy_unit,
                    intensity_unit=dataset.dataset.intensity_unit,
                )
                if point.fit_result is not None
                else ()
                for point in derived.source_result.points
            ),
            energy_unit=dataset.dataset.energy_unit,
        )

    def _swap_result_series(
        self, first: ComponentIdentity, second: ComponentIdentity
    ) -> None:
        self.manual_fit_editor.commit_pending_parameter_edit()
        session = self._active_manual_session
        if session is None or self._fit_all_q_mutation_blocked():
            return
        group = self.dataset_view.current_group_index
        result = session.result_workspace.current_result
        if result is None or result.point(group).fit_result is None:
            return
        working = result.point(group).working_state
        if working is None:
            return
        try:
            state, draft = swap_current_lorentzian_positions(
                session.result_workspace,
                session.draft,
                group,
                working.lorentzian_number(first),
                working.lorentzian_number(second),
            )
        except WorkflowError as error:
            self._show_workflow_error("Swap Positions", error)
            return
        except ValueError as error:
            show_message_dialog(self, "Swap Positions", str(error))
            return
        self._discard_pending_manual_interaction()
        session.result_workspace = state
        session._template = draft
        self._refresh_manual_fit()

    def _update_manual_inspector_minimum_width(self) -> None:
        """Reserve room for the editor header, actions and populated grids."""

        editor = self.manual_fit_editor
        if not isValid(editor) or editor.isHidden():
            return
        content_width = max(
            editor.minimumSizeHint().width(),
            editor.populated_parameter_minimum_width(),
        )
        self._manual_inspector_minimum_width = max(
            self._manual_inspector_minimum_width,
            self._inspector_minimum_for_contents(content_width),
        )
        self._sync_inspector_minimum_width()

    def _inspector_minimum_for_contents(self, content_width: int) -> int:
        margins = self._inspector_layout.contentsMargins()
        scroll_width = self.inspector_scroll_area.verticalScrollBar().sizeHint().width()
        return content_width + margins.left() + margins.right() + scroll_width

    def _sync_inspector_minimum_width(self) -> None:
        required = self._manual_inspector_minimum_width
        row = self._inspector_resolution_row
        if not isValid(row):
            return
        if not row.isHidden():
            required = max(
                required,
                self._inspector_minimum_for_contents(row.content_minimum_width()),
            )
        if required == self.inspector.minimumWidth():
            return
        self.inspector.setMinimumWidth(required)
        if not self.inspector.isHidden():
            self._enforce_inspector_minimum_width()

    def _emphasize_manual_parameter(self, reference: ParameterReference) -> None:
        if self._manual_draft is None:
            return
        model = self._manual_draft.setup(self.dataset_view.current_group_index).model
        if model is None:
            return
        tie = model.tie_for(reference)
        references = (reference,) if tie is None else tie.members
        components = frozenset(item.component for item in references)
        self.dataset_view.set_manual_preview(
            self._manual_preview,
            emphasized_components=components,
        )

    def _dataset_name_for_workflow_id(
        self,
        project: ProjectState,
        dataset_id: str,
    ) -> str:
        return next(
            (
                item.name
                for item in project.datasets
                if item.workflow_dataset_id == dataset_id
            ),
            "Resolution",
        )

    def _show_workflow_error(self, title: str, error: WorkflowError) -> None:
        """Present typed workflow failures without parsing them for control flow."""

        show_message_dialog(
            self,
            title,
            "\n".join(item.message for item in error.diagnostics),
        )

    def show_units_editor(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
    ) -> SourceUnitsDialog | None:
        """Open the small source-metadata editor without importing or converting."""

        if self._fit_all_q_mutation_blocked():
            return None
        target_project, target_dataset = self._editing_target(project, dataset)
        if target_project is None or target_dataset is None:
            return None
        self._discard_pending_manual_interaction()
        dialog = SourceUnitsDialog(target_dataset.dataset, self)
        dialog.set_apply_handler(
            lambda energy, intensity: self._apply_source_units(
                target_project,
                target_dataset,
                energy,
                intensity,
            ),
        )
        dialog.open()
        return dialog

    def _can_close_project(self, project: ProjectState) -> bool:
        run = self._fit_all_q_session
        return not (
            (
                run is not None
                and run.owner[0] is project
                and self._active_fit_all_q_generation is not None
            )
            or any(
                owner is project and dialog.is_running
                for dialog, owner in self._auto_fit_owners.items()
            )
        )

    def _close_selected_project(self) -> None:
        project = self.workspace.current_project
        if project is not None:
            self.remove_project(project)

    def _resolve_quit(self) -> bool:
        self.manual_fit_editor.commit_pending_parameter_edit()
        self._flush_project_run_events()
        if not self._resolve_mask_task_transition():
            return False
        if not self._allow_discard_q_drafts():
            return False
        if not all(
            self._maybe_save_project(project) for project in self.workspace.projects
        ):
            return False
        self._q_drafts.clear()
        self.dataset_view.q_editor.discard()
        return True

    def remove_project(self, project: ProjectState) -> bool:
        """Close a Project after resolving Mask edits and unsaved content."""

        try:
            self.manual_fit_editor.commit_pending_parameter_edit()
            self._flush_project_run_events()
            if project not in self.workspace.projects or not self._can_close_project(
                project
            ):
                return False
            if (
                self._open_project is project
                and not self._resolve_mask_task_transition()
            ):
                return False
            if not self._allow_discard_q_drafts(project):
                return False
            if not self._maybe_save_project(project):
                return False
        except Exception as error:  # noqa: BLE001 - prevent closing on prompt errors
            sys.excepthook(type(error), error, error.__traceback__)
            return False
        if self._open_project is project:
            self._clear_open_context()
        self._workflow_projects.pop(project, None)
        self._saved_projects.pop(project, None)
        self._project_paths.pop(project, None)
        for owner in tuple(self._q_drafts):
            if owner[0] is project:
                self._q_drafts.pop(owner)
        for owner in tuple(self._preserved_q_sources):
            if owner[0] is project:
                self._preserved_q_sources.pop(owner)
        for owner in tuple(self._manual_sessions):
            if owner[0] is project:
                self._manual_sessions.pop(owner)
        for owner in tuple(self._sample_view_sessions):
            if owner[0] is project:
                self._sample_view_sessions.pop(owner)
        self.workspace.remove_project(project)
        self._sync_export_actions()
        return True

    def remove_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Remove Dataset application state while preserving its source file."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return False
        if not confirmed:
            accepted = confirm_dialog(
                self,
                "Remove from Project",
                "Remove this dataset from the ezQENS Project? Its source file will "
                "not be deleted from disk. Its Results will be discarded.",
                accept_text="Remove",
                destructive=True,
            )
            if not accepted:
                return False
        manual_context_affected = self._manual_context_uses_dataset(project, dataset)
        removing_open_dataset = (
            self._open_project is project and self._open_dataset is dataset
        )
        if removing_open_dataset and not self._resolve_mask_task_transition():
            return False
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is not None and not self._resolve_result_close((session,)):
            return False
        if removing_open_dataset and dataset is not self._open_dataset:
            # Saving the resolved task replaces its immutable DatasetState owner.
            if self._open_dataset is None:
                return False
            dataset = self._open_dataset
        if removing_open_dataset:
            self._clear_open_context()
        elif manual_context_affected:
            self._discard_pending_manual_interaction()
        affected_sessions = self._manual_sessions_using_dataset(project, dataset)
        workflow = self._workflow_projects.get(project)
        if workflow is not None:
            self._workflow_projects[project] = remove_project_dataset(
                workflow,
                self._workflow_dataset(workflow, dataset),
            )
        removed_owner = (project, dataset.workflow_dataset_id)
        self._preserved_q_sources.pop(removed_owner, None)
        self._manual_sessions.pop(removed_owner, None)
        self._sample_view_sessions.pop(removed_owner, None)
        self._q_drafts.pop(removed_owner, None)
        for session in affected_sessions:
            if session.owner != removed_owner:
                self._invalidate_manual_session(session)
        self.workspace.remove_dataset(project, dataset)
        self._sync_export_actions()
        if manual_context_affected and not removing_open_dataset:
            self._refresh_inspector_context()
            self._refresh_manual_fit()
        return True

    def remove_q_method(
        self,
        project: ProjectState,
        method: QMethodState,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Remove only the reusable Project method, never its source file."""

        if not confirmed:
            accepted = confirm_dialog(
                self,
                "Remove from Project",
                "Remove this Q Method from the ezQENS Project? Its source file will "
                "not be deleted from disk.",
                accept_text="Remove",
                destructive=True,
            )
            if not accepted:
                return False
        self.workspace.remove_q_method(project, method)
        if project is self._open_project and not self.dataset_view.q_editor.isHidden():
            self.dataset_view.q_editor.set_available_methods(
                tuple(
                    (candidate.name, candidate.q_bins)
                    for candidate in project.q_methods
                ),
            )
        return True

    def _clear_open_context(self) -> None:
        """Clear every view reference before its Workspace object is removed."""

        self._teardown_mask_task()
        self.close_manual_fit(discard_session=True)
        self.dataset_view.set_mask_edit_available(False)
        self.dataset_view.clear_dataset()
        self.workspace.clear_active_dataset()
        self._open_project = None
        self._open_dataset = None
        self.set_inspector_visible(False)
        self._refresh_parameter_viewer()
        self.edit_mask_action.setEnabled(False)
        self._sync_manual_fit_entry()
        self.set_scientific_figure_visible(False)
        self._refresh_context_label()
        self._refresh_inspector_context()

    def show_q_editor(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
    ) -> None:
        """Open the shared inline editor below the current overview."""

        if self._fit_all_q_mutation_blocked():
            return
        target_project, target_dataset = self._editing_target(project, dataset)
        if target_project is None or target_dataset is None:
            return
        self._discard_pending_manual_interaction()
        if (
            target_project is not self._open_project
            or target_dataset is not self._open_dataset
        ):
            if not self.open_dataset(target_project, target_dataset):
                return
        if self.dataset_view.q_editor.isHidden():
            owner = (target_project, target_dataset.workflow_dataset_id)
            self.dataset_view.open_q_editor(self._q_drafts.pop(owner, None))
        self.dataset_view.q_editor.set_available_methods(
            tuple((method.name, method.q_bins) for method in target_project.q_methods),
        )

    def _close_q_editor(self) -> None:
        editor = self.dataset_view.q_editor
        if editor.has_unapplied_changes:
            decision = choose_dialog(
                self,
                "Unapplied Q Edits",
                "Apply the Q edits for this dataset before closing the editor?",
                (
                    DialogChoice("Apply", "apply"),
                    DialogChoice("Discard", "discard", destructive=True),
                    DialogChoice("Cancel", "cancel", default=True),
                ),
                cancel_value="cancel",
            )
            if decision == "cancel" or (decision == "apply" and not editor.apply()):
                return
        editor.discard()

    def _allow_discard_q_drafts(self, project: ProjectState | None = None) -> bool:
        editor = self.dataset_view.q_editor
        if not (
            (project is None or self._open_project is project)
            and editor.has_unapplied_changes
            or any(project is None or owner is project for owner, _ in self._q_drafts)
        ):
            return True
        return confirm_dialog(
            self,
            "Unapplied Q Edits",
            "Discard unapplied Q edits and continue?",
            accept_text="Discard unapplied Q edits and continue",
            destructive=True,
        )

    def show_mask_editor(
        self,
        project: ProjectState | None = None,
        dataset: DatasetState | None = None,
        *,
        mask_task_decision: str | None = None,
    ) -> None:
        """Open the stored Mask baseline for an explicit Workspace dataset."""

        if self._fit_all_q_mutation_blocked():
            return
        target_project, target_dataset = self._editing_target(project, dataset)
        if target_project is None or target_dataset is None:
            return
        if (
            target_project is not self._open_project
            or target_dataset is not self._open_dataset
        ):
            if not self.open_dataset(
                target_project,
                target_dataset,
                mask_task_decision=mask_task_decision,
            ):
                return
        self.enter_mask_task()

    def change_dataset_role(
        self,
        project: ProjectState,
        dataset: DatasetState,
        role: SpectrumRole,
        *,
        mask_task_decision: str | None = None,
    ) -> DatasetState | None:
        """Apply a role transition only after resolving its active Mask task."""

        if self._fit_all_q_mutation_blocked():
            return None
        self.workspace.validate_dataset_membership(project, dataset)
        if dataset.dataset.role is role:
            return dataset
        target = self._resolve_scientific_dataset_replacement(
            project,
            dataset,
            mask_task_decision=mask_task_decision,
        )
        if target is None:
            return None
        return self.workspace.set_dataset_role(project, target, role)

    def _apply_q_editor_draft(
        self, q_bins: QBins, diagnostics: tuple[ImportDiagnostic, ...]
    ) -> bool:
        editor = self.dataset_view.q_editor
        return (
            self._open_dataset is not None
            and editor.dataset is self._open_dataset.dataset
            and not editor.isHidden()
            and self._apply_q_bins(q_bins, diagnostics)
        )

    def _apply_q_bins(
        self,
        q_bins: QBins,
        diagnostics: tuple[ImportDiagnostic, ...],
        *,
        mask_task_decision: str | None = None,
    ) -> bool:
        if (
            self._fit_all_q_mutation_blocked()
            or self._open_project is None
            or self._open_dataset is None
        ):
            return False
        project, dataset = self._open_project, self._open_dataset
        target = self._resolve_scientific_dataset_replacement(
            project,
            dataset,
            mask_task_decision=mask_task_decision,
        )
        if (
            target is None
            or self._open_project is not project
            or target.workflow_dataset_id != dataset.workflow_dataset_id
        ):
            return False
        return (
            self.workspace.assign_q_bins(
                project,
                target,
                q_bins,
                diagnostics=diagnostics,
            )
            is not None
        )

    def _apply_source_units(
        self,
        project: ProjectState,
        dataset: DatasetState,
        energy_unit: str,
        intensity_unit: str,
        *,
        mask_task_decision: str | None = None,
    ) -> bool:
        """Apply metadata replacement only after resolving an active Mask task."""

        if self._fit_all_q_mutation_blocked():
            return False
        target = self._resolve_scientific_dataset_replacement(
            project,
            dataset,
            mask_task_decision=mask_task_decision,
        )
        if target is None:
            return False
        return (
            self.workspace.assign_source_units(
                project,
                target,
                energy_unit=energy_unit,
                intensity_unit=intensity_unit,
            )
            is not None
        )

    def _resolve_scientific_dataset_replacement(
        self,
        project: ProjectState,
        dataset: DatasetState,
        *,
        mask_task_decision: str | None = None,
    ) -> DatasetState | None:
        """Resolve a Mask task before replacing its open scientific dataset."""

        if self._fit_all_q_mutation_blocked():
            return None
        self.workspace.validate_dataset_membership(project, dataset)
        changing_open_dataset = (
            project is self._open_project and dataset is self._open_dataset
        )
        if not changing_open_dataset:
            return dataset
        if not self._resolve_mask_task_transition(mask_task_decision):
            return None
        # A Save replaces the immutable owner. Keep the requested logical target,
        # rather than redirecting a non-open DatasetState to the open one.
        return self._open_dataset

    def _save_q_method(self, q_bins: QBins) -> None:
        if self._open_project is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "Save Q Method",
            "Method name:",
            text=f"Q Method {len(self._open_project.q_methods) + 1}",
        )
        if accepted and name.strip():
            self.workspace.save_q_method(self._open_project, q_bins, name=name.strip())
            self.dataset_view.q_editor.set_available_methods(
                (method.name, method.q_bins) for method in self._open_project.q_methods
            )

    def _save_imported_q_method(
        self,
        q_bins: QBins,
        _diagnostics: tuple[ImportDiagnostic, ...],
    ) -> None:
        """Make an editor-imported DAVE assignment reusable in this Project."""

        if self._open_project is None:
            return
        self.workspace.save_q_method(self._open_project, q_bins)
        self.dataset_view.q_editor.set_available_methods(
            tuple(
                (method.name, method.q_bins) for method in self._open_project.q_methods
            ),
        )

    def _apply_dragged_q_method(
        self,
        method_project_index: int,
        method_index: int,
    ) -> None:
        """Apply a method dropped on the open scientific view or editor draft."""

        if self._open_project is None or self._open_dataset is None:
            return
        try:
            source_project = self.workspace.projects[method_project_index]
            method = source_project.q_methods[method_index]
        except IndexError:
            return
        self._apply_q_method(self._open_project, self._open_dataset, method)

    def _apply_q_method(
        self,
        project: ProjectState,
        dataset: DatasetState,
        method: QMethodState,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Apply a compatible reusable Q Method with one explicit overwrite guard."""

        if self._fit_all_q_mutation_blocked():
            return False
        if method.q_bins.group_count != len(dataset.dataset.spectra):
            show_message_dialog(
                self,
                "Q Method",
                "This Q Method has a different number of Groups than the dataset.",
            )
            return False
        editing_open_dataset = (
            project is self._open_project
            and dataset is self._open_dataset
            and not self.dataset_view.q_editor.isHidden()
        )
        if editing_open_dataset:
            self.dataset_view.q_editor.load_q_bins_draft(method.q_bins)
            return True
        if dataset.dataset.q_bins is not None and not confirmed:
            accepted = confirm_dialog(
                self,
                "Replace Q Assignment",
                "Replace this dataset's existing Q assignment with the selected "
                "Q Method?",
            )
            if not accepted:
                return False
        target = self._resolve_scientific_dataset_replacement(project, dataset)
        if target is None:
            return False
        return self.workspace.assign_q_bins(project, target, method.q_bins) is not None

    def enter_mask_task(self) -> None:
        """Enter the familiar viewer-based Mask task with a local draft."""

        self.manual_fit_editor.commit_pending_parameter_edit()
        if self._fit_all_q_mutation_blocked():
            return
        self._discard_pending_manual_interaction()
        if self._mask_draft is not None:
            return
        if self._open_dataset is None or not self._open_dataset.mask_editable:
            return
        auto_mask = self._open_dataset.auto_mask
        if auto_mask is None:
            return
        try:
            self._mask_draft = MaskTaskDraft(auto_mask, self._open_dataset.dataset)
        except ValueError as error:
            show_message_dialog(self, "Mask", str(error))
            return
        self._mask_draft_owner = self._open_dataset
        self.dataset_view.set_mask_boundary_coordinates(
            self._mask_draft.boundary_coordinates
        )
        self.dataset_view.set_selection(self._mask_draft.selection)
        self.dataset_view.set_mask_inspection_mode(True)
        self._set_mask_tool("boundary", True)
        self._set_mask_operation("exclude", True)
        self.mask_task_bar.show()
        self._refresh_context_label()
        self.manual_fit_editor.set_mask_open(True)
        self._sync_mask_controls()
        self._sync_export_actions()

    def save_mask_task(self) -> bool:
        """Commit the current local draft into in-memory project state."""

        if (
            self._fit_all_q_mutation_blocked()
            or self._mask_draft is None
            or self._open_project is None
            or self._open_dataset is None
            or self._mask_draft_owner is not self._open_dataset
            or self._mask_draft.selection.dataset is not self._open_dataset.dataset
            or self._mask_boundary_preview_active
        ):
            return False
        self.dataset_view.cancel_active_mask_gesture()
        current = self.workspace.update_auto_mask(
            self._open_project,
            self._open_dataset,
            self._mask_draft.saved_state(),
        )
        self._open_dataset = current
        if current.auto_mask is None:
            return False
        self._mask_draft = MaskTaskDraft(current.auto_mask)
        self._mask_draft_owner = current
        self.dataset_view.set_mask_boundary_coordinates(
            self._mask_draft.boundary_coordinates
        )
        self._sync_mask_controls()
        self._refresh_manual_result_actions()
        return True

    def close_mask_task(self, decision: str | None = None) -> bool:
        """Leave the Mask task, prompting for task-local unsaved changes."""

        if self._mask_draft is None:
            return True
        if self._mask_draft_owner is not self._open_dataset:
            return False
        choice = decision
        if self._mask_draft.is_dirty and choice is None:
            choice = choose_dialog(
                self,
                "Save Mask Changes",
                "Save mask changes before closing?",
                (
                    DialogChoice("Cancel", "cancel"),
                    DialogChoice("Discard", "discard", destructive=True),
                    DialogChoice("Save", "save", default=True),
                ),
                cancel_value="cancel",
            )
        if choice == "cancel":
            return False
        self.dataset_view.cancel_active_mask_gesture()
        if choice == "save" and not self.save_mask_task():
            return False
        if self._open_dataset is not None:
            self.dataset_view.set_selection(
                None
                if self._open_dataset.auto_mask is None
                else self._open_dataset.auto_mask.selection,
            )
        self._teardown_mask_task()
        return True

    def _resolve_mask_task_transition(self, decision: str | None = None) -> bool:
        """Resolve a task before detaching it from its current DatasetState owner."""

        if self._mask_draft is None:
            return True
        if self._mask_draft_owner is not self._open_dataset:
            return False
        return self.close_mask_task(decision)

    def _teardown_mask_task(self) -> None:
        """Clear all task-local view state after a Mask task has been resolved."""

        self.dataset_view.cancel_active_mask_gesture()
        self.dataset_view.set_mask_inspection_mode(False)
        self.dataset_view.set_mask_tool(None)
        self.dataset_view.set_mask_boundary_coordinates(None)
        self._mask_draft = None
        self._mask_draft_owner = None
        self.mask_task_bar.hide()
        self._refresh_context_label()
        self.manual_fit_editor.set_mask_open(False)
        self._sync_mask_controls()
        self._refresh_manual_result_actions()
        self._sync_export_actions()

    def rerun_auto_mask(self, confirmed: bool = False) -> bool:
        """Replace the proposal after confirmation clears manual edits."""

        if (
            self._fit_all_q_mutation_blocked()
            or self._open_project is None
            or self._open_dataset is None
            or self._mask_draft is None
        ):
            return False
        if not confirmed:
            accepted = confirm_dialog(
                self,
                "Run AutoMask",
                "Run AutoMask again? This replaces the current AutoMask result and "
                "all manual Mask edits.",
                accept_text="Run AutoMask",
                destructive=True,
            )
            if not accepted:
                return False
        state = masking.create_auto_mask_state(self._open_dataset.dataset)
        try:
            # Validate the new core proposal before replacing the committed baseline.
            MaskTaskDraft(state, self._open_dataset.dataset)
            self.dataset_view.cancel_active_mask_gesture()
            current = self.workspace.update_auto_mask(
                self._open_project,
                self._open_dataset,
                state,
            )
            self._open_dataset = current
            if current.auto_mask is None:
                return False
            self._mask_draft = MaskTaskDraft(
                current.auto_mask,
                current.dataset,
            )
            self._mask_draft_owner = current
        except ValueError as error:
            show_message_dialog(self, "Run AutoMask", str(error))
            return False
        self.dataset_view.set_mask_boundary_coordinates(
            self._mask_draft.boundary_coordinates
        )
        self.dataset_view.set_selection(self._mask_draft.selection)
        self._sync_mask_controls()
        self._refresh_manual_result_actions()
        return True

    def _editing_target(
        self,
        project: ProjectState | None,
        dataset: DatasetState | None,
    ) -> tuple[ProjectState | None, DatasetState | None]:
        return (
            project or self._open_project,
            dataset or self._open_dataset,
        )

    def _manual_fit_capability(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> tuple[bool, str]:
        """Ask the public workflow boundary whether this dataset can own a draft."""

        workflow = self._workflow_project_for(project)
        try:
            open_manual_fit_draft(
                workflow,
                self._workflow_dataset(workflow, dataset),
            )
        except WorkflowError as error:
            return False, "\n".join(item.message for item in error.diagnostics)
        return True, "Open Fitting Parameters for the currently open Sample"

    def _auto_fit_capability(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> tuple[bool, str]:
        """Resolve the authoritative Single-Q context without running AutoFit."""

        workflow = self._workflow_project_for(project)
        sample = self._workflow_dataset(workflow, dataset)
        try:
            open_manual_fit_draft(workflow, sample)
        except WorkflowError as error:
            return False, "\n".join(item.message for item in error.diagnostics)
        if project is self._open_project and dataset is self._open_dataset:
            group_index = self.dataset_view.current_group_index
        else:
            view = self._sample_view_sessions.get(
                (project, dataset.workflow_dataset_id)
            )
            group_index = 0 if view is None else view.group_index
        resolution = resolve_manual_fit_context(
            workflow,
            sample,
            group_index,
        )
        if resolution.context is None:
            return False, "\n".join(item.message for item in resolution.diagnostics)
        return True, "Evaluate AutoFit candidates for the current Sample Group"

    def _sync_manual_fit_entry(self) -> None:
        """Keep Manual Fit menu and AutoFit action bound to the open dataset."""

        context_locked = self._fit_all_q_mutation_blocked()
        available = False
        if self._open_project is not None and self._open_dataset is not None:
            available, _detail = self._manual_fit_capability(
                self._open_project,
                self._open_dataset,
            )
        self.manual_fit_action.setEnabled(available and not context_locked)
        self.q_rebin_action.setEnabled(
            not context_locked
            and self._open_dataset is not None
            and self._open_dataset.dataset.role is SpectrumRole.SAMPLE
        )
        self._sync_auto_fit_entry()
        self._sync_export_actions()

    def _sync_auto_fit_entry(self) -> None:
        available = False
        tooltip = "Open a prepared Sample to use AutoFit"
        if self._open_project is not None and self._open_dataset is not None:
            available, tooltip = self._auto_fit_entry_for(
                self._open_project, self._open_dataset
            )
        for control in (self.auto_fit_action, self.auto_fit_button):
            control.setEnabled(available)
            control.setToolTip(tooltip)

    def _auto_fit_entry_for(
        self, project: ProjectState, dataset: DatasetState
    ) -> tuple[bool, str]:
        if self._fit_all_q_mutation_blocked():
            return False, "Wait for Fit to All Q to finish before running AutoFit"
        if self._has_unsaved_mask_edits():
            return False, "Save or discard Mask edits before running AutoFit"
        return self._auto_fit_capability(project, dataset)

    def _sync_header_controls(self) -> None:
        project, dataset = self._open_project, self._open_dataset
        sample = (
            dataset is not None
            and project is not None
            and dataset.dataset.role is SpectrumRole.SAMPLE
        )
        resolution_applied = False
        has_resolution = False
        has_result = False
        if sample and project is not None and dataset is not None:
            workflow = self._workflow_projects[project]
            resolution_applied = (
                applied_resolution(workflow, self._workflow_dataset(workflow, dataset))
                is not None
            )
            has_resolution = any(
                row.dataset.role is SpectrumRole.RESOLUTION for row in project.datasets
            )
            has_result = bool(self._export_result_items(project, dataset))

        for button, required in (
            (
                self.assign_q_button,
                dataset is not None and dataset.dataset.q_bins is None,
            ),
            (
                self.set_units_button,
                dataset is not None and dataset_units_are_unknown(dataset.dataset),
            ),
        ):
            button.setVisible(required)
            button.setEnabled(required and not self._fit_all_q_mutation_blocked())
        self.apply_resolution_button.setVisible(sample and not resolution_applied)
        self.apply_resolution_button.setEnabled(
            has_resolution and not self._fit_all_q_mutation_blocked()
        )
        self.apply_resolution_button.setToolTip(
            "Apply Resolution to the open Sample"
            if has_resolution
            else "Add or mark a reduced dataset as Resolution first."
        )
        self.auto_fit_button.setVisible(resolution_applied)
        self.parameter_viewer_button.setVisible(has_result)

    def _set_mask_tool(self, tool: str, enabled: bool) -> None:
        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        if not enabled:
            return
        for button, value in self._mask_tool_buttons():
            if tool == value:
                button.setChecked(True)
                break
        if tool in {"rectangle", "lasso"}:
            self._set_mask_operation("exclude", True)
        self.dataset_view.set_mask_tool(tool)

    def _sync_mask_tool_hint(self) -> None:
        view = self.dataset_view
        selected = view.drag_tool_group.checkedButton()
        for button, tool in (
            *self._mask_tool_buttons(),
            (view.box_zoom_button, "zoom"),
            (view.pan_button, "pan"),
        ):
            if button is selected:
                if (
                    tool in {"rectangle", "lasso"}
                    and self.mask_restore_button.isChecked()
                ):
                    tool += "-restore"
                self.mask_task_bar.set_tool_hint(tool)
                return

    def _sync_mask_operation_controls(self) -> None:
        self._sync_mask_tool_hint()
        enabled = (
            self.mask_rectangle_button.isChecked() or self.mask_lasso_button.isChecked()
        )
        for button, instruction in (
            (self.mask_exclude_button, "Exclude selected points"),
            (self.mask_restore_button, "Restore selected points"),
        ):
            button.setEnabled(enabled)
            button.setToolTip(
                instruction if enabled else "Select Rectangle or Lasso first"
            )

    def _set_mask_operation(self, operation: str, checked: bool) -> None:
        """Keep the persistent Rectangle/Lasso operation explicit and visible."""

        if (
            checked
            and not self._fit_all_q_mutation_blocked()
            and self._mask_draft is not None
        ):
            self.dataset_view.set_mask_operation(operation)

    def _set_mask_operation_feedback(self, text: str) -> None:
        """Reflect the effective temporary operation without adding passive text."""

        button = (
            self.mask_restore_button
            if text.startswith("Restore")
            else self.mask_exclude_button
        )
        button.setChecked(True)
        self._sync_mask_tool_hint()

    def _exclude_rectangle(
        self,
        group_index: int,
        lower_energy: float,
        upper_energy: float,
        lower_intensity: float,
        upper_intensity: float,
        operation: str,
    ) -> None:
        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        edit = (
            self._mask_draft.restore_rectangle
            if operation == "restore"
            else self._mask_draft.exclude_rectangle
        )
        self.dataset_view.cancel_active_mask_gesture()
        if edit(
            group_index,
            lower_energy=lower_energy,
            upper_energy=upper_energy,
            lower_intensity=lower_intensity,
            upper_intensity=upper_intensity,
        ):
            self._refresh_mask_preview()

    def _exclude_lasso(
        self,
        group_index: int,
        vertices: object,
        operation: str,
    ) -> None:
        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        edit = (
            self._mask_draft.restore_lasso
            if operation == "restore"
            else self._mask_draft.exclude_lasso
        )
        self.dataset_view.cancel_active_mask_gesture()
        if edit(group_index, vertices):
            self._refresh_mask_preview()

    @property
    def _mask_boundary_preview_active(self) -> bool:
        view = self.dataset_view
        return isValid(view) and view.mask_boundary_gesture_active

    def _preview_auto_boundary(
        self,
        group_index: int,
        side: object,
        energy: float,
    ) -> None:
        """Preview the handle and shading without publishing a fitting selection."""

        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        with self.dataset_view.canvas.gesture.cleanup_on_error():
            boundary_side = BoundarySide(str(side))
            try:
                selection, coordinates = self._mask_draft.preview_auto_boundary(
                    group_index,
                    side=boundary_side,
                    energy=energy,
                )
            except ValueError:
                return
            self.dataset_view.show_mask_boundary_preview(
                str(side), coordinates[group_index], selection
            )

    def _edit_auto_boundary(
        self,
        group_index: int,
        side: object,
        energy: float,
        *,
        typed: bool = False,
    ) -> None:
        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        boundary_side = BoundarySide(str(side))
        self.dataset_view.cancel_active_mask_gesture()
        try:
            self._mask_draft.set_auto_boundary(
                group_index,
                side=boundary_side,
                energy=energy,
            )
        except ValueError:
            if typed:
                self._show_boundary_crossing(boundary_side)
        self._refresh_mask_preview()

    def _edit_auto_boundary_value(
        self, group_index: int, side: object, text: str
    ) -> None:
        draft = self._mask_draft
        if (
            self._fit_all_q_mutation_blocked()
            or draft is None
            or group_index != self.dataset_view.current_group_index
        ):
            return
        try:
            energy = float(text.replace("−", "-"))
        except ValueError:
            energy = float("nan")
        if not np.isfinite(energy):
            show_message_dialog(self, "Invalid Value", "Enter a number.")
            return
        boundary_side = BoundarySide(str(side))
        bounds = draft.boundary_coordinates[group_index]
        if (
            energy > bounds.right_energy
            if boundary_side is BoundarySide.LEFT
            else energy < bounds.left_energy
        ):
            self._show_boundary_crossing(boundary_side)
            return
        self._edit_auto_boundary(group_index, side, energy, typed=True)

    def _show_boundary_crossing(self, side: BoundarySide) -> None:
        message = (
            "The left boundary must not be greater than the right boundary."
            if side is BoundarySide.LEFT
            else "The right boundary must not be smaller than the left boundary."
        )
        show_message_dialog(self, "Invalid Value", message)

    def _apply_mask_boundary_to_all_groups(
        self,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Apply the current energy boundary to every Group as one Mask edit."""

        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return False
        if not confirmed:
            accepted = confirm_dialog(
                self,
                "Apply to All Q",
                "Apply the current energy boundary to every Q?",
                accept_text="Apply to All Q",
            )
            if not accepted:
                return False
        try:
            self.dataset_view.cancel_active_mask_gesture()
            changed = self._mask_draft.apply_boundary_to_all_groups(
                self.dataset_view.current_group_index,
            )
        except ValueError as error:
            show_message_dialog(self, "Apply to All Q", str(error))
            return False
        if changed:
            self._refresh_mask_preview()
        return changed

    def _undo_mask(self) -> None:
        if (
            self._fit_all_q_mutation_blocked()
            or self._mask_draft is None
            or not self._mask_draft.can_undo
        ):
            return
        self.dataset_view.cancel_active_mask_gesture()
        self._mask_draft.undo()
        self._refresh_mask_preview()

    def _redo_mask(self) -> None:
        if (
            self._fit_all_q_mutation_blocked()
            or self._mask_draft is None
            or not self._mask_draft.can_redo
        ):
            return
        self.dataset_view.cancel_active_mask_gesture()
        self._mask_draft.redo()
        self._refresh_mask_preview()

    def _disable_auto_mask(self) -> None:
        """Record valid AUTO re-inclusions across all Groups in the local draft."""

        if (
            not self._fit_all_q_mutation_blocked()
            and self._mask_draft is not None
            and self._mask_draft.can_disable_auto_mask
        ):
            self.dataset_view.cancel_active_mask_gesture()
            if self._mask_draft.disable_auto_mask():
                self._refresh_mask_preview()

    def _reset_mask_group(self) -> None:
        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return
        group_index = self.dataset_view.current_group_index
        self.dataset_view.cancel_active_mask_gesture()
        if self._mask_draft.reset_group(group_index):
            self._refresh_mask_preview()

    def _reset_mask_all(self, confirmed: bool = False) -> bool:
        """Restore all Groups to the existing proposal after explicit confirmation."""

        if self._fit_all_q_mutation_blocked() or self._mask_draft is None:
            return False
        if self._mask_draft.has_manual_edits and not confirmed:
            accepted = confirm_dialog(
                self,
                "Reset All",
                "Discard all manual Mask edits and restore the AutoMask result?",
                accept_text="Reset All",
                destructive=True,
            )
            if not accepted:
                return False
        self.dataset_view.cancel_active_mask_gesture()
        if self._mask_draft.reset_all():
            self._refresh_mask_preview()
            return True
        return False

    def _refresh_mask_preview(self) -> None:
        if self._mask_draft is None:
            return
        self.dataset_view.set_mask_boundary_coordinates(
            self._mask_draft.boundary_coordinates
        )
        self.dataset_view.set_selection(self._mask_draft.selection)
        self._sync_mask_controls()
        self._refresh_manual_result_actions()

    def _sync_mask_controls(self, _group_index: int | None = None) -> None:
        self._sync_auto_fit_entry()
        draft = self._mask_draft
        can_undo = draft is not None and draft.can_undo
        can_redo = draft is not None and draft.can_redo
        self.mask_undo_button.setEnabled(can_undo)
        self.mask_redo_button.setEnabled(can_redo)
        self.undo_mask_action.setEnabled(can_undo)
        self.redo_mask_action.setEnabled(can_redo)
        self.mask_disable_auto_button.setEnabled(
            draft is not None and draft.can_disable_auto_mask,
        )
        self.mask_boundary_all_button.setEnabled(
            draft is not None
            and draft.can_apply_boundary_to_all_groups(
                self.dataset_view.current_group_index
            ),
        )

    def _refresh_context_label(self) -> None:
        if self._open_project is not None and self._open_dataset is not None:
            text = f"{self._open_project.name} · {self._open_dataset.name}"
        else:
            self.project_context_label.hide()
            return
        if self._mask_draft is not None:
            text += " · Mask editing"
        self.project_context_label.setText(text)
        self.project_context_label.setToolTip(text)
        self.project_context_label.setVisible(True)

    def _refresh_inspector_context(self, _group_index: int | None = None) -> None:
        if self._open_project is None or self._open_dataset is None:
            self.inspector_context_label.setText("Open a dataset to view its details.")
            self._inspector_source_details_available = False
            self.inspector_source_title.hide()
            self.inspector_source_metadata_label.hide()
            self._inspector_resolution_row.hide()
            self._sync_inspector_context_visibility()
            return
        role = (
            "Resolution data"
            if self._open_dataset.dataset.role is SpectrumRole.RESOLUTION
            else "Data"
        )
        self.inspector_context_label.setText(
            "\n".join(
                (
                    self._open_project.name,
                    self._open_dataset.name,
                    _dataset_source_detail(self._open_dataset),
                    f"{role} · {self.dataset_view.current_group_description}",
                )
            )
        )
        self.inspector_context_label.setToolTip(
            _dataset_source_tooltip(self._open_dataset)
        )
        metadata = self._open_dataset.dataset.source_metadata
        if metadata is None:
            self.inspector_source_title.hide()
            self.inspector_source_metadata_label.hide()
            details: tuple[str, ...] = ()
        else:
            details = tuple(
                f"{label}: {_compact_inspector_value(str(value))}"
                for label, value in (
                    ("File", metadata.source_filename),
                    ("Instrument", metadata.instrument),
                    ("Sample", metadata.sample),
                    ("Title", metadata.title),
                    (
                        "Temperature",
                        None
                        if metadata.temperature_kelvin is None
                        else f"{format_number(metadata.temperature_kelvin)} K",
                    ),
                    (
                        "Wavelength",
                        None
                        if metadata.wavelength_angstrom is None
                        else f"{format_number(metadata.wavelength_angstrom)} Å",
                    ),
                )
                if value is not None
            )
        if details:
            self._inspector_source_details_available = True
            self.inspector_source_title.show()
            self.inspector_source_metadata_label.setText("\n".join(details))
            self.inspector_source_metadata_label.show()
        else:
            self._inspector_source_details_available = False
            self.inspector_source_title.hide()
            self.inspector_source_metadata_label.hide()
        if self._open_dataset.dataset.role is not SpectrumRole.SAMPLE:
            self._inspector_resolution_row.hide()
            self._sync_inspector_context_visibility()
            return
        workflow = self._workflow_project_for(self._open_project)
        sample = self._workflow_dataset(workflow, self._open_dataset)
        association = next(
            (
                item
                for item in workflow.resolution_associations
                if item.sample_id == sample.dataset_id
            ),
            None,
        )
        self._inspector_resolution_row.show()
        self.inspector_resolution_button.setEnabled(
            not self._fit_all_q_mutation_blocked()
        )
        if association is None:
            self.inspector_resolution_button.setText("Apply Resolution…")
            self._inspector_resolution_row.set_name("No Resolution applied")
        else:
            self.inspector_resolution_button.setText("Replace Resolution…")
            resolution = next(
                (
                    item
                    for item in self._open_project.datasets
                    if item.workflow_dataset_id == association.resolution_id
                ),
                None,
            )
            filename = "Resolution"
            tooltip = None
            if resolution is not None:
                metadata = resolution.dataset.source_metadata
                filename = (
                    _inspector_source_filename(resolution.source_path)
                    if resolution.source_path is not None
                    else (metadata.source_filename if metadata is not None else None)
                    or resolution.name
                )
                if sys.platform == "win32" and resolution.source_path is not None:
                    tooltip = display_path(resolution.source_path)
            self._inspector_resolution_row.set_name(filename, tooltip=tooltip)
        self._sync_inspector_context_visibility()

    def _displayed_figure(self, role: str) -> _FigureView | None:
        dataset, project = self._open_dataset, self._open_project
        if dataset is None or project is None:
            return None
        view = self.dataset_view
        name = export_filename_part(dataset.name)
        result_entry = None
        viewer = None
        viewer_result = None
        if role == "overview":
            figure = view.overview_canvas.figure
        else:
            session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
            workspace = None if session is None else session.result_workspace
            if workspace is not None:
                result_entry = workspace.active_item
                if workspace.current is not None:
                    saved = workspace.associated_saved_result
                    name += "_" + export_filename_part(
                        saved.name if saved else "Untitled"
                    )
            if role == "parameters":
                viewer = self.parameter_viewer
                if (
                    viewer is None
                    or not isValid(viewer)
                    or not viewer.isVisible()
                    or viewer.derived is None
                ):
                    return None
                viewer_result = viewer.derived
                figure = viewer.canvas.figure
            else:
                figure = view.canvas.figure
        if not figure.axes:
            return None
        group = view.current_group_index if role == "spectrum" else None
        suffix = f"Q{group + 1:02}" if group is not None else role
        return _FigureView(
            role,
            project,
            dataset.workflow_dataset_id,
            f"{name}_{suffix}",
            group,
            figure,
            result_entry,
            viewer,
            viewer_result,
        )

    def _save_displayed_figure(self, role: str) -> None:
        displayed = self._displayed_figure(role)
        dataset = self._open_dataset
        if displayed is None or dataset is None:
            return
        save_figure(
            displayed.viewer if displayed.viewer is not None else self,
            displayed.figure,
            displayed.stem,
            dataset.source_path,
            self._export_settings,
            view_is_current=lambda: displayed.matches(self._displayed_figure(role)),
            fallback_parent=self,
            overview_chrome=(
                (lambda: self.dataset_view.overview_export_chrome)
                if role == "overview"
                else None
            ),
        )

    def _export_allowed(self) -> bool:
        return (
            self._mask_draft is None
            and not self._fit_all_q_mutation_blocked()
            and self._fit_all_q_thread is None
            and not any(
                dialog.is_running
                for dialog in self.findChildren(AutoFitCandidateDialog)
            )
        )

    def _export_result_items(
        self, project: ProjectState, dataset: DatasetState
    ) -> tuple[ResultItem, ...]:
        if dataset.dataset.role is not SpectrumRole.SAMPLE:
            return ()
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is None:
            return ()
        workspace = session.result_workspace
        untitled = workspace.untitled
        return (
            *sorted(workspace.saved_results, key=lambda entry: not entry.best),
            *(
                (untitled,)
                if untitled is not None
                and untitled.snapshot is not None
                and untitled.snapshot.result.fitted_count > 0
                else ()
            ),
        )

    def _has_exportable_results(self) -> bool:
        return any(
            self._export_result_items(project, dataset)
            for project in self.workspace.projects
            for dataset in project.datasets
        )

    def _sync_export_actions(self) -> None:
        self._sync_project_actions()
        self._sync_header_controls()
        self._refresh_project_modified()
        allowed = self._export_allowed()
        available = self._has_exportable_results()
        self.workspace.export_button.setVisible(available)
        self.workspace.export_button.setEnabled(available and allowed)
        self.export_action.setEnabled(available and allowed)
        view = self.parameter_viewer
        if view is not None:
            view.export_parameters_button.setEnabled(
                allowed and view.derived is not None
            )

    def _export_dataset_targets(
        self, project: ProjectState, datasets: Iterable[DatasetState]
    ) -> tuple[ExportTarget, ...]:
        return tuple(
            ExportTarget(project, dataset, item)
            for dataset in datasets
            for item in self._export_result_items(project, dataset) or (None,)
        )

    def show_export(self) -> None:
        if not self._export_allowed() or not self._has_exportable_results():
            return
        targets = tuple(
            target
            for project in self.workspace.projects
            for target in self._export_dataset_targets(project, project.datasets)
        )
        selected = self.workspace.selected_saved_results()
        if selected:
            checked = tuple(
                target
                for target in targets
                if any(
                    project is target.project
                    and dataset is target.dataset
                    and entry is target.item
                    for project, dataset, entry in selected
                )
            )
        else:
            checked = tuple(
                target
                for target in targets
                if target.project is self._open_project
                and target.dataset is self._open_dataset
                and isinstance(target.item, ResultWorkingCopy)
            )
        dialog = ExportDialog(self, targets, checked)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._run_export(
                    self,
                    dialog.selected_targets,
                    data=dialog.data_checkbox.isChecked(),
                    parameters=dialog.parameters_checkbox.isChecked(),
                )
        finally:
            dialog.deleteLater()

    def _export_workspace_rows(
        self,
        project: ProjectState,
        datasets: tuple[DatasetState, ...],
        entries: tuple[SavedFitResult, ...],
        parameters: bool,
    ) -> None:
        targets = (
            tuple(ExportTarget(project, datasets[0], entry) for entry in entries)
            if entries
            else self._export_dataset_targets(project, datasets)
        )
        self._run_export(self, targets, data=not parameters, parameters=parameters)

    def _export_viewer_parameters(self) -> None:
        view, project, dataset = (
            self.parameter_viewer,
            self._open_project,
            self._open_dataset,
        )
        if view is None or view.derived is None or project is None or dataset is None:
            return
        session = self._manual_sessions.get((project, dataset.workflow_dataset_id))
        if session is not None and session.result_workspace.active_item is not None:
            self._run_export(
                view,
                (ExportTarget(project, dataset, session.result_workspace.active_item),),
                data=False,
                parameters=True,
            )

    def _export_selection_is_current(self, targets: Iterable[ExportTarget]) -> bool:
        projects = self.workspace.projects
        for target in targets:
            project, dataset, item = target.project, target.dataset, target.item
            if project not in projects or dataset not in project.datasets:
                return False
            items = self._export_result_items(project, dataset)
            if (item is None and items) or (
                item is not None and not any(item is result for result in items)
            ):
                return False
        return True

    def _run_export(
        self,
        parent: QWidget,
        targets: tuple[ExportTarget, ...],
        *,
        data: bool,
        parameters: bool,
    ) -> None:
        if not self._export_allowed():
            return
        files = plan_files(targets, data=data, parameters=parameters)
        # No destination or save prompt for a stale Workspace context-menu action.
        targets = tuple(target for target in targets if data or target.item is not None)
        if not files or not self._export_selection_is_current(targets):
            return
        pending: dict[ManualFitSession, tuple[ResultItem, ...]] = {}
        lines: list[str] = []
        for target in targets:
            item = target.item
            if item is None or (
                isinstance(item, SavedFitResult) and item.modified_copy is None
            ):
                continue
            session = self._manual_sessions[
                (target.project, target.dataset.workflow_dataset_id)
            ]
            pending[session] = (*pending.get(session, ()), item)
            label = f"{item.name} *" if isinstance(item, SavedFitResult) else "Untitled"
            lines.append(f"{target.dataset.name} · {label}")
        if pending:
            if (
                not confirm_dialog(
                    parent,
                    "Unsaved Results",
                    "Exports use saved Results. Save these Results before exporting?\n"
                    + "\n".join(lines),
                    accept_text="Save and Export",
                )
                or not self._export_allowed()
            ):
                return
            replacements = self._save_result_items(pending)
            if replacements is None:
                return
            targets = tuple(
                replace(target, item=replacements[id(target.item)])
                if id(target.item) in replacements
                else target
                for target in targets
            )
            files = plan_files(targets, data=data, parameters=parameters)
            self._refresh_manual_fit()

        if not self._export_allowed() or not self._export_selection_is_current(targets):
            return
        measured = tuple(
            (target.dataset.name, self._export_resolution(target) is not None)
            for target in targets
            if target.item is None
            and target.dataset.dataset.role is SpectrumRole.SAMPLE
        )
        if not confirm_measured_only(parent, measured):
            return
        paths = choose_destinations(parent, files, self._export_settings)
        if (
            paths is not None
            and self._export_allowed()
            and self._export_selection_is_current(targets)
        ):
            write_exports(parent, files, paths, self._write_export)

    def _export_resolution(self, target: ExportTarget) -> ProjectDataset | None:
        workflow = self._workflow_project_for(target.project)
        return applied_resolution(
            workflow, self._workflow_dataset(workflow, target.dataset)
        )

    def _write_export(self, file: ExportFile, path: Path) -> None:
        target = file.target
        workflow = self._workflow_project_for(target.project)
        dataset = self._workflow_dataset(workflow, target.dataset)
        resolution = (
            applied_resolution(workflow, dataset)
            if dataset.dataset.role is SpectrumRole.SAMPLE
            else None
        )
        resolution_name = next(
            (
                entry.name
                for entry in target.project.datasets
                if resolution is not None
                and entry.workflow_dataset_id == resolution.dataset_id
            ),
            None,
        )
        if target.item is None:
            export_data(
                workflow,
                dataset,
                path,
                dataset_name=target.dataset.name,
                resolution_name=resolution_name,
            )
            return
        assert isinstance(target.item, SavedFitResult)
        workspace = self._manual_sessions[
            (target.project, target.dataset.workflow_dataset_id)
        ].result_workspace
        writer = export_parameters if file.parameters else export_data
        writer(
            workflow,
            dataset,
            path,
            dataset_name=target.dataset.name,
            resolution_name=resolution_name,
            workspace=workspace,
            item=target.item,
        )

    def _prompt_import_files(self) -> None:
        """Choose candidate Data or standalone Q Method files for a Project."""

        project = self.workspace.current_project
        if project is None:
            self._show_import_target_required()
            return
        patterns = " ".join(
            f"*{suffix}" for suffix in sorted(SUPPORTED_REDUCED_DATA_SUFFIXES)
        )
        paths, _selected_filter = QFileDialog.getOpenFileNames(
            self,
            "Import Data or Q Method Files",
            "",
            f"Reduced data ({patterns});;All files (*)",
        )
        if not paths:
            return
        result = self._import_paths_with_busy_feedback(
            tuple(Path(path) for path in paths),
            project,
        )
        if len(paths) > 1 or result.failures:
            self._show_import_result(result)

    def _prompt_import_folder(self) -> None:
        """Choose a folder and content-route its supported text files."""

        project = self.workspace.current_project
        if project is None:
            self._show_import_target_required()
            return
        directory = QFileDialog.getExistingDirectory(
            self,
            "Import Reduced Data Folder",
        )
        if not directory:
            return
        try:
            paths = _supported_reduced_data_files(Path(directory))
        except OSError as error:
            self._show_import_result(
                ImportBatchResult(
                    (),
                    (ImportBatchFailure(Path(directory), display_file_error(error)),),
                ),
            )
            return
        self._show_import_result(self._import_paths_with_busy_feedback(paths, project))

    def _import_paths_with_busy_feedback(
        self,
        paths: tuple[Path, ...],
        project: ProjectState,
    ) -> ImportBatchResult:
        """Keep synchronous import visibly acknowledged without fake progress."""

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return self.import_paths(paths, project=project)
        finally:
            QApplication.restoreOverrideCursor()

    def _show_import_target_required(self) -> None:
        show_message_dialog(
            self,
            "Select a Project",
            "Select a Project in the Workspace before importing data.",
        )

    def _show_import_result(self, result: ImportBatchResult) -> None:
        """Show one compact summary, with detailed core diagnostics when needed."""

        if not result.failures:
            show_message_dialog(self, "Import", result.summary)
            return
        show_message_dialog(
            self,
            "Import",
            f"{result.summary}\n\nSome files could not be imported.\n\n"
            f"{_format_batch_failures(result.failures)}",
        )

    def _on_theme_changed(self, _scheme: object) -> None:
        self._apply_workspace_state_colors()
        self._apply_dataset_view_theme()
        self._apply_control_icons()
        self._sync_inspector_controls(self.toggle_inspector_action.isChecked())

    def _apply_layout_defaults(self) -> None:
        """Apply the static production dimensions for owned task controls."""

        tokens = DEFAULT_LAYOUT_TOKENS
        self.mask_undo_button.setIconSize(
            QSize(tokens.control_icon_size, tokens.control_icon_size),
        )
        self.mask_redo_button.setIconSize(
            QSize(tokens.control_icon_size, tokens.control_icon_size),
        )
        for button in (
            self.apply_resolution_button,
            self.auto_fit_button,
            self.parameter_viewer_button,
            self.inspector_button,
        ):
            button.setFixedHeight(tokens.control_height)
        self.auto_fit_button.setMinimumWidth(
            self.apply_resolution_button.sizeHint().width()
        )
        self.inspector_button.setIconSize(
            QSize(tokens.control_icon_size, tokens.control_icon_size),
        )
        self._central_header_layout.setSpacing(tokens.row_spacing)
        self._inspector_layout.setSpacing(tokens.row_spacing)
        self.inspector_source_title.setContentsMargins(
            0,
            tokens.section_spacing,
            0,
            0,
        )

    def _apply_workspace_state_colors(self) -> None:
        tokens = tokens_for(self._appearance_controller.current_scheme)
        indicators = indicator_tokens_for(
            self._appearance_controller.current_scheme,
        )
        self.workspace.set_tree_state_colors(
            active_background=tokens.surface_selected,
            selection_background=tokens.workspace_selection,
            hover_background=tokens.workspace_hover,
            edited_color=tokens.text_secondary,
        )
        self.workspace.set_dataset_state_colors(
            required=indicators.error,
            ready=indicators.warning,
            partially_fit=indicators.accent,
            fully_fit=indicators.success,
        )

    def _apply_dataset_view_theme(self) -> None:
        tokens = tokens_for(self._appearance_controller.current_scheme)
        indicators = indicator_tokens_for(self._appearance_controller.current_scheme)
        self.dataset_view.set_view_tool_icon_color(tokens.text_secondary)
        self.dataset_view.set_overview_theme(
            surface=tokens.surface_central,
            text=tokens.text_primary,
            border=tokens.canvas_boundary,
            accent=tokens.accent,
            success=indicators.success,
            warning=indicators.warning,
            danger=indicators.error,
            muted=tokens.text_muted,
        )

    def _apply_control_icons(self) -> None:
        """Apply the small token-colored icon set used alongside action labels."""

        color = tokens_for(self._appearance_controller.current_scheme).text_secondary
        self.workspace.set_control_icon_color(color)
        indicators = indicator_tokens_for(
            self._appearance_controller.current_scheme,
        )
        self.manual_fit_editor.set_icon_colors(
            neutral=color,
            accent=indicators.accent,
            amber=indicators.warning,
            violet=indicators.violet,
        )
        apply_disclosure_icon(
            self.inspector_dataset_toggle,
            expanded=self.inspector_dataset_toggle.isChecked(),
            color=color,
        )
        apply_disclosure_icon(
            self.inspector_source_toggle,
            expanded=self.inspector_source_toggle.isChecked(),
            color=color,
        )
        self.mask_undo_button.setIcon(load_icon(IconName.UNDO, color))
        self.mask_redo_button.setIcon(load_icon(IconName.REDO, color))
        for button, icon in (
            (self.mask_rectangle_button, IconName.RECTANGLE),
            (self.mask_lasso_button, IconName.LASSO),
            (self.mask_boundary_button, IconName.BOUNDARY),
        ):
            button.setIcon(load_icon(icon, color))
        self.mask_task_bar.update_history_width()

    def _on_dataset_role_changed(
        self,
        project: ProjectState,
        previous: DatasetState,
        current: DatasetState,
    ) -> None:
        affected_sessions = self._manual_sessions_using_dataset(project, previous)
        manual_context_affected = any(
            session is self._active_manual_session for session in affected_sessions
        )
        workflow = self._workflow_project_for(project)
        if current.dataset.role is not SpectrumRole.SAMPLE:
            self._preserved_q_sources.pop(
                (project, current.workflow_dataset_id),
                None,
            )
            self._sample_view_sessions.pop(
                (project, current.workflow_dataset_id),
                None,
            )
        if manual_context_affected:
            self._discard_pending_manual_interaction()
        for session in affected_sessions:
            if (
                session.owner[1] == previous.workflow_dataset_id
                and current.dataset.role is not SpectrumRole.SAMPLE
            ):
                self._retire_manual_editing(session)
                if not session.result_workspace.saved_results:
                    self._manual_sessions.pop(session.owner, None)
            elif (
                session.owner[1] == previous.workflow_dataset_id
                and current.dataset.role is SpectrumRole.SAMPLE
                and not session.draft_available
            ):
                session.resume(
                    open_manual_fit_draft(
                        workflow,
                        self._workflow_dataset(workflow, current),
                    )
                )
                session.execution_by_group.clear()
                session.draft_available = True
            else:
                self._invalidate_manual_session(session)
        if self._open_project is project and self._open_dataset is previous:
            self._open_dataset = current
            self.dataset_view.replace_dataset(
                current.dataset,
                overview_source=self._preserved_q_sources.get(
                    (project, current.workflow_dataset_id),
                ),
                allow_group_count_change=(
                    len(previous.dataset.spectra) != len(current.dataset.spectra)
                ),
            )
            self.dataset_view.set_selection(
                None if current.auto_mask is None else current.auto_mask.selection,
            )
            self.dataset_view.set_mask_edit_available(current.mask_editable)
            self.edit_mask_action.setEnabled(
                current.mask_editable and not self._fit_all_q_mutation_blocked()
            )
            available, _tooltip = self._manual_fit_capability(project, current)
            if not available:
                self.close_manual_fit(
                    discard_session=not any(
                        session.result_workspace.saved_results
                        for session in affected_sessions
                        if session.owner[1] == previous.workflow_dataset_id
                    )
                )
            self._sync_manual_fit_entry()
            self._refresh_context_label()
            self._refresh_inspector_context()
            self._refresh_manual_fit()
        elif manual_context_affected:
            self._refresh_inspector_context()
            self._refresh_manual_fit()
        self._sync_export_actions()

    def _on_dataset_added(
        self,
        project: ProjectState,
        _dataset: DatasetState,
    ) -> None:
        """Register imported dataset identity before any later replacement."""

        self._workflow_project_for(project)
        self._sync_export_actions()

    def _on_dataset_updated(
        self,
        project: ProjectState,
        previous: DatasetState,
        current: DatasetState,
    ) -> None:
        affected_sessions = self._manual_sessions_using_dataset(project, previous)
        manual_context_affected = any(
            session is self._active_manual_session for session in affected_sessions
        )
        self._workflow_project_for(project)
        selection_only_update = (
            current.dataset is previous.dataset
            and current.auto_mask is not previous.auto_mask
        )
        safe_unit_replacement = (
            current.dataset.role is previous.dataset.role
            and _source_unit_identity(current.dataset)
            != _source_unit_identity(previous.dataset)
            and measured_point_correspondence_exactly_unchanged(
                previous.dataset,
                current.dataset,
            )
        )
        changed_selection_groups: tuple[int, ...] | None = None
        if selection_only_update:
            self._commit_explicit_fitting_selection(project, current)
            before_selection = (
                None if previous.auto_mask is None else previous.auto_mask.selection
            )
            after_selection = (
                None if current.auto_mask is None else current.auto_mask.selection
            )
            changed_selection_groups = _changed_fitting_selection_groups(
                before_selection,
                after_selection,
                len(current.dataset.spectra),
            )
        elif safe_unit_replacement:
            # Unit correction intentionally replaces dataset identity. The
            # Workspace has already rebound the point-indexed selection after
            # exact measured correspondence was proven, so recommit that fresh
            # selection only on this explicit safe metadata path.
            self._commit_explicit_fitting_selection(project, current)
        if manual_context_affected:
            self._discard_pending_manual_interaction()
        for session in affected_sessions:
            group_indices = (
                changed_selection_groups
                if selection_only_update
                and session.owner[1] == previous.workflow_dataset_id
                else None
            )
            if session.owner[1] == previous.workflow_dataset_id and (
                current.dataset.role is not SpectrumRole.SAMPLE
                or len(session.draft.setups) != len(current.dataset.spectra)
            ):
                self._retire_manual_editing(session)
            else:
                self._invalidate_manual_session(session, group_indices)
        if self._open_project is project and self._open_dataset is previous:
            self._open_dataset = current
            if (
                self._mask_draft_owner is previous
                and current.dataset is previous.dataset
            ):
                self._mask_draft_owner = current
            elif self._mask_draft_owner is previous:
                # Every supported scientific replacement is preflighted above.
                # Do not retain a draft whose selection is bound to old arrays.
                self._teardown_mask_task()
            self.dataset_view.replace_dataset(
                current.dataset,
                overview_source=self._preserved_q_sources.get(
                    (project, current.workflow_dataset_id),
                ),
                allow_group_count_change=(
                    len(previous.dataset.spectra) != len(current.dataset.spectra)
                ),
            )
            self.dataset_view.set_selection(
                None if current.auto_mask is None else current.auto_mask.selection,
            )
            self.dataset_view.set_mask_edit_available(current.mask_editable)
            self.edit_mask_action.setEnabled(
                current.mask_editable and not self._fit_all_q_mutation_blocked()
            )
            available, _tooltip = self._manual_fit_capability(project, current)
            if not available and self._active_manual_session is not None:
                session = self._active_manual_session
                self._retire_manual_editing(session)
                self.close_manual_fit(
                    discard_session=not session.result_workspace.saved_results
                )
            self._refresh_context_label()
            self._refresh_inspector_context()
            self._refresh_manual_fit()
        elif manual_context_affected:
            self._refresh_inspector_context()
            self._refresh_manual_fit()

        self._refresh_project_modified()

    def _on_dataset_renamed(
        self,
        project: ProjectState,
        previous: DatasetState,
        current: DatasetState,
    ) -> None:
        if self._open_project is project and self._open_dataset is previous:
            self._open_dataset = current
            if self._mask_draft_owner is previous:
                self._mask_draft_owner = current
            self._refresh_context_label()
            self._refresh_inspector_context()
            self._refresh_parameter_viewer()

        self._refresh_project_modified()

    def _on_project_renamed(self, project: ProjectState) -> None:
        self._refresh_project_modified()
        if self._open_project is project:
            self._refresh_context_label()
            self._refresh_inspector_context()

    def _configure_native_window_chrome(self) -> None:
        """Use Qt's safe native title integration where macOS supports it."""
        if sys.platform == "darwin":
            self.setUnifiedTitleAndToolBarOnMac(True)
            self.setWindowTitle("[*]")
        else:
            self.setWindowTitle("ezQENS[*]")

    def _show_about(self) -> None:
        show_message_dialog(
            self,
            "About ezQENS",
            "ezQENS\nStandardized analysis of reduced QENS data.",
        )


def _source_unit_identity(
    dataset: ReducedDataset,
) -> tuple[tuple[str, str, str], ...]:
    """Return only declared measured-unit identity for safe metadata routing."""

    return tuple(
        (
            spectrum.energy_unit,
            spectrum.intensity_unit,
            spectrum.uncertainty_unit,
        )
        for spectrum in dataset.spectra
    )


def _manual_interaction_blocker_message(
    diagnostics: tuple[WorkflowDiagnostic, ...],
) -> str:
    """Present typed interaction blockers as concise user actions."""

    actions = {
        WorkflowDiagnosticCode.FITTING_SELECTION_UNAVAILABLE: (
            "Prepare or save a usable Mask for this Sample before adding this "
            "fitting function."
        ),
        WorkflowDiagnosticCode.NO_APPLIED_RESOLUTION: (
            "Apply a Resolution to this Sample before adding Elastic or Lorentzian."
        ),
        WorkflowDiagnosticCode.ASSOCIATED_RESOLUTION_INVALID: (
            "Reapply a valid Resolution to this Sample before adding this fitting "
            "function."
        ),
        WorkflowDiagnosticCode.RESOLUTION_PREPARATION_FAILED: (
            "The applied Resolution cannot be prepared for this Sample and Group."
        ),
        WorkflowDiagnosticCode.SAMPLE_ROLE_REQUIRED: (
            "Open a Sample dataset before adding this fitting function."
        ),
        WorkflowDiagnosticCode.INVALID_GROUP: (
            "Select a valid Group before adding this fitting function."
        ),
    }
    messages = tuple(actions.get(item.code, item.message) for item in diagnostics)
    return "\n".join(dict.fromkeys(messages))


def _format_import_diagnostics(diagnostics: tuple[ImportDiagnostic, ...]) -> str:
    lines: list[str] = []
    for diagnostic in diagnostics:
        location = []
        if diagnostic.group is not None:
            location.append(f"group {diagnostic.group}")
        if diagnostic.row is not None:
            location.append(f"row {diagnostic.row}")
        if diagnostic.column is not None:
            location.append(f"column {diagnostic.column}")
        context = f" ({', '.join(location)})" if location else ""
        lines.append(
            f"{diagnostic.severity.value.title()}: {diagnostic.message}{context}"
        )
    return "\n".join(lines)


def _format_batch_failures(failures: tuple[ImportBatchFailure, ...]) -> str:
    """Keep file context attached to the core diagnostic for batch inspection."""

    return "\n\n".join(
        f"{display_path(failure.path, posix='name')}\n{failure.detail}"
        for failure in failures
    )


def _compact_inspector_value(value: str, limit: int = 72) -> str:
    """Keep optional Source metadata compact in the narrow Inspector column."""

    text = value.strip()
    if len(text) <= limit:
        return text
    return f"{text[: limit - 1].rstrip()}…"


def _same_project_file(first: Path, second: Path) -> bool:
    """Compare file identity even if a path cannot be inspected."""

    try:
        return os.path.samefile(first, second)
    except (OSError, RuntimeError, ValueError):
        pass
    try:
        return first.resolve() == second.resolve()
    except (OSError, RuntimeError, ValueError):
        pass
    try:
        return str(first.absolute()) == str(second.absolute())
    except (OSError, RuntimeError, ValueError):
        # A relative path may have lost its working directory.
        return str(first) == str(second)


def _supported_reduced_data_files(directory: Path) -> tuple[Path, ...]:
    """Return candidate text files for the parser-backed import router."""

    return tuple(
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.casefold() in SUPPORTED_REDUCED_DATA_SUFFIXES
    )


def _inspector_source_filename(path: str | Path) -> str:
    return PureWindowsPath(path).name


def _dataset_source_detail(dataset: DatasetState) -> str:
    if dataset.source_path is not None:
        return f"Source: {_inspector_source_filename(dataset.source_path)}"
    source = dataset.dataset.source_reference
    if source is None:
        return "Source unavailable"
    return f"Source: {_inspector_source_filename(source)}"


def _dataset_source_tooltip(dataset: DatasetState) -> str:
    """Return the unshortened source reference for the Inspector tooltip."""

    if dataset.source_path is not None:
        return f"Source: {display_path(dataset.source_path)}"
    source = dataset.dataset.source_reference
    return "" if source is None else f"Source: {source}"
