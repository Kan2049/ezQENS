"""Workspace sidebar and the minimal in-memory project/data state."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QItemSelectionModel,
    QMimeData,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSignalBlocker,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QHelpEvent,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionToolButton,
    QStyleOptionViewItem,
    QToolButton,
    QToolTip,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ezqens.batch import MultiQFitStatus
from ezqens.domain import (
    DiagnosticSeverity,
    ImportDiagnostic,
    QBins,
    ReducedDataset,
    SpectrumRole,
)
from ezqens.gui.display_format import dataset_units_are_unknown
from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.masking import (
    create_auto_mask_state,
    mask_task_available,
    rebind_auto_mask_state,
)
from ezqens.gui.path_display import display_path
from ezqens.gui.result_presentation import saved_result_has_changes
from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS, LIGHT_TOKENS
from ezqens.workflow import AutoMaskState, ResultSnapshot, SavedFitResult

PROJECT_INDEX_ROLE = Qt.ItemDataRole.UserRole
ITEM_KIND_ROLE = Qt.ItemDataRole.UserRole + 1
DATASET_INDEX_ROLE = Qt.ItemDataRole.UserRole + 2
ACTIVE_DATASET_ROLE = Qt.ItemDataRole.UserRole + 3
Q_METHOD_INDEX_ROLE = Qt.ItemDataRole.UserRole + 4
SAVED_RESULT_ENTRY_ROLE = Qt.ItemDataRole.UserRole + 5
DATASET_ID_ROLE = Qt.ItemDataRole.UserRole + 6
Q_METHOD_MIME_TYPE = "application/x-ezqens-q-method"


class DatasetAnalysisState(Enum):
    """Presentation-only coverage state for the normal analysis workflow."""

    REQUIRED = "red"
    READY = "yellow"
    PARTIALLY_FIT = "blue"
    FULLY_FIT = "green"
    COMPLETE = "complete"


_STATE_ICON_SIZE = 12
_state_icon_cache: dict[str, QIcon] = {}


def _paint_centered_action_content(
    button: QAbstractButton,
    painter: QPainter,
    text_rect: QRect,
    *,
    icon: QIcon,
    text: str,
    palette: QPalette,
    state: QStyle.StateFlag,
) -> None:
    """Paint an anchored icon and independently centered action label."""

    icon_size = button.iconSize()
    icon_inset = DEFAULT_LAYOUT_TOKENS.control_icon_left_inset
    icon_rect = QRect(
        text_rect.left() + icon_inset,
        text_rect.top() + (text_rect.height() - icon_size.height()) // 2,
        icon_size.width(),
        icon_size.height(),
    )
    if not icon.isNull():
        icon_mode = QIcon.Mode.Normal
        if not button.isEnabled():
            icon_mode = QIcon.Mode.Disabled
        elif state & QStyle.StateFlag.State_Sunken:
            icon_mode = QIcon.Mode.Selected
        elif state & QStyle.StateFlag.State_MouseOver:
            icon_mode = QIcon.Mode.Active
        icon_state = QIcon.State.On if button.isChecked() else QIcon.State.Off
        icon.paint(
            painter,
            icon_rect,
            Qt.AlignmentFlag.AlignCenter,
            icon_mode,
            icon_state,
        )
    button.style().drawItemText(
        painter,
        text_rect,
        Qt.AlignmentFlag.AlignCenter,
        palette,
        button.isEnabled(),
        text,
        QPalette.ColorRole.ButtonText,
    )


class CenteredActionButton(QPushButton):
    """A normal action button with a fixed icon and independently centered text."""

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt virtual.
        option = QStyleOptionButton()
        self.initStyleOption(option)
        icon = self.icon()
        text = self.text()
        option.icon = QIcon()
        option.text = ""

        painter = QPainter(self)
        self.style().drawControl(
            QStyle.ControlElement.CE_PushButton,
            option,
            painter,
            self,
        )
        _paint_centered_action_content(
            self,
            painter,
            self.contentsRect(),
            icon=icon,
            text=text,
            palette=option.palette,
            state=option.state,
        )
        painter.end()


class SplitDataButton(QToolButton):
    """A compact split button with independent icon and label alignment."""

    def showMenu(self) -> None:  # noqa: N802 - Qt virtual method spelling.
        menu = self.menu()
        if menu is None:
            return
        menu.popup(self.menu_popup_position(menu.sizeHint()))

    def menu_popup_position(self, menu_size: QSize) -> QPoint:
        """Return the compact menu origin aligned to the split button's right edge."""

        return self.mapToGlobal(
            QPoint(self.width() - menu_size.width(), self.height()),
        )

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt virtual method.
        """Use the same icon and label placement as the Project button."""

        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        icon = self.icon()
        text = self.text()
        option.icon = QIcon()
        option.text = ""

        painter = QPainter(self)
        self.style().drawComplexControl(
            QStyle.ComplexControl.CC_ToolButton,
            option,
            painter,
            self,
        )
        _paint_centered_action_content(
            self,
            painter,
            self.contentsRect(),
            icon=icon,
            text=text,
            palette=option.palette,
            state=option.state,
        )
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Own the arrow hit target so Qt cannot substitute a left-aligned popup."""

        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        _main_rect, menu_rect = self._action_rects(option)
        if event.button() is Qt.MouseButton.LeftButton and menu_rect.contains(
            event.position().toPoint()
        ):
            self.showMenu()
            event.accept()
            return
        super().mousePressEvent(event)

    def _action_rects(self, option: QStyleOptionToolButton) -> tuple[QRect, QRect]:
        """Return the existing main and menu hit regions from the active style."""

        main_rect = self.contentsRect()
        menu_rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ToolButton,
            option,
            QStyle.SubControl.SC_ToolButtonMenu,
            self,
        )
        if not menu_rect.isEmpty():
            if self.layoutDirection() is Qt.LayoutDirection.LeftToRight:
                main_rect.setRight(menu_rect.left() - 1)
            else:
                main_rect.setLeft(menu_rect.right() + 1)
        return main_rect, menu_rect


_WORKSPACE_ROW_STYLE_STATES = (
    QStyle.StateFlag.State_Selected
    | QStyle.StateFlag.State_HasFocus
    | QStyle.StateFlag.State_KeyboardFocusChange
    | QStyle.StateFlag.State_Sunken
    | QStyle.StateFlag.State_MouseOver
)


class WorkspaceTree(QTreeWidget):
    """Native tree drag target for applying a reusable Q Method to a dataset."""

    q_method_dropped = Signal(int, int, int, int)
    removal_requested = Signal(object)
    result_removal_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selection_anchor = QPersistentModelIndex()
        self._hovered_row = QPersistentModelIndex()
        self._handled_selection_press = False
        self.active_background = QColor(LIGHT_TOKENS.surface_selected)
        self.selection_background = QColor(LIGHT_TOKENS.workspace_selection)
        self.hover_background = QColor(LIGHT_TOKENS.workspace_hover)
        self.setMouseTracking(True)
        self.entered.connect(self._set_hovered_row)
        self.viewportEntered.connect(lambda: self._set_hovered_row(QModelIndex()))

    def _set_hovered_row(self, index: QModelIndex) -> None:
        row = QPersistentModelIndex(index.siblingAtColumn(0))
        if row != self._hovered_row:
            self._hovered_row = row
            self.viewport().update()

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802 - Qt virtual.
        if event.type() == QEvent.Type.Leave:
            self._set_hovered_row(QModelIndex())
        return super().viewportEvent(event)

    def drawRow(  # noqa: N802 - Qt virtual.
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        selected = self.selectionModel().isSelected(index)
        active = bool(index.data(ACTIVE_DATASET_ROLE))
        hovered = index == self._hovered_row
        if active or selected or hovered:
            color = (
                self.active_background
                if active
                else self.selection_background
                if selected
                else self.hover_background
            )
            painter.save()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            radius = DEFAULT_LAYOUT_TOKENS.control_radius
            painter.drawRoundedRect(option.rect.adjusted(1, 1, -1, -1), radius, radius)
            painter.restore()
        content = QStyleOptionViewItem(option)
        content.state &= ~_WORKSPACE_ROW_STYLE_STATES
        super().drawRow(painter, content, index)

    def drawBranches(  # noqa: N802 - Qt virtual.
        self, painter: QPainter, rect: QRect, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        # Keep disclosure independent of the platform's selected-row painting.
        if not self.rootIsDecorated() and not index.parent().isValid():
            return
        item = self.itemFromIndex(index)
        if item is None:
            return
        branch = QRect(0, 0, self.indentation(), rect.height())
        rtl = self.layoutDirection() is Qt.LayoutDirection.RightToLeft
        if rtl:
            branch.moveTopLeft(rect.topLeft())
        else:
            branch.moveTopRight(rect.topRight())
        entry = index.data(SAVED_RESULT_ENTRY_ROLE)
        if isinstance(entry, SavedFitResult) and entry.best:
            painter.save()
            painter.setFont(self.font())
            painter.setPen(self.palette().color(QPalette.ColorRole.Text))
            painter.drawText(branch, Qt.AlignmentFlag.AlignCenter, "★")
            painter.restore()
            return
        policy = item.childIndicatorPolicy()
        if policy is QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator or (
            policy
            is QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicatorWhenChildless
            and not self.model().hasChildren(index)
        ):
            return

        indicator = QRect(0, 0, 10, 10)
        indicator.moveCenter(branch.center())
        expanded = item.isExpanded()
        name = IconName.CHEVRON_DOWN if expanded else IconName.CHEVRON_RIGHT
        color = self.palette().color(QPalette.ColorRole.Text).name()
        icon = load_icon(name, color)
        if rtl and not expanded:
            painter.save()
            painter.translate(indicator.left() + indicator.right() + 1, 0)
            painter.scale(-1, 1)
            icon.paint(painter, indicator)
            painter.restore()
        else:
            icon.paint(painter, indicator)

    def select_object_for_menu(self, item: QTreeWidgetItem) -> None:
        """Keep a selected range, or select just the context-menu row."""

        if not item.isSelected() or not self._same_selection_scope(item):
            self.clearSelection()
            item.setSelected(True)
            self._selection_anchor = QPersistentModelIndex(self.indexFromItem(item))
        self.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)

    def _same_selection_scope(self, item: QTreeWidgetItem) -> bool:
        return all(
            row.parent() is item.parent()
            and row.data(0, ITEM_KIND_ROLE) == item.data(0, ITEM_KIND_ROLE)
            for row in self.selectedItems()
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        item = self.itemAt(event.position().toPoint())
        self._handled_selection_press = False
        if item is not None and item.data(0, ITEM_KIND_ROLE) in {
            "dataset",
            "saved_result",
        }:
            if event.button() is Qt.MouseButton.RightButton:
                self.select_object_for_menu(item)
                self._handled_selection_press = True
                event.accept()
                return
            if event.button() is Qt.MouseButton.LeftButton:
                modifiers = event.modifiers()
                if modifiers & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.MetaModifier
                    | Qt.KeyboardModifier.ShiftModifier
                ):
                    self._select_object_range(item, modifiers)
                    self._handled_selection_press = True
                    self.setFocus()
                    event.accept()
                    return
                self._selection_anchor = QPersistentModelIndex(self.indexFromItem(item))
        else:
            self._selection_anchor = QPersistentModelIndex()
        super().mousePressEvent(event)

    def _select_object_range(
        self, item: QTreeWidgetItem, modifiers: Qt.KeyboardModifier
    ) -> None:
        """Select sibling Datasets or Results without emitting a load request."""

        parent = item.parent()
        assert parent is not None
        if not self._same_selection_scope(item):
            self.clearSelection()
            self._selection_anchor = QPersistentModelIndex()
        anchor_index = self._selection_anchor
        model = anchor_index.model()
        anchor = (
            None
            if model is None
            else self.itemFromIndex(
                model.index(
                    anchor_index.row(), anchor_index.column(), anchor_index.parent()
                )
            )
        )
        if (
            modifiers & Qt.KeyboardModifier.ShiftModifier
            and anchor is not None
            and anchor.parent() is parent
        ):
            lower, upper = sorted(
                (parent.indexOfChild(anchor), parent.indexOfChild(item))
            )
            self.clearSelection()
            for index in range(lower, upper + 1):
                child = parent.child(index)
                if child is not None:
                    child.setSelected(True)
        else:
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                self.clearSelection()
                item.setSelected(True)
            else:
                item.setSelected(not item.isSelected())
            self._selection_anchor = QPersistentModelIndex(self.indexFromItem(item))
        self.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._handled_selection_press:
            self._handled_selection_press = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        item = self.itemAt(event.position().toPoint())
        if (
            item is not None
            and item.data(0, ITEM_KIND_ROLE) in {"dataset", "saved_result"}
            and event.modifiers()
            & (
                Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.MetaModifier
                | Qt.KeyboardModifier.ShiftModifier
            )
        ):
            self._handled_selection_press = True
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mimeData(self, items: Sequence[QTreeWidgetItem]) -> QMimeData:  # noqa: N802
        mime = super().mimeData(items)
        if len(items) != 1:
            return mime
        item = items[0]
        if item.data(0, ITEM_KIND_ROLE) != "q_method":
            return mime
        project_index = item.data(0, PROJECT_INDEX_ROLE)
        method_index = item.data(0, Q_METHOD_INDEX_ROLE)
        if isinstance(project_index, int) and isinstance(method_index, int):
            mime.setData(
                Q_METHOD_MIME_TYPE,
                QByteArray(f"{project_index}:{method_index}".encode()),
            )
        return mime

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(Q_METHOD_MIME_TYPE):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        target = self.itemAt(event.position().toPoint())
        if (
            event.mimeData().hasFormat(Q_METHOD_MIME_TYPE)
            and target is not None
            and target.data(0, ITEM_KIND_ROLE) == "dataset"
        ):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        target = self.itemAt(event.position().toPoint())
        if target is None or not event.mimeData().hasFormat(Q_METHOD_MIME_TYPE):
            super().dropEvent(event)
            return
        source_project, method_index = _q_method_drag_indices(event)
        target_project = target.data(0, PROJECT_INDEX_ROLE)
        target_dataset = target.data(0, DATASET_INDEX_ROLE)
        if (
            target.data(0, ITEM_KIND_ROLE) == "dataset"
            and source_project is not None
            and method_index is not None
            and isinstance(target_project, int)
            and isinstance(target_dataset, int)
        ):
            self.q_method_dropped.emit(
                source_project,
                method_index,
                target_project,
                target_dataset,
            )
            event.acceptProposedAction()
            return
        event.ignore()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Route activation and removal keys through the existing row actions."""

        if self.state() is QAbstractItemView.State.EditingState:
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            item = self.currentItem()
            if item is not None and item.data(0, ITEM_KIND_ROLE) in {
                "dataset",
                "saved_result",
            }:
                column = self.currentColumn()
                self._selection_anchor = QPersistentModelIndex(self.indexFromItem(item))
                self.setCurrentItem(
                    item, column, QItemSelectionModel.SelectionFlag.ClearAndSelect
                )
                self.itemClicked.emit(item, column)
                event.accept()
                return
        if event.key() in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace}:
            rows = tuple(self.selectedItems())
            if self.hasFocus() and rows:
                if all(row.data(0, ITEM_KIND_ROLE) == "saved_result" for row in rows):
                    self.result_removal_requested.emit(rows)
                elif len(rows) == 1 and rows[0].data(0, ITEM_KIND_ROLE) in {
                    "project",
                    "dataset",
                    "q_method",
                }:
                    self.removal_requested.emit(rows[0])
            event.accept()
            return
        super().keyPressEvent(event)


class WorkspaceItemDelegate(QStyledItemDelegate):
    """Draw active/open and selected tree rows as distinct visual states."""

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        styled_option = QStyleOptionViewItem(option)
        styled_option.state &= ~_WORKSPACE_ROW_STYLE_STATES
        super().paint(painter, styled_option, index)

    def helpEvent(  # noqa: N802 - Qt virtual.
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        if index.column() == 0:
            styled_option = QStyleOptionViewItem(option)
            self.initStyleOption(styled_option, index)
            text_rect = view.style().subElementRect(
                QStyle.SubElement.SE_ItemViewItemText, styled_option, view
            )
            name = styled_option.text
            if styled_option.fontMetrics.horizontalAdvance(name) > text_rect.width():
                details = index.data(Qt.ItemDataRole.ToolTipRole)
                tooltip = name
                if isinstance(details, str) and details:
                    tooltip = (
                        details if details.startswith(name) else f"{name}\n{details}"
                    )
                QToolTip.showText(event.globalPos(), tooltip, view.viewport())
                return True
        return super().helpEvent(event, view, option, index)


@dataclass(frozen=True, eq=False)
class DatasetState:
    """One imported reduced dataset displayed in a Project's Data branch."""

    name: str
    dataset: ReducedDataset
    source_order: int = 0
    source_path: Path | None = None
    auto_mask: AutoMaskState | None = None
    workflow_dataset_id: str = field(
        default_factory=lambda: f"dataset-{uuid4().hex}",
    )

    @property
    def mask_editable(self) -> bool:
        """Return whether this Sample has the stored baseline required by Mask."""

        return (
            self.dataset.role is SpectrumRole.SAMPLE
            and self.auto_mask is not None
            and mask_task_available(self.auto_mask, self.dataset)
        )


@dataclass(frozen=True, eq=False)
class QMethodState:
    """One explicit, reusable in-memory Q assignment."""

    name: str
    q_bins: QBins


@dataclass(eq=False)
class ProjectState:
    """Minimum in-memory Project state used by the current GUI slice."""

    name: str
    datasets: list[DatasetState] = field(default_factory=list)
    q_methods: list[QMethodState] = field(default_factory=list)


class WorkspaceSidebar(QWidget):
    """Persistent project navigator with an intentional empty state."""

    project_created = Signal(object)
    project_selected = Signal(object)
    project_renamed = Signal(object)
    import_files_requested = Signal()
    import_folder_requested = Signal()
    export_requested = Signal()
    export_rows_requested = Signal(object, object, object, bool)
    dataset_analysis_changed = Signal()
    q_methods_changed = Signal()
    dataset_open_requested = Signal(object, object)
    saved_result_open_requested = Signal(object, object, object)
    saved_result_delete_requested = Signal(object, object, object)
    saved_results_delete_requested = Signal(object, object, object)
    saved_result_rename_requested = Signal(object, object, object)
    saved_result_best_requested = Signal(object, object, object)
    saved_result_revert_requested = Signal(object, object, object)
    dataset_fresh_requested = Signal(object, object)
    dataset_added = Signal(object, object)
    dataset_role_changed = Signal(object, object, object)
    dataset_role_change_requested = Signal(object, object, object)
    dataset_renamed = Signal(object, object, object)
    dataset_updated = Signal(object, object, object)
    units_requested = Signal(object, object)
    q_assignment_requested = Signal(object, object)
    mask_edit_requested = Signal(object, object)
    manual_fit_requested = Signal(object, object)
    auto_fit_requested = Signal(object, object)
    apply_resolution_requested = Signal(object, object)
    q_method_dropped = Signal(object, object, object)
    project_removal_requested = Signal(object)
    dataset_removal_requested = Signal(object, object)
    q_method_removal_requested = Signal(object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspaceSidebar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setMinimumWidth(180)
        self.setMaximumWidth(420)
        self._can_close_project: Callable[[ProjectState], bool] = lambda _project: True
        self.result_mutation_blocked: Callable[[], bool] = lambda: False
        self.auto_fit_availability: Callable[
            [ProjectState, DatasetState], tuple[bool, str]
        ] = lambda _project, _dataset: (True, "")
        self._projects: list[ProjectState] = []
        self._project_items: list[QTreeWidgetItem] = []
        self._data_items: list[QTreeWidgetItem] = []
        self._methods_items: list[QTreeWidgetItem] = []
        self._analysis_state_colors = {
            DatasetAnalysisState.REQUIRED: "#a54a4a",
            DatasetAnalysisState.READY: "#47785a",
            DatasetAnalysisState.PARTIALLY_FIT: "#496d91",
            DatasetAnalysisState.FULLY_FIT: "#47785a",
            DatasetAnalysisState.COMPLETE: "#47785a",
        }
        self._result_partial_color = "#a56c1d"
        self._active_project: ProjectState | None = None
        self._active_dataset: DatasetState | None = None
        self._scientific_replacement_resolver: (
            Callable[[ProjectState, DatasetState], DatasetState | None] | None
        ) = None
        self._replacement_guard: (
            Callable[[ProjectState, DatasetState, ReducedDataset], bool] | None
        ) = None
        self._fitting_started_resolver: (
            Callable[[ProjectState, DatasetState], bool] | None
        ) = None
        self._saved_results_resolver: (
            Callable[[ProjectState, DatasetState], tuple[SavedFitResult, ...]] | None
        ) = None
        self._active_result_resolver: (
            Callable[[ProjectState, DatasetState], SavedFitResult | None] | None
        ) = None
        self._can_export: Callable[[], bool] = lambda: False
        self._has_export_results: Callable[[ProjectState, DatasetState], bool] = (
            lambda _project, _dataset: False
        )

        title = QLabel("ezQENS")
        title.setObjectName("workspaceTitle")

        self.new_project_button = CenteredActionButton("Project")
        self.new_project_button.setObjectName("newProjectButton")
        self.new_project_button.setToolTip("Create a new Project")
        self.new_project_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.new_project_button.clicked.connect(self.new_project)

        self.import_data_button = SplitDataButton()
        self.import_data_button.setObjectName("importDataButton")
        self.import_data_button.setProperty("controlKind", "split")
        self.import_data_button.setText("Import")
        self.import_data_button.setToolTip("Import reduced data files")
        self.import_data_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
        )
        self.import_data_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.import_data_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.MenuButtonPopup,
        )
        self.import_data_button.clicked.connect(self.import_files_requested.emit)
        import_menu = QMenu(self.import_data_button)
        files_action = import_menu.addAction("Files…")
        files_action.triggered.connect(self.import_files_requested.emit)
        folder_action = import_menu.addAction("Folder…")
        folder_action.triggered.connect(self.import_folder_requested.emit)
        self.import_data_button.setMenu(import_menu)
        self.import_data_button.hide()

        self.export_button = CenteredActionButton("Export")
        self.export_button.setObjectName("exportButton")
        self.export_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.export_button.setToolTip("Export data, fits and parameters")
        self.export_button.clicked.connect(self.export_requested.emit)
        self.export_button.hide()

        command_row = QHBoxLayout()
        command_row.setContentsMargins(0, 0, 0, 0)
        command_row.setSpacing(0)
        command_row.addWidget(self.new_project_button)
        command_row.addWidget(self.import_data_button)

        self.tree = WorkspaceTree()
        self.tree.setObjectName("workspaceTree")
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(2)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(
            1,
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self.tree.header().setResizeContentsPrecision(-1)
        self.tree.setIconSize(QSize(14, 14))
        self.tree.setUniformRowHeights(True)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.tree.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        self.tree.setIndentation(16)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        self.tree.setDragEnabled(True)
        self.tree.setAcceptDrops(True)
        self.tree.setDropIndicatorShown(True)
        self.tree.setDefaultDropAction(Qt.DropAction.CopyAction)
        self._edited_color = QColor(
            self.palette().color(QPalette.ColorRole.PlaceholderText)
        )
        self.item_delegate = WorkspaceItemDelegate(self.tree)
        self.tree.setItemDelegate(self.item_delegate)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        self.tree.q_method_dropped.connect(self._on_q_method_dropped)
        self.tree.removal_requested.connect(self._request_item_removal)
        self.tree.result_removal_requested.connect(self._request_result_removal)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 12)
        layout.setSpacing(8)
        commands = QVBoxLayout()
        commands.setContentsMargins(12, 0, 12, 0)
        commands.setSpacing(DEFAULT_LAYOUT_TOKENS.section_spacing)
        commands.addWidget(title)
        commands.addLayout(command_row)
        layout.addLayout(commands)
        layout.addWidget(self.tree, 1)
        footer = QHBoxLayout()
        footer.setContentsMargins(12, 0, 12, 0)
        footer.addWidget(self.export_button)
        layout.addLayout(footer)
        self._layout = layout
        for control in (
            self.new_project_button,
            self.import_data_button,
            self.export_button,
        ):
            control.setFixedHeight(DEFAULT_LAYOUT_TOKENS.workspace_action_height)
            control.setIconSize(
                QSize(
                    DEFAULT_LAYOUT_TOKENS.control_icon_size,
                    DEFAULT_LAYOUT_TOKENS.control_icon_size,
                ),
            )
        self._layout.setSpacing(DEFAULT_LAYOUT_TOKENS.section_spacing)

    @property
    def projects(self) -> tuple[ProjectState, ...]:
        """Return the current in-memory Projects."""
        return tuple(self._projects)

    @property
    def project_count(self) -> int:
        """Return the number of projects in the workspace."""
        return len(self._projects)

    @property
    def shows_empty_state(self) -> bool:
        """Return whether the workspace has no Project nodes."""
        return not self._projects

    @property
    def current_project(self) -> ProjectState | None:
        """Return the Project containing the current Workspace item."""

        return self._project_for_item(self.tree.currentItem())

    def new_project(self) -> ProjectState:
        """Create and select the smallest valid empty Project node."""
        ordinal = len(self._projects) + 1
        name = "Untitled Project" if ordinal == 1 else f"Untitled Project {ordinal}"
        project = ProjectState(name=name)
        self.add_project(project)
        self.project_created.emit(project)
        return project

    def add_project(self, project: ProjectState) -> None:
        """Publish a Project and its existing rows without importing anything."""

        ordinal = len(self._projects) + 1
        self._projects.append(project)

        project_item = QTreeWidgetItem([project.name, ""])
        project_item.setData(0, PROJECT_INDEX_ROLE, ordinal - 1)
        project_item.setData(0, ITEM_KIND_ROLE, "project")
        data_item = QTreeWidgetItem(["Data", ""])
        data_item.setData(0, PROJECT_INDEX_ROLE, ordinal - 1)
        data_item.setData(0, ITEM_KIND_ROLE, "data")
        methods_item = QTreeWidgetItem(["Method", ""])
        methods_item.setData(0, PROJECT_INDEX_ROLE, ordinal - 1)
        methods_item.setData(0, ITEM_KIND_ROLE, "methods")
        project_item.addChild(data_item)
        project_item.addChild(methods_item)
        self._project_items.append(project_item)
        self._data_items.append(data_item)
        self._methods_items.append(methods_item)
        self.tree.addTopLevelItem(project_item)
        project_item.setToolTip(0, "Not saved")
        data_item.setFirstColumnSpanned(True)
        methods_item.setFirstColumnSpanned(True)
        project_item.setExpanded(True)
        data_item.setExpanded(True)
        self._rebuild_dataset_items(ordinal - 1)
        self._rebuild_method_items(ordinal - 1)
        self.select_project(project)
        self._update_command_affordance()

    def select_project(self, project: ProjectState) -> None:
        self.tree.setCurrentItem(self._project_items[self._project_index(project)])

    def set_project_file_state(
        self, project: ProjectState, path: Path | None, modified: bool
    ) -> None:
        item = self._project_items[self._project_index(project)]
        item.setText(1, "Edited" if modified else "")
        item.setForeground(1, self._edited_color)
        item.setToolTip(0, "Not saved" if path is None else display_path(path))
        item.setToolTip(1, "Unsaved changes" if modified else "")

    def set_project_close_resolver(
        self, can_close: Callable[[ProjectState], bool]
    ) -> None:
        self._can_close_project = can_close

    def add_dataset(
        self,
        project: ProjectState,
        dataset: ReducedDataset,
        *,
        source_path: Path | None = None,
    ) -> DatasetState:
        """Add an imported dataset without opening it in the scientific view."""

        project_index = self._project_index(project)
        name = dataset.source_reference or f"Reduced data {len(project.datasets) + 1}"
        state = DatasetState(
            name=name,
            dataset=dataset,
            source_order=self._next_dataset_order(project),
            source_path=source_path,
            auto_mask=create_auto_mask_state(dataset),
        )
        project.datasets.append(state)
        project.datasets.sort(key=_dataset_sort_key)
        self._rebuild_dataset_items(project_index)
        self.dataset_added.emit(project, state)
        return state

    def assign_q_bins(
        self,
        project: ProjectState,
        dataset: DatasetState,
        q_bins: QBins,
        *,
        diagnostics: tuple[ImportDiagnostic, ...] = (),
    ) -> DatasetState | None:
        """Replace validated Q identity while retaining the current mask state."""

        target = self._resolve_scientific_replacement_target(project, dataset)
        if target is None:
            return None
        dataset = target
        replacement = dataset.dataset.assign_q_bins(q_bins)
        if diagnostics:
            replacement = replace(
                replacement,
                diagnostics=(*replacement.diagnostics, *diagnostics),
            )
        current = self._replace_dataset(
            project,
            dataset,
            replacement,
        )
        return None if current is dataset else current

    def assign_source_units(
        self,
        project: ProjectState,
        dataset: DatasetState,
        *,
        energy_unit: str,
        intensity_unit: str,
    ) -> DatasetState | None:
        """Assign source metadata without numerical conversion or array changes."""

        target = self._resolve_scientific_replacement_target(project, dataset)
        if target is None:
            return None
        dataset = target
        energy = energy_unit.strip()
        intensity = intensity_unit.strip()
        if not energy or not intensity:
            raise ValueError("source units must not be empty")
        replacement = dataset.dataset.assign_units(
            energy_unit=energy,
            intensity_unit=intensity,
            uncertainty_unit=intensity,
        )
        return self._replace_dataset(
            project,
            dataset,
            replacement,
        )

    def save_q_method(
        self,
        project: ProjectState,
        q_bins: QBins,
        *,
        name: str | None = None,
    ) -> QMethodState:
        """Store a Q assignment only after an explicit user request."""

        project_index = self._project_index(project)
        method = QMethodState(
            name=name or f"Q Method {len(project.q_methods) + 1}",
            q_bins=q_bins,
        )
        project.q_methods.append(method)
        self._rebuild_method_items(project_index)
        self.q_methods_changed.emit()
        return method

    def remove_project(self, project: ProjectState) -> None:
        """Remove in-memory Project state only; source files remain untouched."""

        project_index = self._project_index(project)
        self._projects.pop(project_index)
        self._project_items.pop(project_index)
        self._data_items.pop(project_index)
        self._methods_items.pop(project_index)
        blocker = QSignalBlocker(self.tree)
        self.tree.takeTopLevelItem(project_index)
        if self._active_project is project:
            self._active_project = None
            self._active_dataset = None
        self._update_project_indices()
        del blocker
        self.project_selected.emit(self.current_project)
        self._update_command_affordance()

    def remove_dataset(self, project: ProjectState, dataset: DatasetState) -> None:
        """Remove a dataset node/state without touching its external source file."""

        project_index = self._project_index(project)
        dataset_index = self._dataset_index(project, dataset)
        data_item = self._data_items[project_index]
        current_item = self.tree.currentItem()
        if self._project_for_item(current_item) is project:
            self.tree.setCurrentItem(data_item)
        project.datasets.pop(dataset_index)
        if self._active_project is project and self._active_dataset is dataset:
            self._active_dataset = None
        self._rebuild_dataset_items(project_index)
        self.tree.setCurrentItem(data_item)

    def remove_q_method(self, project: ProjectState, method: QMethodState) -> None:
        """Remove a reusable in-memory Q Method without external file deletion."""

        try:
            method_index = project.q_methods.index(method)
        except ValueError as error:
            raise ValueError(
                "Q Method does not belong to the selected Project"
            ) from error
        project.q_methods.pop(method_index)
        self._rebuild_method_items(self._project_index(project))
        self.q_methods_changed.emit()

    def clear_active_dataset(self) -> None:
        """Clear the explicit Open/View marker independently of tree selection."""

        self._active_project = None
        self._active_dataset = None
        for project_index in range(len(self._projects)):
            self._rebuild_dataset_items(project_index)

    def update_auto_mask(
        self,
        project: ProjectState,
        dataset: DatasetState,
        auto_mask: AutoMaskState,
    ) -> DatasetState:
        """Commit a core-derived proposal or a saved task-local mask selection."""

        return self._replace_dataset(
            project,
            dataset,
            dataset.dataset,
            auto_mask=auto_mask,
        )

    def synchronize_replayed_resolution(
        self,
        project: ProjectState,
        previous: DatasetState,
        replacement: ReducedDataset,
    ) -> DatasetState:
        """Prepare the visible replay result before workflow publication/signals."""

        return self._replace_dataset(
            project,
            previous,
            replacement,
            auto_mask=create_auto_mask_state(replacement),
            emit_update=False,
        )

    def apply_q_rebin_transaction(
        self,
        project: ProjectState,
        sample: DatasetState,
        rebinned_sample: ReducedDataset,
        *,
        resolution: DatasetState | None = None,
        rebinned_resolution: ReducedDataset | None = None,
        before_publish: Callable[[], None] | None = None,
    ) -> tuple[DatasetState, DatasetState | None] | None:
        """Replace visible rows only after the paired core transaction succeeds."""

        self.validate_dataset_membership(project, sample)
        if (resolution is None) is not (rebinned_resolution is None):
            raise ValueError(
                "Resolution state and replacement must be supplied together"
            )
        if resolution is not None:
            self.validate_dataset_membership(project, resolution)
        current_sample = self._prepare_dataset_replacement(
            project,
            sample,
            rebinned_sample,
            auto_mask=create_auto_mask_state(rebinned_sample),
        )
        if current_sample is None:
            return None
        current_resolution = None
        if resolution is not None and rebinned_resolution is not None:
            current_resolution = self._prepare_dataset_replacement(
                project,
                resolution,
                rebinned_resolution,
                auto_mask=create_auto_mask_state(rebinned_resolution),
            )
            if current_resolution is None:
                return None
        if before_publish is not None:
            before_publish()
        self._publish_dataset_replacement(project, sample, current_sample)
        if resolution is not None and current_resolution is not None:
            self._publish_dataset_replacement(project, resolution, current_resolution)
        self.dataset_updated.emit(project, sample, current_sample)
        if resolution is not None and current_resolution is not None:
            self.dataset_updated.emit(project, resolution, current_resolution)
        return current_sample, current_resolution

    def rename_project(self, project: ProjectState, name: str) -> None:
        """Change only an in-memory Project display name."""

        project_index = self._project_index(project)
        display_name = name.strip()
        if not display_name:
            raise ValueError("Project display name must not be empty")
        if display_name == project.name:
            return
        project.name = display_name
        self._project_items[project_index].setText(0, display_name)
        self.project_renamed.emit(project)

    def rename_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
        name: str,
    ) -> DatasetState:
        """Change only the Workspace display name for one imported dataset."""

        self.validate_dataset_membership(project, dataset)
        display_name = name.strip()
        if not display_name:
            raise ValueError("dataset display name must not be empty")
        if display_name == dataset.name:
            return dataset
        project_index = self._project_index(project)
        dataset_index = self._dataset_index(project, dataset)
        renamed = replace(dataset, name=display_name)
        project.datasets[dataset_index] = renamed
        if self._active_project is project and self._active_dataset is dataset:
            self._active_dataset = renamed
        self._rebuild_dataset_items(project_index, select_dataset=renamed)
        self.dataset_renamed.emit(project, dataset, renamed)
        return renamed

    def open_dataset(self, project: ProjectState, dataset: DatasetState) -> None:
        """Request opening an existing Workspace dataset."""

        self.validate_dataset_membership(project, dataset)
        self.dataset_open_requested.emit(project, dataset)

    def validate_dataset_membership(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> None:
        """Raise unless ``dataset`` is an in-memory member of ``project``."""

        self._project_index(project)
        if not any(candidate is dataset for candidate in project.datasets):
            raise ValueError("dataset does not belong to the selected Project")

    def set_scientific_replacement_resolver(
        self,
        resolver: Callable[[ProjectState, DatasetState], DatasetState | None],
    ) -> None:
        """Set the application preflight used before scientific replacement."""

        self._scientific_replacement_resolver = resolver

    def set_dataset_replacement_guard(
        self, guard: Callable[[ProjectState, DatasetState, ReducedDataset], bool]
    ) -> None:
        """Resolve application consent against the actual validated replacement."""

        self._replacement_guard = guard

    def set_fitting_started_resolver(
        self,
        resolver: Callable[[ProjectState, DatasetState], bool],
    ) -> None:
        """Derive dataset-level fitting progress from application workflow state."""

        self._fitting_started_resolver = resolver

    def set_saved_results_resolver(
        self,
        resolver: Callable[[ProjectState, DatasetState], tuple[SavedFitResult, ...]],
    ) -> None:
        """Read explicit saved Result identities from the owning application state."""

        self._saved_results_resolver = resolver

    def refresh_dataset_analysis(self, project: ProjectState) -> None:
        """Refresh only the presentation derived for one Project's Data rows."""

        self._rebuild_dataset_items(self._project_index(project))
        self.dataset_analysis_changed.emit()

    def set_export_resolvers(
        self,
        can_export: Callable[[], bool],
        has_results: Callable[[ProjectState, DatasetState], bool],
    ) -> None:
        self._can_export = can_export
        self._has_export_results = has_results

    def selected_saved_results(
        self,
    ) -> tuple[tuple[ProjectState, DatasetState, SavedFitResult], ...]:
        selected = []
        for row in self.tree.selectedItems():
            if row.data(0, ITEM_KIND_ROLE) != "saved_result":
                continue
            project = self._project_for_item(row)
            dataset = self._dataset_for_item(row.parent())
            entry = row.data(0, SAVED_RESULT_ENTRY_ROLE)
            if (
                project is not None
                and dataset is not None
                and isinstance(entry, SavedFitResult)
            ):
                selected.append((project, dataset, entry))
        return tuple(selected)

    def set_active_result_resolver(
        self, resolver: Callable[[ProjectState, DatasetState], SavedFitResult | None]
    ) -> None:
        self._active_result_resolver = resolver

    def dataset_analysis_state_for(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> DatasetAnalysisState:
        """Return the current derived Workspace indicator state for one dataset."""

        self.validate_dataset_membership(project, dataset)
        return dataset_analysis_state(dataset.dataset)

    def _resolve_scientific_replacement_target(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> DatasetState | None:
        """Return the current target after an application-level task preflight."""

        self.validate_dataset_membership(project, dataset)
        if self._scientific_replacement_resolver is None:
            return dataset
        target = self._scientific_replacement_resolver(project, dataset)
        if target is not None:
            self.validate_dataset_membership(project, target)
        return target

    def set_dataset_role(
        self,
        project: ProjectState,
        dataset: DatasetState,
        role: SpectrumRole,
    ) -> DatasetState | None:
        """Re-role an imported dataset with the public validated domain models."""

        self.validate_dataset_membership(project, dataset)
        if dataset.dataset.role is role:
            return dataset
        target = self._resolve_scientific_replacement_target(project, dataset)
        if target is None:
            return None
        dataset = target
        re_roled = self._replace_dataset(
            project,
            dataset,
            _dataset_with_role(dataset.dataset, role),
            emit_update=False,
        )
        if re_roled is dataset:
            return None
        self.dataset_role_changed.emit(project, dataset, re_roled)
        return re_roled

    def set_control_icon_color(self, color: str) -> None:
        """Refresh the few text-supporting workspace action icons."""

        self.new_project_button.setIcon(load_icon(IconName.PROJECT, color))
        self.import_data_button.setIcon(load_icon(IconName.IMPORT, color))

    def set_tree_state_colors(
        self,
        *,
        active_background: str,
        selection_background: str,
        hover_background: str,
        edited_color: str,
    ) -> None:
        """Apply centralized active and neutral-selection visual tokens."""

        self.tree.active_background = QColor(active_background)
        self.tree.selection_background = QColor(selection_background)
        self.tree.hover_background = QColor(hover_background)
        self._edited_color = QColor(edited_color)
        for item in self._project_items:
            item.setForeground(1, self._edited_color)
        self.tree.viewport().update()

    def set_dataset_state_colors(
        self,
        *,
        required: str,
        ready: str,
        partially_fit: str,
        fully_fit: str,
    ) -> None:
        """Apply the semantic dataset-state colors from the shared tokens."""

        self._analysis_state_colors = {
            DatasetAnalysisState.REQUIRED: required,
            DatasetAnalysisState.READY: fully_fit,
            DatasetAnalysisState.PARTIALLY_FIT: partially_fit,
            DatasetAnalysisState.FULLY_FIT: fully_fit,
            DatasetAnalysisState.COMPLETE: fully_fit,
        }
        self._result_partial_color = ready
        for project_index in range(len(self._projects)):
            self._rebuild_dataset_items(project_index)

    def set_active_dataset(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> None:
        """Mark the explicitly opened dataset independently of tree selection."""

        self.validate_dataset_membership(project, dataset)
        self._active_project = project
        self._active_dataset = dataset
        for project_index in range(len(self._projects)):
            self._rebuild_dataset_items(project_index)

    def _replace_dataset(
        self,
        project: ProjectState,
        previous: DatasetState,
        replacement_dataset: ReducedDataset,
        *,
        auto_mask: AutoMaskState | None = None,
        emit_update: bool = True,
    ) -> DatasetState:
        """Publish an approved replacement, or return the unchanged owner on veto."""

        current = self._prepare_dataset_replacement(
            project, previous, replacement_dataset, auto_mask=auto_mask
        )
        if current is None:
            return previous
        self._publish_dataset_replacement(project, previous, current)
        if emit_update:
            self.dataset_updated.emit(project, previous, current)
        return current

    def _prepare_dataset_replacement(
        self,
        project: ProjectState,
        previous: DatasetState,
        replacement_dataset: ReducedDataset,
        *,
        auto_mask: AutoMaskState | None = None,
    ) -> DatasetState | None:
        """Validate and obtain consent without publishing any Dataset state."""

        self.validate_dataset_membership(project, previous)
        mask_state = auto_mask
        if mask_state is None and previous.auto_mask is not None:
            mask_state = rebind_auto_mask_state(previous.auto_mask, replacement_dataset)
        current = replace(
            previous,
            dataset=replacement_dataset,
            auto_mask=mask_state,
        )
        if self._replacement_guard is not None and not self._replacement_guard(
            project, previous, replacement_dataset
        ):
            return None
        return current

    def _publish_dataset_replacement(
        self, project: ProjectState, previous: DatasetState, current: DatasetState
    ) -> None:
        project_index = self._project_index(project)
        dataset_index = self._dataset_index(project, previous)
        project.datasets[dataset_index] = current
        if self._active_project is project and self._active_dataset is previous:
            self._active_dataset = current
        project.datasets.sort(key=_dataset_sort_key)
        self._rebuild_dataset_items(project_index, select_dataset=current)

    def _on_current_item_changed(
        self,
        current: QTreeWidgetItem | None,
        _previous: QTreeWidgetItem | None,
    ) -> None:
        self.project_selected.emit(self._project_for_item(current))

    def _on_item_clicked(
        self, item: QTreeWidgetItem, _column: int, *, fresh: bool = False
    ) -> None:
        kind = item.data(0, ITEM_KIND_ROLE)
        if kind not in {"dataset", "saved_result"}:
            return
        project_index = item.data(0, PROJECT_INDEX_ROLE)
        dataset_index = item.data(0, DATASET_INDEX_ROLE)
        if isinstance(project_index, int) and isinstance(dataset_index, int):
            project = self._projects[project_index]
            dataset = project.datasets[dataset_index]
            if kind == "dataset":
                signal = (
                    self.dataset_fresh_requested
                    if fresh
                    else self.dataset_open_requested
                )
                signal.emit(project, dataset)
            else:
                entry = item.data(0, SAVED_RESULT_ENTRY_ROLE)
                if isinstance(entry, SavedFitResult):
                    self.saved_result_open_requested.emit(project, dataset, entry)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        self._on_item_clicked(item, column, fresh=True)

    def _show_context_menu(self, position: QPoint) -> None:
        item = self.tree.itemAt(position)
        menu = self._create_context_menu(item)
        if menu is None:
            return
        try:
            menu.exec(self.tree.viewport().mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _create_context_menu(self, item: QTreeWidgetItem | None) -> QMenu | None:
        """Build the smallest context menu appropriate to a Workspace item."""

        if item is None:
            menu = QMenu(self)
            action = menu.addAction("New Project")
            action.triggered.connect(self.new_project)
            return menu
        item_kind = item.data(0, ITEM_KIND_ROLE)
        project_index = item.data(0, PROJECT_INDEX_ROLE)
        if not isinstance(project_index, int):
            return None
        if item_kind == "project":
            self.tree.setCurrentItem(item)
            project = self._projects[project_index]
            menu = QMenu(self)
            action = menu.addAction("Rename…")
            action.triggered.connect(lambda: self._prompt_project_rename(project))
            close_action = menu.addAction("Close Project")
            close_action.setEnabled(self._can_close_project(project))
            close_action.triggered.connect(
                lambda: self._request_item_removal(item),
            )
            return menu
        if item_kind == "q_method":
            method_index = item.data(0, Q_METHOD_INDEX_ROLE)
            if not isinstance(method_index, int):
                return None
            menu = QMenu(self)
            action = menu.addAction("Remove from Project")
            action.triggered.connect(lambda: self._request_item_removal(item))
            return menu
        if item_kind == "saved_result":
            dataset = self._dataset_for_item(item.parent())
            entry = item.data(0, SAVED_RESULT_ENTRY_ROLE)
            if dataset is None or not isinstance(entry, SavedFitResult):
                return None
            self.tree.select_object_for_menu(item)
            project = self._projects[project_index]
            menu = QMenu(self)
            entries = tuple(
                selected_entry
                for row in self.tree.selectedItems()
                if row.parent() is item.parent()
                and isinstance(
                    selected_entry := row.data(0, SAVED_RESULT_ENTRY_ROLE),
                    SavedFitResult,
                )
            )
            if len(entries) > 1:
                self._add_export_actions(menu, project, (dataset,), entries)
                menu.addSeparator()
                delete = menu.addAction(f"Delete {len(entries)} Results")
                delete.setEnabled(not self.result_mutation_blocked())
                delete.triggered.connect(
                    lambda: self.saved_results_delete_requested.emit(
                        project, dataset, entries
                    )
                )
                return menu
            rename = menu.addAction("Rename…")
            rename.triggered.connect(
                lambda: self.saved_result_rename_requested.emit(project, dataset, entry)
            )
            best = menu.addAction("Remove Best" if entry.best else "Mark as Best")
            best.triggered.connect(
                lambda: self.saved_result_best_requested.emit(project, dataset, entry)
            )
            if saved_result_has_changes(entry):
                revert = menu.addAction("Revert to Saved")
                revert.setEnabled(not self.result_mutation_blocked())
                revert.triggered.connect(
                    lambda: self.saved_result_revert_requested.emit(
                        project, dataset, entry
                    )
                )
            menu.addSeparator()
            self._add_export_actions(menu, project, (dataset,), (entry,))
            menu.addSeparator()
            action = menu.addAction("Delete Result")
            action.setEnabled(not self.result_mutation_blocked())
            action.triggered.connect(
                lambda: self.saved_result_delete_requested.emit(project, dataset, entry)
            )
            return menu
        if item_kind != "dataset":
            return None
        dataset_index = item.data(0, DATASET_INDEX_ROLE)
        if not isinstance(dataset_index, int):
            return None
        self.tree.select_object_for_menu(item)
        project = self._projects[project_index]
        dataset = project.datasets[dataset_index]
        menu = QMenu(self)
        selected = tuple(
            state
            for row in self.tree.selectedItems()
            if (state := self._dataset_for_item(row)) is not None
        )
        if len(selected) > 1:
            self._add_export_actions(menu, project, selected)
            return menu
        rename_action = menu.addAction("Rename…")
        rename_action.triggered.connect(
            lambda: self._prompt_dataset_rename(project, dataset),
        )
        units_action = menu.addAction("Set Units…")
        units_action.triggered.connect(
            lambda: self.units_requested.emit(project, dataset),
        )
        q_action = menu.addAction(
            "Edit Q…" if dataset.dataset.q_bins is not None else "Assign Q…",
        )
        q_action.triggered.connect(
            lambda: self.q_assignment_requested.emit(project, dataset),
        )
        if dataset.mask_editable:
            mask_action = menu.addAction("Edit Mask…")
            mask_action.triggered.connect(
                lambda: self.mask_edit_requested.emit(project, dataset),
            )
        if dataset.dataset.role is SpectrumRole.SAMPLE:
            auto_fit_action = menu.addAction("AutoFit…")
            available, tooltip = self.auto_fit_availability(project, dataset)
            auto_fit_action.setEnabled(available)
            auto_fit_action.setToolTip(tooltip)
            auto_fit_action.triggered.connect(
                lambda: self.auto_fit_requested.emit(project, dataset),
            )
            manual_fit_action = menu.addAction("Fitting Parameters")
            manual_fit_action.triggered.connect(
                lambda: self.manual_fit_requested.emit(project, dataset),
            )
            resolution_action = menu.addAction("Apply Resolution…")
            resolution_action.triggered.connect(
                lambda: self.apply_resolution_requested.emit(project, dataset),
            )
        menu.addSeparator()
        if dataset.dataset.role is SpectrumRole.RESOLUTION:
            action = menu.addAction("Mark as Data")
            action.triggered.connect(
                lambda: self.dataset_role_change_requested.emit(
                    project,
                    dataset,
                    SpectrumRole.SAMPLE,
                ),
            )
        else:
            action = menu.addAction("Mark as Resolution")
            action.triggered.connect(
                lambda: self.dataset_role_change_requested.emit(
                    project,
                    dataset,
                    SpectrumRole.RESOLUTION,
                ),
            )
        menu.addSeparator()
        remove_action = menu.addAction("Remove from Project")
        remove_action.triggered.connect(lambda: self._request_item_removal(item))
        menu.addSeparator()
        self._add_export_actions(menu, project, (dataset,))
        return menu

    def _add_export_actions(
        self,
        menu: QMenu,
        project: ProjectState,
        datasets: tuple[DatasetState, ...],
        entries: tuple[SavedFitResult, ...] = (),
    ) -> None:
        data = menu.addAction("Export Data…")
        resolution_only = (
            len(datasets) == 1 and datasets[0].dataset.role is SpectrumRole.RESOLUTION
        )
        allowed = self._can_export() and not (entries and resolution_only)
        data.setEnabled(allowed)
        data.triggered.connect(
            lambda: self.export_rows_requested.emit(project, datasets, entries, False)
        )
        if not entries and resolution_only:
            return
        parameters = menu.addAction("Export Parameters…")
        parameters.setEnabled(
            allowed
            and (
                bool(entries)
                or any(self._has_export_results(project, d) for d in datasets)
            )
        )
        parameters.triggered.connect(
            lambda: self.export_rows_requested.emit(project, datasets, entries, True)
        )

    def _request_result_removal(self, rows: tuple[QTreeWidgetItem, ...]) -> None:
        """Use the context-menu commands for one Dataset's Result selection."""

        item = rows[0]
        project = self._project_for_item(item)
        dataset = self._dataset_for_item(item.parent())
        if (
            project is None
            or dataset is None
            or any(row.parent() is not item.parent() for row in rows)
        ):
            return
        entries = tuple(row.data(0, SAVED_RESULT_ENTRY_ROLE) for row in rows)
        if not all(isinstance(entry, SavedFitResult) for entry in entries):
            return
        if len(entries) == 1:
            self.saved_result_delete_requested.emit(project, dataset, entries[0])
        else:
            self.saved_results_delete_requested.emit(project, dataset, entries)

    def _request_item_removal(self, item: QTreeWidgetItem) -> None:
        """Emit the shared context-menu/keyboard object removal request."""

        project = self._project_for_item(item)
        if project is None:
            return
        item_kind = item.data(0, ITEM_KIND_ROLE)
        if item_kind == "project":
            self.project_removal_requested.emit(project)
        elif item_kind == "dataset":
            dataset = self._dataset_for_item(item)
            if dataset is not None:
                self.dataset_removal_requested.emit(project, dataset)
        elif item_kind == "q_method":
            method_index = item.data(0, Q_METHOD_INDEX_ROLE)
            if isinstance(method_index, int) and method_index < len(project.q_methods):
                self.q_method_removal_requested.emit(
                    project,
                    project.q_methods[method_index],
                )

    def _prompt_dataset_rename(
        self,
        project: ProjectState,
        dataset: DatasetState,
    ) -> None:
        name, accepted = QInputDialog.getText(
            self,
            "Rename Dataset",
            "Display name:",
            text=dataset.name,
        )
        if not accepted or not name.strip():
            return
        self.rename_dataset(project, dataset, name)

    def _prompt_project_rename(self, project: ProjectState) -> None:
        name, accepted = QInputDialog.getText(
            self,
            "Rename Project",
            "Display name:",
            text=project.name,
        )
        if not accepted or not name.strip():
            return
        self.rename_project(project, name)

    def _update_command_affordance(self) -> None:
        """Show the one structural or high-frequency action for this state."""

        has_projects = bool(self._projects)
        self.new_project_button.setVisible(not has_projects)
        self.import_data_button.setVisible(has_projects)

    def _update_project_indices(self) -> None:
        """Keep tree item identity data aligned after Project removal."""

        for project_index, project_item in enumerate(self._project_items):
            project_item.setData(0, PROJECT_INDEX_ROLE, project_index)
            self._data_items[project_index].setData(
                0,
                PROJECT_INDEX_ROLE,
                project_index,
            )
            self._methods_items[project_index].setData(
                0,
                PROJECT_INDEX_ROLE,
                project_index,
            )
            self._rebuild_dataset_items(project_index)
            self._rebuild_method_items(project_index)

    def _project_for_item(
        self,
        item: QTreeWidgetItem | None,
    ) -> ProjectState | None:
        if item is None:
            return None
        project_index = item.data(0, PROJECT_INDEX_ROLE)
        if not isinstance(project_index, int):
            return None
        if not 0 <= project_index < len(self._projects):
            return None
        return self._projects[project_index]

    def _project_index(self, project: ProjectState) -> int:
        for index, candidate in enumerate(self._projects):
            if candidate is project:
                return index
        raise ValueError("Project does not belong to this Workspace")

    @staticmethod
    def _dataset_index(project: ProjectState, dataset: DatasetState) -> int:
        for index, candidate in enumerate(project.datasets):
            if candidate is dataset:
                return index
        raise ValueError("dataset does not belong to the selected Project")

    @staticmethod
    def _next_dataset_order(project: ProjectState) -> int:
        previous_order = max(
            (dataset.source_order for dataset in project.datasets),
            default=-1,
        )
        return previous_order + 1

    def _rebuild_dataset_items(
        self,
        project_index: int,
        *,
        select_dataset: DatasetState | None = None,
    ) -> None:
        project = self._projects[project_index]
        data_item = self._data_items[project_index]
        rows = [
            self._dataset_item(project_index, index, dataset)
            for index, dataset in enumerate(project.datasets)
        ]
        existing = [data_item.child(index) for index in range(data_item.childCount())]
        if len(rows) == len(existing) and all(
            before is not None
            and before.data(0, DATASET_ID_ROLE) == after.data(0, DATASET_ID_ROLE)
            and before.childCount() == after.childCount()
            and all(
                (old_child := before.child(index)) is not None
                and (new_child := after.child(index)) is not None
                and old_child.data(0, SAVED_RESULT_ENTRY_ROLE)
                is new_child.data(0, SAVED_RESULT_ENTRY_ROLE)
                for index in range(after.childCount())
            )
            for before, after in zip(existing, rows, strict=True)
        ):
            # Data/active-state refreshes must not invalidate Qt's pressed item
            # index between the first click and a native double-click.
            for before, after in zip(existing, rows, strict=True):
                assert before is not None
                self._copy_item_presentation(before, after)
                for index in range(after.childCount()):
                    child, source = before.child(index), after.child(index)
                    assert child is not None and source is not None
                    self._copy_item_presentation(child, source)
                if (
                    select_dataset is not None
                    and before.data(0, DATASET_ID_ROLE)
                    == select_dataset.workflow_dataset_id
                ):
                    self.tree.setCurrentItem(before)
            data_item.setExpanded(True)
            return
        current_item = self.tree.currentItem()
        selected_dataset = select_dataset or self._dataset_for_item(current_item)
        previous_rows = {
            item.data(0, DATASET_ID_ROLE): (item.isExpanded(), item.childCount())
            for item in (
                data_item.child(index) for index in range(data_item.childCount())
            )
            if item is not None
        }
        selected_result = (
            current_item.data(0, SAVED_RESULT_ENTRY_ROLE)
            if current_item is not None
            and current_item.data(0, ITEM_KIND_ROLE) == "saved_result"
            and current_item.data(0, PROJECT_INDEX_ROLE) == project_index
            and select_dataset is None
            else None
        )
        selected_result_dataset_id = (
            current_item.data(0, DATASET_ID_ROLE)
            if selected_result is not None and current_item is not None
            else None
        )
        anchor = self.tree._selection_anchor
        restore_anchor = anchor.data(PROJECT_INDEX_ROLE) == project_index
        anchor_entry = anchor.data(SAVED_RESULT_ENTRY_ROLE)
        anchor_dataset = anchor.data(DATASET_ID_ROLE)
        data_item.takeChildren()
        for dataset_index, dataset in enumerate(project.datasets):
            item = rows[dataset_index]
            data_item.addChild(item)
            was_expanded, previous_children = previous_rows.get(
                dataset.workflow_dataset_id, (False, 0)
            )
            item.setExpanded(was_expanded or item.childCount() > previous_children)
            if dataset is selected_dataset:
                self.tree.setCurrentItem(item)
            elif dataset.workflow_dataset_id == selected_result_dataset_id:
                for child_index in range(item.childCount()):
                    child = item.child(child_index)
                    if (
                        child is not None
                        and child.data(0, SAVED_RESULT_ENTRY_ROLE) is selected_result
                    ):
                        self.tree.setCurrentItem(child)
                        break
        if restore_anchor:
            self.tree._selection_anchor = QPersistentModelIndex()
            for item in rows:
                if item.data(0, DATASET_ID_ROLE) != anchor_dataset:
                    continue
                if anchor_entry is None:
                    self.tree._selection_anchor = QPersistentModelIndex(
                        self.tree.indexFromItem(item)
                    )
                    break
                for index in range(item.childCount()):
                    child = item.child(index)
                    if (
                        child is not None
                        and anchor_entry is not None
                        and child.data(0, SAVED_RESULT_ENTRY_ROLE) is anchor_entry
                    ):
                        self.tree._selection_anchor = QPersistentModelIndex(
                            self.tree.indexFromItem(child)
                        )
        data_item.setExpanded(True)

    @staticmethod
    def _copy_item_presentation(
        target: QTreeWidgetItem, source: QTreeWidgetItem
    ) -> None:
        for column in (0, 1):
            target.setText(column, source.text(column))
            target.setIcon(column, source.icon(column))
            target.setToolTip(column, source.toolTip(column))
            target.setFont(column, source.font(column))
            for role in (
                PROJECT_INDEX_ROLE,
                ITEM_KIND_ROLE,
                DATASET_INDEX_ROLE,
                ACTIVE_DATASET_ROLE,
                DATASET_ID_ROLE,
                SAVED_RESULT_ENTRY_ROLE,
            ):
                target.setData(column, role, source.data(column, role))
        target.setFlags(source.flags())

    def _rebuild_method_items(self, project_index: int) -> None:
        """Render the small, in-memory Q Method list without a manager layer."""

        methods_item = self._methods_items[project_index]
        methods_item.takeChildren()
        for method_index, method in enumerate(self._projects[project_index].q_methods):
            child = QTreeWidgetItem([method.name, "Q Method"])
            child.setData(0, PROJECT_INDEX_ROLE, project_index)
            child.setData(0, ITEM_KIND_ROLE, "q_method")
            child.setData(0, Q_METHOD_INDEX_ROLE, method_index)
            child.setFlags(
                child.flags() | Qt.ItemFlag.ItemIsDragEnabled,
            )
            methods_item.addChild(child)
        methods_item.setExpanded(True)

    def _on_q_method_dropped(
        self,
        method_project_index: int,
        method_index: int,
        dataset_project_index: int,
        dataset_index: int,
    ) -> None:
        """Resolve native tree drag identifiers to the in-memory state objects."""

        try:
            method_project = self._projects[method_project_index]
            method = method_project.q_methods[method_index]
            dataset_project = self._projects[dataset_project_index]
            dataset = dataset_project.datasets[dataset_index]
        except IndexError:
            return
        self.q_method_dropped.emit(dataset_project, dataset, method)

    def _dataset_for_item(
        self,
        item: QTreeWidgetItem | None,
    ) -> DatasetState | None:
        if item is None or item.data(0, ITEM_KIND_ROLE) != "dataset":
            return None
        project_index = item.data(0, PROJECT_INDEX_ROLE)
        dataset_index = item.data(0, DATASET_INDEX_ROLE)
        if not isinstance(project_index, int) or not isinstance(dataset_index, int):
            return None
        if not 0 <= project_index < len(self._projects):
            return None
        if not 0 <= dataset_index < len(self._projects[project_index].datasets):
            return None
        return self._projects[project_index].datasets[dataset_index]

    def _dataset_item(
        self,
        project_index: int,
        dataset_index: int,
        dataset: DatasetState,
    ) -> QTreeWidgetItem:
        is_resolution = dataset.dataset.role is SpectrumRole.RESOLUTION
        item = QTreeWidgetItem([dataset.name, "Resolution" if is_resolution else ""])
        item.setData(0, PROJECT_INDEX_ROLE, project_index)
        item.setData(0, ITEM_KIND_ROLE, "dataset")
        item.setData(0, DATASET_INDEX_ROLE, dataset_index)
        item.setData(0, DATASET_ID_ROLE, dataset.workflow_dataset_id)
        is_active = self._active_project is self._projects[project_index] and (
            self._active_dataset is dataset
        )
        active_entry = (
            None
            if self._active_result_resolver is None
            else self._active_result_resolver(self._projects[project_index], dataset)
        )
        item.setData(0, ACTIVE_DATASET_ROLE, is_active and active_entry is None)
        item.setData(1, ACTIVE_DATASET_ROLE, is_active and active_entry is None)
        item.setToolTip(0, _dataset_source_tooltip(dataset))
        analysis_state = self.dataset_analysis_state_for(
            self._projects[project_index],
            dataset,
        )
        color = self._analysis_state_colors[analysis_state]
        marker = (
            load_icon(IconName.RESOLUTION, color)
            if is_resolution
            else _analysis_state_icon(color)
        )
        item.setIcon(1, marker)
        item.setToolTip(
            1,
            _dataset_state_tooltip(analysis_state, dataset.dataset),
        )
        if is_resolution:
            font = QFont(item.font(0))
            font.setWeight(QFont.Weight.DemiBold)
            item.setFont(0, font)
        if self._saved_results_resolver is not None:
            entries = self._saved_results_resolver(
                self._projects[project_index], dataset
            )
            for entry in sorted(entries, key=lambda entry: not entry.best):
                result = entry.working_copy.snapshot
                assert result is not None
                summary = result.result
                fitted, counted = result_coverage(result)
                color = self._analysis_state_colors[
                    DatasetAnalysisState.FULLY_FIT
                    if fitted == counted and counted > 0
                    else DatasetAnalysisState.READY
                    if fitted > 0
                    else DatasetAnalysisState.REQUIRED
                ]
                # Coverage warning and Dataset readiness use different semantic roles.
                if 0 < fitted < counted:
                    color = self._result_partial_color
                child = QTreeWidgetItem(
                    [
                        saved_result_label(entry),
                        f"{fitted}/{counted} Q",
                    ]
                )
                child.setIcon(1, _analysis_state_icon(color))
                breakdown = "\n".join(
                    f"{status.value}: {count}"
                    for status, count in summary.status_counts
                )
                if summary.total_count != len(dataset.dataset.spectra):
                    breakdown += "\nDifferent Q-group count; cannot load."
                details = f"Best\n{breakdown}" if entry.best else breakdown
                child.setToolTip(0, f"{child.text(0)}\n{details}")
                child.setToolTip(1, details)
                child.setData(
                    0, ACTIVE_DATASET_ROLE, is_active and active_entry is entry
                )
                child.setData(
                    1, ACTIVE_DATASET_ROLE, is_active and active_entry is entry
                )
                child.setData(0, PROJECT_INDEX_ROLE, project_index)
                child.setData(0, DATASET_INDEX_ROLE, dataset_index)
                child.setData(0, DATASET_ID_ROLE, dataset.workflow_dataset_id)
                child.setData(0, ITEM_KIND_ROLE, "saved_result")
                child.setData(0, SAVED_RESULT_ENTRY_ROLE, entry)
                child.setFlags(child.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
                item.addChild(child)
        return item


def saved_result_label(entry: SavedFitResult) -> str:
    return entry.name + (" *" if saved_result_has_changes(entry) else "")


def result_coverage(snapshot: ResultSnapshot) -> tuple[int, int]:
    result = snapshot.result
    counted = result.total_count - dict(result.status_counts).get(
        MultiQFitStatus.EXCLUDED, 0
    )
    return result.fitted_count, counted


def dataset_analysis_state(
    dataset: ReducedDataset,
    *,
    fitted_group_count: int | None = None,
    fitting_started: bool = False,
) -> DatasetAnalysisState:
    """Show data readiness only, independently of Result coverage."""

    if _dataset_information_is_incomplete(dataset):
        return DatasetAnalysisState.REQUIRED
    if dataset.role is SpectrumRole.RESOLUTION:
        return DatasetAnalysisState.COMPLETE
    if fitted_group_count is not None:
        if not 0 <= fitted_group_count <= len(dataset.spectra):
            raise ValueError("fitted group count is outside the dataset")
    return DatasetAnalysisState.READY


def _dataset_information_is_incomplete(dataset: ReducedDataset) -> bool:
    return dataset.q_bins is None or dataset_units_are_unknown(dataset)


def _dataset_status(dataset: ReducedDataset) -> str:
    statuses: list[str] = []
    if dataset.role is SpectrumRole.RESOLUTION:
        statuses.append("Resolution")
    if dataset.q_bins is None:
        statuses.append("Q required")
    if dataset_units_are_unknown(dataset):
        statuses.append("Units required")
    warning_count = sum(
        diagnostic.severity is DiagnosticSeverity.WARNING
        for diagnostic in dataset.diagnostics
    )
    if warning_count:
        suffix = "warning" if warning_count == 1 else "warnings"
        statuses.append(f"{warning_count} {suffix}")
    return " · ".join(statuses)


def _diagnostics_tooltip(dataset: ReducedDataset) -> str:
    if not dataset.diagnostics:
        return _dataset_status(dataset)
    return "\n".join(
        f"{diagnostic.severity.value.title()}: {diagnostic.message}"
        for diagnostic in dataset.diagnostics
    )


def _dataset_source_tooltip(dataset: DatasetState) -> str:
    lines = [dataset.name]
    source = (
        display_path(dataset.source_path)
        if dataset.source_path is not None
        else dataset.dataset.source_reference
    )
    if source is not None:
        lines.append(f"Source: {source}")
    details = _dataset_status(dataset.dataset)
    if details:
        lines.append(details)
    diagnostics = _diagnostics_tooltip(dataset.dataset)
    if diagnostics and diagnostics != details:
        lines.append(diagnostics)
    return "\n".join(lines)


def _dataset_state_tooltip(
    state: DatasetAnalysisState,
    dataset: ReducedDataset,
) -> str:
    descriptions = {
        DatasetAnalysisState.REQUIRED: (
            "Information required before normal analysis can be complete."
        ),
        DatasetAnalysisState.READY: "Ready for Fit.",
        DatasetAnalysisState.PARTIALLY_FIT: (
            "Fitting has started; dataset Groups are not yet fully completed."
        ),
        DatasetAnalysisState.FULLY_FIT: "Every group has been fit.",
        DatasetAnalysisState.COMPLETE: (
            "Required metadata are complete; Resolution has no fit-coverage state."
        ),
    }
    details = _dataset_status(dataset)
    return "\n".join(part for part in (descriptions[state], details) if part)


def _analysis_state_icon(color: str) -> QIcon:
    cached = _state_icon_cache.get(color)
    if cached is not None:
        return cached
    pixmap = QPixmap(_STATE_ICON_SIZE, _STATE_ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(2, 2, _STATE_ICON_SIZE - 4, _STATE_ICON_SIZE - 4)
    painter.end()
    icon = QIcon(pixmap)
    _state_icon_cache[color] = icon
    return icon


def _dataset_sort_key(dataset: DatasetState) -> tuple[bool, int]:
    return (
        dataset.dataset.role is not SpectrumRole.RESOLUTION,
        dataset.source_order,
    )


def q_method_drag_indices_from_mime_data(
    payload: QByteArray,
) -> tuple[int | None, int | None]:
    """Decode the tiny local drag payload without serializing scientific data."""

    try:
        project_text, method_text = bytes(payload.data()).decode().split(":", 1)
        return int(project_text), int(method_text)
    except (UnicodeDecodeError, ValueError):
        return None, None


def _q_method_drag_indices(event: QDropEvent) -> tuple[int | None, int | None]:
    return q_method_drag_indices_from_mime_data(
        event.mimeData().data(Q_METHOD_MIME_TYPE),
    )


def _dataset_with_role(dataset: ReducedDataset, role: SpectrumRole) -> ReducedDataset:
    """Return a validated role change without altering the original numeric values."""

    spectra = tuple(replace(spectrum, role=role) for spectrum in dataset.spectra)
    return replace(dataset, role=role, spectra=spectra)
