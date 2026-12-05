"""Welcome commands and recent Project menu entries."""

from __future__ import annotations

from pathlib import Path
from sys import platform

from PySide6.QtCore import (
    QModelIndex,
    QPersistentModelIndex,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.theme import (
    DEFAULT_LAYOUT_TOKENS,
    AppearanceController,
    tokens_for,
)

WELCOME_LEVEL_GAP = 24
_RECENT_PATH_ROLE = Qt.ItemDataRole.UserRole
_RECENT_ROW_INSET = 6


def _recent_row_height(metrics: QFontMetrics) -> int:
    return metrics.height() + 4


def recent_display_path(path: str) -> str:
    """Abbreviate the local home directory for display only."""

    if platform not in ("darwin", "linux"):
        return path
    try:
        relative = Path(path).relative_to(Path.home())
    except (ValueError, RuntimeError):
        return path
    return "~" if relative == Path() else f"~/{relative.as_posix()}"


class WelcomePane(QWidget):
    """Position the welcome group relative to the available content height."""

    def __init__(
        self, group: QWidget, entry: WelcomeEntry, recent: WelcomeRecentList
    ) -> None:
        super().__init__()
        self._group = group
        self._entry = entry
        self._recent = recent
        group.setParent(self)
        self._recent_frame = QFrame(self)
        self._recent_frame.setObjectName("welcomeRecentFrame")
        frame_layout = QVBoxLayout(self._recent_frame)
        frame_layout.setContentsMargins(5, 5, 5, 5)
        frame_layout.addWidget(recent)
        self._recent_frame.hide()
        entry.setCheckable(True)
        entry.toggled.connect(self._set_recent_expanded)
        entry.recent_navigation.connect(self._navigate_recent)
        recent.collapse_requested.connect(self._collapse_recent)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt virtual.
        super().resizeEvent(event)
        self._position_contents()

    def _position_contents(self) -> None:
        size = self._group.sizeHint()
        self._group.resize(size)
        self._group.move(
            (self.width() - size.width()) // 2,
            max(0, round(0.38 * self.height() - size.height() / 2)),
        )
        if self._entry.isChecked():
            below = self._entry.mapTo(self, self._entry.rect().bottomLeft()).y() + 1
            top = below + WELCOME_LEVEL_GAP
            size = self._recent_frame.sizeHint()
            width = min(
                max(size.width(), self._entry.width()), 560, int(0.7 * self.width())
            )
            height = min(size.height(), max(0, self.height() - top))
            self._recent_frame.setGeometry(
                (self.width() - width) // 2, top, width, height
            )

    def set_recent_paths(self, paths: list[str]) -> None:
        self._recent.set_paths(paths)
        self._entry.setEnabled(bool(paths))
        if not paths:
            self._entry.setChecked(False)
        self._position_contents()

    def _set_recent_expanded(self, expanded: bool) -> None:
        self._recent_frame.setVisible(expanded)
        self._position_contents()

    def _collapse_recent(self) -> None:
        self._entry.setChecked(False)
        self._entry.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _navigate_recent(self, key: int) -> None:
        if key == Qt.Key.Key_Escape:
            self._collapse_recent()
        else:
            row = 0 if key == Qt.Key.Key_Down else self._recent.count() - 1
            self._recent.setCurrentRow(row)
            self._recent.setFocus(Qt.FocusReason.ShortcutFocusReason)


class WelcomeEntry(QToolButton):
    """A text-sized command with app icons and a keyboard focus ring."""

    _icon_size = 14
    _icon_gap = 6
    _inset = 4
    recent_navigation = Signal(int)

    def __init__(
        self,
        text: str,
        icon: IconName,
        appearance: AppearanceController,
        *,
        submenu: bool = False,
    ) -> None:
        super().__init__()
        self.setObjectName("welcomeEntry")
        self.setText(text)
        self._appearance = appearance
        self._keyboard_focus = False
        self.leading_icon = icon
        self.trailing_icon = IconName.CHEVRON_DOWN if submenu else None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt virtual.
        metrics = self.fontMetrics()
        icon_slot = self._icon_size + self._icon_gap
        width = metrics.horizontalAdvance(self.text()) + icon_slot + 2 * self._inset
        if self.trailing_icon is not None:
            width += icon_slot
        return QSize(width, _recent_row_height(metrics))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt virtual.
        return self.sizeHint()

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt virtual.
        reason = event.reason()
        if reason in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason,
        ):
            self._keyboard_focus = True
        elif reason == Qt.FocusReason.MouseFocusReason:
            self._keyboard_focus = False
        super().focusInEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt virtual.
        self._keyboard_focus = False
        super().mousePressEvent(event)
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt virtual.
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
        elif self.isChecked() and key in (
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
            Qt.Key.Key_Escape,
        ):
            self.recent_navigation.emit(key)
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 - Qt virtual.
        tokens = tokens_for(self._appearance.current_scheme)
        color = QColor(tokens.text_muted)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        radius = DEFAULT_LAYOUT_TOKENS.control_radius
        if self.underMouse() and self.isEnabled():
            color = color.darker(110)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens.workspace_hover))
            painter.drawRoundedRect(self.rect(), radius, radius)
        painter.setFont(self.font())
        painter.setPen(color)
        icon_y = (self.height() - self._icon_size) // 2
        icon_rect = QRect(self._inset, icon_y, self._icon_size, self._icon_size)
        load_icon(self.leading_icon, color.name()).paint(painter, icon_rect)
        text_left = icon_rect.right() + 1 + self._icon_gap
        text_width = self.fontMetrics().horizontalAdvance(self.text())
        text_rect = QRect(text_left, 0, text_width, self.height())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, self.text())
        if self.trailing_icon is not None:
            icon_rect.moveLeft(text_rect.right() + 1 + self._icon_gap)
            painter.save()
            if self.isChecked():
                centre = QRectF(icon_rect).center()
                painter.translate(centre)
                painter.rotate(180)
                painter.translate(-centre)
            load_icon(self.trailing_icon, color.name()).paint(painter, icon_rect)
            painter.restore()
        if self.hasFocus() and self._keyboard_focus:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QColor(tokens.border_focus))
            painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), radius, radius)


class WelcomeRecentList(QListWidget):
    """Inline recent projects with native list navigation and scrolling."""

    open_requested = Signal(str)
    clear_requested = Signal()
    collapse_requested = Signal()

    def __init__(self, appearance: AppearanceController) -> None:
        super().__init__()
        self.setObjectName("welcomeRecentList")
        self.setAccessibleName("Recent Projects")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        self.setItemDelegate(_RecentRowDelegate(appearance, self))
        self.itemClicked.connect(self._activate)

    def set_paths(self, paths: list[str]) -> None:
        self.clear()
        for path in paths:
            display = recent_display_path(path).translate(
                str.maketrans("\t\n\r", "   ")
            )
            row = QListWidgetItem(display)
            row.setData(_RECENT_PATH_ROLE, path)
            row.setToolTip(path)
            self.addItem(row)
        if paths:
            self.addItem("Clear Menu")
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt virtual.
        metrics = self.fontMetrics()
        width = max(
            (
                metrics.horizontalAdvance(self.item(row).text())
                for row in range(self.count())
            ),
            default=0,
        )
        height = sum(self.sizeHintForRow(row) for row in range(self.count()))
        return QSize(width + 2 * _RECENT_ROW_INSET, height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt virtual.
        return QSize(0, 0)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt virtual.
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.collapse_requested.emit()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            row = self.currentItem()
            if row is not None:
                self._activate(row)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def _activate(self, row: QListWidgetItem) -> None:
        path = row.data(_RECENT_PATH_ROLE)
        if isinstance(path, str):
            self.open_requested.emit(path)
        else:
            self.clear_requested.emit()


def recent_row_parts(
    display: str, metrics: QFontMetrics, width: int
) -> tuple[str, str]:
    """Fit the folder ahead of the filename, preserving the filename where it fits."""

    name = Path(display).name or display
    folder = display.removesuffix(name)
    name_width = metrics.horizontalAdvance(name)
    if name_width > width:
        return "", metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, width)
    if metrics.horizontalAdvance(folder) + name_width > width:
        # Preserve the separator so both parts still read as a path.
        separator = folder[-1:]
        remaining = width - name_width - metrics.horizontalAdvance(separator)
        folder = metrics.elidedText(
            folder[:-1], Qt.TextElideMode.ElideMiddle, max(0, remaining)
        )
        folder = folder + separator if folder else ""
    return folder, name


class _RecentRowDelegate(QStyledItemDelegate):
    _clear_gap = 8

    def __init__(self, appearance: AppearanceController, parent: QWidget) -> None:
        super().__init__(parent)
        self._appearance = appearance

    def sizeHint(  # noqa: N802 - Qt virtual.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        self.initStyleOption(option, index)
        metrics = option.fontMetrics
        clear = not isinstance(index.data(_RECENT_PATH_ROLE), str)
        return QSize(
            1,  # Fill the viewport width, even when the path is longer.
            _recent_row_height(metrics) + (self._clear_gap if clear else 0),
        )

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        self.initStyleOption(option, index)
        tokens = tokens_for(self._appearance.current_scheme)
        rect = QRect(option.rect)
        clear = not isinstance(index.data(_RECENT_PATH_ROLE), str)
        painter.save()
        if clear:
            rule = QRect(
                rect.left() + _RECENT_ROW_INSET,
                rect.top() + 2,
                rect.width() - 2 * _RECENT_ROW_INSET,
                1,
            )
            painter.fillRect(rule, QColor(tokens.border_subtle))
            rect.adjust(0, self._clear_gap, 0, 0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(rect)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        folder_color = QColor(tokens.text_muted)
        name_color = QColor(tokens.recent_filename)
        radius = DEFAULT_LAYOUT_TOKENS.control_radius
        if hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tokens.workspace_hover))
            painter.drawRoundedRect(rect, radius, radius)
            folder_color = folder_color.darker(110)
            name_color = name_color.darker(110)
        painter.setFont(option.font)
        text_rect = rect.adjusted(_RECENT_ROW_INSET, 0, -_RECENT_ROW_INSET, 0)
        if clear:
            painter.setPen(folder_color)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, option.text)
        else:
            folder, name = recent_row_parts(
                option.text, option.fontMetrics, text_rect.width()
            )
            painter.setPen(folder_color)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, folder)
            text_rect.setLeft(
                text_rect.left() + option.fontMetrics.horizontalAdvance(folder)
            )
            painter.setPen(name_color)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, name)
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QColor(tokens.border_focus))
            painter.drawRoundedRect(rect.adjusted(0, 0, -1, -1), radius, radius)
        painter.restore()
