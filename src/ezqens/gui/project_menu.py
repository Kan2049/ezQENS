"""Welcome commands and recent Project menu entries."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QFontMetrics,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
)
from PySide6.QtWidgets import QMenu, QToolButton, QWidget

from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS, AppearanceController, tokens_for


class WelcomePane(QWidget):
    """Position the welcome group relative to the available content height."""

    def __init__(self, group: QWidget) -> None:
        super().__init__()
        self._group = group
        group.setParent(self)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt virtual.
        super().resizeEvent(event)
        size = self._group.sizeHint()
        self._group.resize(size)
        self._group.move(
            (self.width() - size.width()) // 2,
            max(0, round(0.38 * self.height() - size.height() / 2)),
        )


class WelcomeEntry(QToolButton):
    """A text-sized command with app icons and a keyboard focus ring."""

    _icon_size = 14
    _icon_gap = 6
    _inset = 4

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

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt virtual.
        metrics = self.fontMetrics()
        icon_slot = self._icon_size + self._icon_gap
        width = metrics.horizontalAdvance(self.text()) + icon_slot + 2 * self._inset
        if self.trailing_icon is not None:
            width += icon_slot
        return QSize(width, max(metrics.height(), self._icon_size))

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
            load_icon(self.trailing_icon, color.name()).paint(painter, icon_rect)
        if self.hasFocus() and self._keyboard_focus:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QColor(tokens.border_focus))
            painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), radius, radius)


def fit_recent_popup(menu: QMenu, width_cap: int) -> QSize:
    """Fit standard menu rows to the available width before opening the popup."""

    menu.setMinimumWidth(0)
    menu.setMaximumWidth(width_cap)
    single_line = str.maketrans("\t\n\r", "   ")
    rows = [
        (action, path.translate(single_line))
        for action in menu.actions()
        if isinstance(path := action.data(), str)
    ]
    for action, path in rows:
        action.setText(path.replace("&", "&&"))
    size = menu.sizeHint()
    if not rows or size.width() <= width_cap:
        return size

    metrics = menu.fontMetrics()
    longest = max(metrics.horizontalAdvance(path) for _, path in rows)
    # Measure through QMenu so fonts and the current style determine the chrome.
    budget = max(0, longest - (size.width() - width_cap) - 2)
    for action, path in rows:
        action.setText(_elide_recent_path(path, metrics, budget).replace("&", "&&"))
    menu.setFixedWidth(width_cap)
    return QSize(width_cap, menu.sizeHint().height())


def _elide_recent_path(path: str, metrics: QFontMetrics, budget: int) -> str:
    if metrics.horizontalAdvance(path) <= budget:
        return path
    name = Path(path).name
    prefix = path.removesuffix(name)
    if prefix and name:
        tail = prefix[-1] + name
        prefix_budget = budget - metrics.horizontalAdvance(tail)
        if prefix_budget >= metrics.horizontalAdvance(prefix[:1] + "…"):
            head = metrics.elidedText(
                prefix[:-1], Qt.TextElideMode.ElideRight, prefix_budget
            )
            return head + tail
    return metrics.elidedText(path, Qt.TextElideMode.ElideMiddle, budget)
