"""Small application-owned dialogs for consistent ezQENS workflow feedback."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from ezqens.gui.path_display import display_path


@dataclass(frozen=True)
class DialogChoice:
    """One explicit choice in a compact application dialog."""

    text: str
    value: str
    destructive: bool = False
    default: bool = False
    role: QDialogButtonBox.ButtonRole | None = None
    enabled: bool = True


def choose_resolution(parent: QWidget, names: tuple[str, ...]) -> int | None:
    """Choose a Resolution using full names and a screen-bounded combo box."""

    dialog = QInputDialog(parent)
    dialog.setWindowTitle("Apply Resolution")
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setLabelText("Resolution:")
    dialog.setComboBoxItems(names)
    try:
        combo = dialog.findChild(QComboBox)
        assert combo is not None
        dialog.ensurePolished()
        combo.ensurePolished()
        for index, name in enumerate(names):
            combo.setItemData(index, name, Qt.ItemDataRole.ToolTipRole)
        combo.setToolTip(combo.currentText())
        combo.currentTextChanged.connect(lambda text: combo.setToolTip(text))
        view = combo.view()
        view.setTextElideMode(Qt.TextElideMode.ElideNone)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        font = combo.fontMetrics()
        longest = max(font.horizontalAdvance(name) for name in names)
        option = QStyleOptionComboBox()
        combo.initStyleOption(option)
        preferred = combo.style().sizeFromContents(
            QStyle.ContentsType.CT_ComboBox,
            option,
            QSize(longest, font.height()),
            combo,
        )
        maximum = min(720, parent.screen().availableGeometry().width() * 3 // 4)
        width = min(preferred.width(), maximum)
        combo.setFixedWidth(width)
        view.setMaximumWidth(width)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return combo.currentIndex()
        return None
    finally:
        dialog.deleteLater()


def choose_dialog(
    parent: QWidget | None,
    title: str,
    message: str,
    choices: tuple[DialogChoice, ...],
    *,
    cancel_value: str,
) -> str:
    """Present themed choices with conventional default and Escape behavior."""

    dialog = QDialog(parent)
    dialog.setObjectName("ezqensDialog")
    dialog.setWindowTitle(title)
    dialog.setModal(True)
    dialog.setMinimumWidth(340)
    selected = cancel_value

    heading = QLabel(title)
    heading.setObjectName("ezqensDialogTitle")
    body = QLabel(message)
    body.setObjectName("ezqensDialogMessage")
    body.setWordWrap(True)

    buttons = QDialogButtonBox()
    default_button = None
    for choice in choices:
        button = QPushButton(choice.text)
        button.setProperty("destructive", choice.destructive)
        button.setEnabled(choice.enabled)
        if choice.role is not None:
            role = choice.role
        elif choice.value == cancel_value and len(choices) > 1:
            role = QDialogButtonBox.ButtonRole.RejectRole
        elif choice.destructive:
            role = QDialogButtonBox.ButtonRole.DestructiveRole
        else:
            role = QDialogButtonBox.ButtonRole.AcceptRole
        buttons.addButton(button, role)
        button.setAutoDefault(choice.default)
        if choice.default:
            default_button = button

        def accept(
            _checked: bool = False,
            *,
            value: str = choice.value,
        ) -> None:
            nonlocal selected
            selected = value
            if value == cancel_value and len(choices) > 1:
                dialog.reject()
            else:
                dialog.accept()

        button.clicked.connect(accept)
    if default_button is not None:
        default_button.setDefault(True)

    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    layout.addWidget(heading)
    layout.addWidget(body)
    layout.addWidget(buttons)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    try:
        dialog.exec()
        return selected
    finally:
        dialog.deleteLater()


def confirm_dialog(
    parent: QWidget | None,
    title: str,
    message: str,
    *,
    accept_text: str = "Continue",
    destructive: bool = False,
) -> bool:
    """Return whether the user accepts one ordinary or destructive action."""

    return (
        choose_dialog(
            parent,
            title,
            message,
            (
                DialogChoice("Cancel", "cancel"),
                DialogChoice(
                    accept_text,
                    "accept",
                    destructive=destructive,
                    default=True,
                    role=QDialogButtonBox.ButtonRole.AcceptRole,
                ),
            ),
            cancel_value="cancel",
        )
        == "accept"
    )


def show_message_dialog(parent: QWidget | None, title: str, message: str) -> None:
    """Show one themed acknowledgement without native message-box styling."""

    choose_dialog(
        parent,
        title,
        message,
        (DialogChoice("OK", "ok", default=True),),
        cancel_value="ok",
    )


@contextmanager
def busy_feedback(owner: QWidget, message: str) -> Iterator[None]:
    """Paint the working state before synchronous work blocks the event loop."""

    window = owner.window()
    label = QLabel(message, window)
    label.setObjectName("busyFeedback")
    label.adjustSize()
    label.move(
        (window.width() - label.width()) // 2, window.height() - label.height() - 12
    )
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        label.show()
        label.raise_()
        label.repaint()
        yield
    finally:
        QApplication.restoreOverrideCursor()
        if isValid(label):
            label.hide()
            label.deleteLater()


def filename_suffix(path: Path) -> str:
    """Return a filename's last extension, including for names like '.png'."""

    _, dot, suffix = path.name.rpartition(".")
    return suffix.casefold() if dot else ""


def _final_save_path(path: Path, suffix: str) -> Path:
    extension = f".{suffix}"
    if filename_suffix(path) == suffix.casefold():
        return path
    return path.with_name(path.name + extension)


def choose_save_path(
    parent: QWidget,
    title: str,
    filename: str,
    formats: dict[str, str],
    *,
    directory: Path | None = None,
    before_replace: Callable[[], bool] | None = None,
) -> Path | None:
    """Use the platform picker and check replacements for appended suffixes."""

    dialog = QFileDialog(parent, title)
    try:
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilters(list(formats))
        suffix = next(iter(formats.values()))
        dialog.setDefaultSuffix(suffix)
        dialog.filterSelected.connect(
            lambda selected: dialog.setDefaultSuffix(formats.get(selected, suffix))
        )
        if directory is not None:
            dialog.setDirectory(str(directory))
        dialog.selectFile(filename)
        if dialog.exec() != QDialog.DialogCode.Accepted or not isValid(dialog):
            return None
        path = Path(dialog.selectedFiles()[0])
        final_path = _final_save_path(
            path, formats.get(dialog.selectedNameFilter(), suffix)
        )
    finally:
        if isValid(dialog):
            dialog.deleteLater()

    if path != final_path and os.path.lexists(final_path):
        if before_replace is not None and not before_replace():
            return None
        if not confirm_dialog(
            parent,
            "Replace File",
            f"Replace the existing file “{display_path(final_path, posix='name')}”?",
            accept_text="Replace",
            destructive=True,
        ):
            return None
    return final_path


class RunEventQueue:
    """Hold a run's GUI callbacks while a foreign modal or popup owns input."""

    def __init__(self, owner: QWidget) -> None:
        self.owner = owner
        self._events: deque[Callable[[], None]] = deque()
        self._replaying = False
        self._flushing = 0
        self.timer = QTimer(owner)
        self.timer.setSingleShot(True)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._replay)

    @property
    def pending(self) -> bool:
        return bool(self._events)

    def clear(self) -> None:
        self._events.clear()
        self.timer.stop()

    def _foreign_dialog(self) -> bool:
        modal = QApplication.activeModalWidget()
        return (modal is not None and modal is not self.owner) or (
            QApplication.activePopupWidget() is not None
        )

    def defer(self, event: Callable[[], None]) -> bool:
        # Bypass exactly the replayed entry, not events it may emit reentrantly.
        if self._replaying:
            self._replaying = False
            return False
        if self._flushing or self._foreign_dialog() or self._events:
            self._events.append(event)
            if not self.timer.isActive():
                self.timer.start()
            return True
        return False

    def flush(self) -> None:
        """Deliver pending presentation before a user action, even inside dialogs."""

        self.timer.stop()
        self._flushing += 1
        try:
            while self._events:
                self._deliver_next()
        finally:
            self._flushing -= 1
            self._schedule_pending()

    def _deliver_next(self) -> None:
        event = self._events.popleft()
        self._replaying = True
        try:
            event()
        finally:
            self._replaying = False

    def _replay(self) -> None:
        try:
            while self._events and not self._foreign_dialog():
                self._deliver_next()
        finally:
            self._schedule_pending()

    def _schedule_pending(self) -> None:
        if self._events:
            self.timer.start()
        else:
            self.timer.stop()
