"""Small application-owned dialogs for consistent ezQENS workflow feedback."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class DialogChoice:
    """One explicit choice in a compact application dialog."""

    text: str
    value: str
    destructive: bool = False
    default: bool = False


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

    buttons = QHBoxLayout()
    buttons.setContentsMargins(0, 0, 0, 0)
    buttons.setSpacing(6)
    buttons.addStretch(1)
    for choice in choices:
        button = QPushButton(choice.text)
        button.setProperty("destructive", choice.destructive)
        button.setDefault(choice.default)
        button.setAutoDefault(choice.default)

        def accept(
            _checked: bool = False,
            *,
            value: str = choice.value,
        ) -> None:
            nonlocal selected
            selected = value
            dialog.accept()

        button.clicked.connect(accept)
        buttons.addWidget(button)

    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    layout.addWidget(heading)
    layout.addWidget(body)
    layout.addLayout(buttons)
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
            self.timer.stop()

    def _deliver_next(self) -> None:
        event = self._events.popleft()
        self._replaying = True
        try:
            event()
        finally:
            self._replaying = False

    def _replay(self) -> None:
        while self._events and not self._foreign_dialog():
            self._deliver_next()
        if self._events:
            self.timer.start()
        else:
            self.timer.stop()
