"""Present uncaught Python and Qt callback errors on the GUI thread."""

from __future__ import annotations

import sys
import threading
import traceback
from types import TracebackType

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)


class UnexpectedErrorReporter(QObject):
    """Keep one open error report and coalesce repeated exceptions."""

    reported = Signal(object)

    def __init__(self, application: QApplication) -> None:
        super().__init__(application)
        self._application = application
        self._previous_hook = sys.excepthook
        self._previous_thread_hook = threading.excepthook
        self._dialog: QDialog | None = None
        self._details: QPlainTextEdit | None = None
        self._entries: dict[
            tuple[type[BaseException], str, str, int], tuple[str, int]
        ] = {}
        self.reported.connect(self._display, Qt.ConnectionType.QueuedConnection)

    def install(self) -> None:
        sys.excepthook = self.report
        threading.excepthook = self._report_thread

    def _report_thread(self, args: threading.ExceptHookArgs) -> None:
        self._previous_thread_hook(args)
        if args.exc_value is not None:
            self._queue_report(args.exc_type, args.exc_value, args.exc_traceback)

    def report(
        self,
        kind: type[BaseException],
        error: BaseException,
        tb: TracebackType | None,
    ) -> None:
        self._previous_hook(kind, error, tb)
        self._queue_report(kind, error, tb)

    def _queue_report(
        self,
        kind: type[BaseException],
        error: BaseException,
        tb: TracebackType | None,
    ) -> None:
        if issubclass(kind, (KeyboardInterrupt, SystemExit)):
            return
        thread = QThread.currentThread()
        if thread == self.thread() and thread.loopLevel() == 0:
            return
        frames = traceback.extract_tb(tb)
        location = (frames[-1].filename, frames[-1].lineno) if frames else ("", 0)
        key = (kind, str(error), *location)
        details = "".join(traceback.format_exception(kind, error, tb)).rstrip()
        self.reported.emit((key, details))

    @Slot(object)
    def _display(
        self,
        entry: tuple[tuple[type[BaseException], str, str, int], str],
    ) -> None:
        if QThread.currentThread().loopLevel() == 0:
            return
        key, details = entry
        if self._dialog is None:
            self._open_dialog()
        original, count = self._entries.get(key, (details, 0))
        self._entries[key] = (original, count + 1)
        assert self._details is not None
        self._details.setPlainText(
            "\n\n".join(
                f"{detail}\nRepeated {count} times" if count > 1 else detail
                for detail, count in self._entries.values()
            )
        )

    def _open_dialog(self) -> None:
        dialog = QDialog(self._application.activeWindow())
        dialog.setObjectName("ezqensDialog")
        dialog.setWindowTitle("Unexpected Error")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        message = QLabel(
            "ezQENS ran into an unexpected error. You can keep working; "
            "saving your Project under a new name is recommended."
        )
        message.setWordWrap(True)
        layout.addWidget(message)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.hide()
        layout.addWidget(details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        toggle = buttons.addButton(
            "Show Details", QDialogButtonBox.ButtonRole.ActionRole
        )
        copy = buttons.addButton("Copy Details", QDialogButtonBox.ButtonRole.ActionRole)
        toggle.setCheckable(True)
        toggle.toggled.connect(details.setVisible)
        toggle.toggled.connect(
            lambda visible: toggle.setText(
                "Hide Details" if visible else "Show Details"
            )
        )
        copy.clicked.connect(
            lambda: self._application.clipboard().setText(details.toPlainText())
        )
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        self._dialog = dialog
        self._details = details
        dialog.finished.connect(lambda: self._reset(dialog))
        dialog.destroyed.connect(lambda: self._reset(dialog))
        dialog.resize(510, dialog.sizeHint().height())
        dialog.show()

    def _reset(self, dialog: QDialog) -> None:
        if self._dialog is dialog:
            self._dialog = None
            self._details = None
            self._entries.clear()


def install_unexpected_error_reporter(application: QApplication) -> None:
    if application.findChild(UnexpectedErrorReporter) is None:
        UnexpectedErrorReporter(application).install()
