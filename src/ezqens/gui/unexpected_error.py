"""Present uncaught Python and Qt callback errors on the GUI thread."""

from __future__ import annotations

import sys
import threading
import traceback
from dataclasses import dataclass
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

from ezqens.workflow import WorkflowError

type _ReportEntry = tuple[tuple[type[BaseException], str, str, int], str]


def _format_report(
    kind: type[BaseException], error: BaseException, tb: TracebackType | None
) -> _ReportEntry:
    frames = traceback.extract_tb(tb)
    location = (frames[-1].filename, frames[-1].lineno or 0) if frames else ("", 0)
    key = (kind, str(error), *location)
    details = "".join(traceback.format_exception(kind, error, tb)).rstrip()
    return key, details


@dataclass(frozen=True)
class WorkerFailure:
    """Carry failure details across threads without retaining exception frames."""

    message: str
    report: _ReportEntry | None = None

    @classmethod
    def capture(cls, error: Exception) -> WorkerFailure:
        report = (
            None
            if isinstance(error, WorkflowError)
            else _format_report(type(error), error, error.__traceback__)
        )
        return cls(str(error), report)

    def show_report(self) -> None:
        if self.report is None:
            return
        _, details = self.report
        print(details, file=sys.stderr)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            reporter = app.findChild(UnexpectedErrorReporter)
            if reporter is not None:
                reporter.reported.emit(self.report)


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
        self.reported.emit(_format_report(kind, error, tb))

    @Slot(object)
    def _display(
        self,
        entry: _ReportEntry,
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
        from ezqens.gui.main_window import MainWindow

        parent = self._application.activeWindow()
        while parent is not None and not isinstance(parent, MainWindow):
            parent = parent.parentWidget()
        if parent is None:
            parent = next(
                (
                    widget
                    for widget in self._application.topLevelWidgets()
                    if isinstance(widget, MainWindow) and widget.isVisible()
                ),
                None,
            )
        dialog = QDialog(parent)
        dialog.setObjectName("ezqensDialog")
        dialog.setWindowTitle("Unexpected Error")
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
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
