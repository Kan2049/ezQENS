"""Minimal application launcher for the ezQENS desktop GUI."""

from __future__ import annotations

import os
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSettings, QTimer
from PySide6.QtGui import QFileOpenEvent, QIcon
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

from ezqens.gui.icons import IconName, load_icon
from ezqens.gui.main_window import MainWindow
from ezqens.gui.theme import application_appearance_controller
from ezqens.gui.typography import configure_typography
from ezqens.gui.unexpected_error import install_unexpected_error_reporter

_ASSETS = Path(__file__).with_name("assets")


class _ProjectFileOpener(QObject):
    """Deliver launch and Finder open requests through the regular Project action."""

    def __init__(self, application: QApplication) -> None:
        super().__init__(application)
        self._window: MainWindow | None = None
        self._pending: deque[Path] = deque()
        self._opening = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._open_pending)
        application.installEventFilter(self)

    def attach(self, window: MainWindow, arguments: Sequence[str]) -> None:
        self._window = window
        for argument in arguments:
            if not argument.startswith("-"):
                self._enqueue(argument)
        self._schedule()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if isinstance(event, QFileOpenEvent):
            self._enqueue(event.file() or event.url().toLocalFile())
            return True
        return super().eventFilter(watched, event)

    def _enqueue(self, filename: str) -> None:
        path = Path(filename)
        if path.suffix.casefold() == ".ezqens":
            self._pending.append(path.absolute())
            self._schedule()

    def _schedule(self) -> None:
        if self._window is not None and self._pending and not self._opening:
            self._timer.start(0)

    def _open_pending(self) -> None:
        window = self._window
        if window is None:
            return
        # Opening a Project can run a modal loop. Keep new requests queued.
        self._opening = True
        try:
            while self._pending:
                window.open_project(self._pending.popleft())
        finally:
            self._opening = False
            self._schedule()


def _window_icon() -> QIcon:
    icon = _ASSETS / "ezqens.ico"
    if not icon.is_file():
        icon = Path(__file__).resolve().parents[3] / "packaging/icons/ezqens.ico"
    return QIcon(str(icon))


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    """Return the process QApplication, creating and styling it when needed."""
    existing = QCoreApplication.instance()
    if existing is not None:
        if not isinstance(existing, QApplication):
            message = (
                "ezQENS GUI requires QApplication, but a non-GUI "
                "QCoreApplication already owns this process."
            )
            raise RuntimeError(message)
        configure_typography(existing)
        application_appearance_controller(existing)
        install_unexpected_error_reporter(existing)
        existing.setWindowIcon(_window_icon())
        return existing

    QCoreApplication.setOrganizationName("ezQENS")
    QCoreApplication.setApplicationName("ezQENS")
    application = QApplication(list(argv) if argv is not None else sys.argv)
    application.setApplicationDisplayName("ezQENS")
    application.setWindowIcon(_window_icon())
    configure_typography(application)
    application_appearance_controller(application)
    install_unexpected_error_reporter(application)
    return application


def main() -> int:
    """Launch the native ezQENS desktop application."""
    if os.environ.get("EZQENS_PACKAGING_SMOKE") == "1":
        return _smoke_check()
    application = create_application(sys.argv[:1])
    opener = _ProjectFileOpener(application)
    try:
        window = MainWindow()
        window.show()
        opener.attach(window, sys.argv[1:])
        return application.exec()
    finally:
        application.removeEventFilter(opener)
        opener.deleteLater()


def _smoke_check() -> int:
    """Verify packaged UI assets on the active Qt platform and return an exit code."""
    try:
        application = create_application(sys.argv[:1])
        with TemporaryDirectory(prefix="ezqens-smoke-") as directory:
            settings = QSettings(
                str(Path(directory) / "smoke.ini"), QSettings.Format.IniFormat
            )
            window = MainWindow(export_settings=settings)
            window.show()
            application.processEvents()
            try:
                loaded = (
                    application.font().family() == "Inter"
                    and not window.windowIcon().pixmap(32, 32).isNull()
                    and all(
                        QSvgRenderer(
                            str(_ASSETS / "controls" / f"{name}.svg")
                        ).isValid()
                        for name in ("check", "down", "mixed", "right", "up")
                    )
                    and all(_icon_is_painted(name) for name in IconName)
                )
                return 0 if loaded else 1
            finally:
                window.close()
    except Exception:  # noqa: BLE001 - a windowed frozen app reports via exit status
        return 1


def _icon_is_painted(name: IconName) -> bool:
    image = load_icon(name, "#222222").pixmap(18, 18).toImage()
    return any(
        image.pixelColor(x, y).alpha()
        for y in range(image.height())
        for x in range(image.width())
    )
