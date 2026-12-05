"""Minimal application launcher for the ezQENS desktop GUI."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from ezqens.gui.main_window import MainWindow
from ezqens.gui.theme import application_appearance_controller
from ezqens.gui.typography import configure_typography
from ezqens.gui.unexpected_error import install_unexpected_error_reporter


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
        return existing

    QCoreApplication.setOrganizationName("ezQENS")
    QCoreApplication.setApplicationName("ezQENS")
    application = QApplication(list(argv) if argv is not None else sys.argv)
    application.setApplicationDisplayName("ezQENS")
    configure_typography(application)
    application_appearance_controller(application)
    install_unexpected_error_reporter(application)
    return application


def main() -> int:
    """Launch the native ezQENS desktop application."""
    application = create_application()
    window = MainWindow()
    window.show()
    return application.exec()
