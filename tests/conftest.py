"""Isolate Qt widgets between tests without changing dialog tests."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import count
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication, QWidget

_WIDGET_REPORT = pytest.StashKey[list[str]]()


@pytest.fixture
def qt_slot_errors(monkeypatch: pytest.MonkeyPatch) -> list[BaseException]:
    """Capture exceptions Qt delivers to Python's hook instead of the caller."""

    errors: list[BaseException] = []
    monkeypatch.setattr(
        sys, "excepthook", lambda _kind, error, _traceback: errors.append(error)
    )
    return errors


def mock_save_panel(
    monkeypatch: pytest.MonkeyPatch,
    choose: Callable[[QWidget, str, str, str], tuple[str, str]],
) -> None:
    """Replace the modal interaction while keeping QFileDialog's path handling."""

    from PySide6.QtWidgets import QDialog, QFileDialog
    from shiboken6 import isValid

    def execute(dialog: QFileDialog) -> int:
        parent = dialog.parentWidget()
        assert parent is not None
        path, selected_filter = choose(
            parent,
            dialog.windowTitle(),
            dialog.selectedFiles()[0],
            ";;".join(dialog.nameFilters()),
        )
        if not path or not isValid(dialog):
            return QDialog.DialogCode.Rejected.value
        dialog.selectNameFilter(selected_filter)
        dialog.filterSelected.emit(selected_filter)
        dialog.selectFile(path)
        return QDialog.DialogCode.Accepted.value

    monkeypatch.setattr(QFileDialog, "exec", execute)


@contextmanager
def _noninteractive_window_close() -> Iterator[None]:
    from ezqens.gui.main_window import MainWindow

    def close_without_prompts(self: MainWindow) -> bool:
        self._flush_project_run_events()
        return True

    with pytest.MonkeyPatch.context() as teardown_patch:
        teardown_patch.setattr(MainWindow, "_resolve_quit", close_without_prompts)
        yield


def _application() -> QApplication | None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if isinstance(app, QApplication) else None


def _top_level_widgets() -> set[QWidget]:
    app = _application()
    return set() if app is None else set(app.topLevelWidgets())


def _dispose_new_widgets(
    app: QApplication, before: set[QWidget], *, legacy_close: bool = False
) -> Counter[str]:
    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    from shiboken6 import Shiboken

    from ezqens.gui.main_window import MainWindow

    with _noninteractive_window_close():
        if legacy_close:
            # Preserve the old close pass, including its non-interactive prompt.
            # Do not delete widgets from fixtures that predate this test.
            for widget in app.topLevelWidgets():
                if (
                    Shiboken.isValid(widget)
                    and isinstance(widget, MainWindow)
                    and widget.isVisible()
                ):
                    widget.close()
        widgets = [widget for widget in app.topLevelWidgets() if widget not in before]
        # Close child windows before their owners (e.g. a running AutoFit dialog).
        widgets.sort(key=lambda widget: widget.parentWidget() is None)
        for widget in widgets:
            if Shiboken.isValid(widget):
                widget.close()

        def running_workers() -> bool:
            return any(
                thread.isRunning()
                for widget in widgets
                if Shiboken.isValid(widget)
                for thread in widget.findChildren(QThread)
            )

        # Close cancels runs asynchronously. Keep the owner alive until Qt can
        # deliver the thread's completion and its follow-up close.
        deadline = time.monotonic() + 5.0
        while running_workers() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        if running_workers():
            pytest.fail("A GUI test left a running QThread after window close")
        for widget in widgets:
            if Shiboken.isValid(widget):
                widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return Counter(
        type(widget).__name__
        for widget in app.topLevelWidgets()
        if widget not in before
    )


@pytest.fixture(scope="module", autouse=True)
def gui_module_widgets(request: pytest.FixtureRequest) -> Iterator[Counter[str] | None]:
    """Keep module fixture widgets through their last test, then dispose them."""

    if not request.module.__name__.startswith("test_gui"):
        yield None
        return
    before = _top_level_widgets()
    report = (
        Counter[str]() if os.environ.get("EZQENS_TEST_WIDGET_LEAKS") == "1" else None
    )
    with _noninteractive_window_close():
        yield report
    app = _application()
    if app is None:
        return
    _dispose_new_widgets(app, before)
    if report is not None:
        from PySide6.QtCore import QObject
        from shiboken6 import Shiboken

        # Some QObject wrappers (e.g. QPointingDevice) are unhashable.
        live = {
            id(obj): obj
            for obj in Shiboken.getAllValidWrappers()
            if isinstance(obj, QObject)
        }
        widgets = app.topLevelWidgets()
        for root in (app, *widgets):
            live[id(root)] = root
            live.update((id(obj), obj) for obj in root.findChildren(QObject))
        types = Counter(type(widget).__name__ for widget in widgets)
        records = request.config.stash.setdefault(_WIDGET_REPORT, [])
        records.append(
            f"{request.module.__name__}: surviving top-level widgets {dict(types)}; "
            f"live QObjects {len(live)}; test cleanup survivors {dict(report)}"
        )


@pytest.fixture(autouse=True)
def legacy_window_teardown(
    request: pytest.FixtureRequest, gui_module_widgets: Counter[str] | None
) -> Iterator[None]:
    module = request.module.__name__
    if not module.startswith("test_gui"):
        yield
        return
    before = _top_level_widgets()
    yield
    app = _application()
    if app is not None:
        survivors = _dispose_new_widgets(app, before, legacy_close=True)
        if gui_module_widgets is not None:
            gui_module_widgets.update(survivors)


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    records = config.stash.get(_WIDGET_REPORT, [])
    if records:
        terminalreporter.section("Qt widget cleanup")
        for record in records:
            terminalreporter.write_line(record)


@pytest.fixture(scope="session", autouse=True)
def isolate_default_window_settings(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Give each test window its own default settings store."""
    from PySide6.QtCore import QSettings

    from ezqens.gui import application, main_window, manual_fit_all_q

    directory = tmp_path_factory.mktemp("window-settings")
    sequence = count()

    def settings(_organization: str, _application: str) -> QSettings:
        return QSettings(
            str(directory / f"{next(sequence)}.ini"), QSettings.Format.IniFormat
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            application, "install_unexpected_error_reporter", lambda _app: None
        )
        patch.setattr(main_window, "QSettings", settings)
        patch.setattr(manual_fit_all_q, "QSettings", settings)
        yield
