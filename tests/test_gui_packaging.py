"""Desktop startup integration used by the frozen application."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QSettings, QUrl
from PySide6.QtGui import QDesktopServices, QFileOpenEvent, QFont, QIcon
from PySide6.QtWidgets import QMenu

import ezqens.gui.application as startup
import ezqens.gui.main_window as gui
from ezqens import __version__
from ezqens.gui import MainWindow, create_application

_GOLDEN = Path(__file__).parent / "fixtures" / "project_v1.ezqens"


@pytest.fixture
def window(tmp_path: Path) -> Iterator[MainWindow]:
    create_application(["test-packaged-startup"])
    main_window = MainWindow(
        export_settings=QSettings(
            str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
        )
    )
    yield main_window
    main_window.close()


def test_launch_opens_relative_project_with_spaces_and_chinese(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_application()
    folder = tmp_path / "项目 folder"
    folder.mkdir()
    project = folder / "散射 data.EZQENS"
    shutil.copyfile(_GOLDEN, project)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["ezQENS", "--ignored", "ignored.txt", "项目 folder/散射 data.EZQENS"],
    )
    monkeypatch.setattr(startup, "MainWindow", lambda: window)

    def briefly_run() -> int:
        app.processEvents()
        return 0

    monkeypatch.setattr(app, "exec", briefly_run)
    assert startup.main() == 0
    assert len(window.workspace.projects) == 1
    assert window.workspace.current_project is window.workspace.projects[0]
    assert window._recent_projects() == [str(project.absolute())]


def test_file_open_events_before_window_and_while_running(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_application()
    first = tmp_path / "第一个 project.ezqens"
    later = tmp_path / "第二个 project.ezqens"
    invalid = tmp_path / "损坏 project.ezqens"
    missing = tmp_path / "不存在 project.ezqens"
    for path in (first, later):
        shutil.copyfile(_GOLDEN, path)
    invalid.write_text("invalid project", encoding="utf-8")
    messages: list[str] = []
    monkeypatch.setattr(
        gui, "show_message_dialog", lambda _, title, _detail: messages.append(title)
    )
    monkeypatch.setattr(sys, "argv", ["ezQENS"])

    def construct_window() -> MainWindow:
        QCoreApplication.sendEvent(app, QFileOpenEvent(str(first)))
        return window

    def briefly_run() -> int:
        app.processEvents()
        assert len(window.workspace.projects) == 1
        for path in (later, invalid, missing, tmp_path / "ignored.txt", first):
            QCoreApplication.sendEvent(
                app, QFileOpenEvent(QUrl.fromLocalFile(str(path)))
            )
        app.processEvents()
        return 0

    monkeypatch.setattr(startup, "MainWindow", construct_window)
    monkeypatch.setattr(app, "exec", briefly_run)
    assert startup.main() == 0
    assert len(window.workspace.projects) == 2
    assert window.workspace.current_project is window.workspace.projects[0]
    assert messages == ["Open Project Failed", "Open Project Failed"]
    assert window._recent_projects() == [str(first.absolute()), str(later.absolute())]


def test_help_opens_the_public_user_guide(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    visited: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", visited.append)
    help_menu = window.menuBar().actions()[-1].menu()
    assert isinstance(help_menu, QMenu)
    guide, about = help_menu.actions()
    assert guide.text() == "ezQENS User Guide"
    assert about is window.about_action
    guide.trigger()
    assert visited == [
        QUrl(
            f"https://github.com/Kan2049/ezQENS/blob/v{__version__}/docs/user_guide.md"
        )
    ]


@pytest.mark.parametrize("platform", ["darwin", "win32", "linux"])
def test_window_icon_follows_platform(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    app = create_application()
    original = app.windowIcon()
    monkeypatch.setattr(startup, "platform", platform, raising=False)
    app.setWindowIcon(QIcon())
    try:
        create_application()
        icon = window.windowIcon()
        if platform == "darwin":
            assert icon.isNull()
        else:
            asset = Path(startup.__file__).with_name("assets") / "ezqens.ico"
            assert asset.is_file()
            assert {
                (size.width(), size.height()) for size in icon.availableSizes()
            } >= {
                (16, 16),
                (24, 24),
                (32, 32),
                (48, 48),
                (64, 64),
                (256, 256),
            }
            assert not icon.pixmap(32, 32).isNull()
    finally:
        app.setWindowIcon(original)


def test_macos_smoke_requires_bundle_icns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_application()
    original = app.windowIcon()
    app.setWindowIcon(QIcon())
    monkeypatch.setattr(startup, "platform", "darwin", raising=False)
    monkeypatch.setenv("EZQENS_PACKAGING_SMOKE", "1")
    contents = tmp_path / "ezQENS.app" / "Contents"
    monkeypatch.setattr(sys, "executable", str(contents / "MacOS" / "ezQENS"))
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    icon = resources / "ezqens.icns"
    shutil.copyfile(
        Path(__file__).parents[1] / "packaging" / "icons" / "ezqens.icns", icon
    )
    try:
        assert startup.main() == 0
        assert app.windowIcon().isNull()
        icon.unlink()
        assert startup.main() == 1
    finally:
        app.setWindowIcon(original)


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_windows_and_linux_smoke_require_runtime_ico(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    app = create_application()
    original = app.windowIcon()
    monkeypatch.setattr(startup, "platform", platform, raising=False)
    monkeypatch.setenv("EZQENS_PACKAGING_SMOKE", "1")
    try:
        assert startup.main() == 0
        assets = tmp_path / "assets"
        shutil.copytree(startup._ASSETS / "controls", assets / "controls")
        monkeypatch.setattr(startup, "_ASSETS", assets)
        assert startup.main() == 1
    finally:
        app.setWindowIcon(original)


def test_smoke_requires_inter_as_application_font(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_application()
    original_font, original_icon = app.font(), app.windowIcon()
    monkeypatch.setattr(startup, "platform", "win32")
    monkeypatch.setenv("EZQENS_PACKAGING_SMOKE", "1")
    try:
        assert startup.main() == 0
        monkeypatch.setattr(
            startup, "configure_typography", lambda app: app.setFont(QFont("Arial"))
        )
        assert startup.main() == 1
        assert app.font().family() == "Arial"
    finally:
        app.setFont(original_font)
        app.setWindowIcon(original_icon)


def test_smoke_requires_valid_control_svg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_application()
    original_icon = app.windowIcon()
    assets = tmp_path / "assets"
    shutil.copytree(startup._ASSETS / "controls", assets / "controls")
    shutil.copyfile(startup._ASSETS / "ezqens.ico", assets / "ezqens.ico")
    monkeypatch.setattr(startup, "_ASSETS", assets)
    monkeypatch.setattr(startup, "platform", "win32")
    monkeypatch.setenv("EZQENS_PACKAGING_SMOKE", "1")
    control = assets / "controls" / "check.svg"
    try:
        assert startup.main() == 0
        control.write_text("invalid SVG", encoding="utf-8")
        assert startup.main() == 1
        control.unlink()
        assert startup.main() == 1
    finally:
        app.setWindowIcon(original_icon)
