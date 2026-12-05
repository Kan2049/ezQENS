"""Small, theme-aware seam for the shell's restrained line icons."""

from __future__ import annotations

from enum import Enum
from importlib import resources
from math import floor

from PySide6.QtCore import QByteArray, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QApplication, QStyleOption, QToolButton

from ezqens.gui.theme import DEFAULT_LAYOUT_TOKENS


class IconName(Enum):
    """The small set of icons used by the application shell."""

    PROJECT = "plus"
    REMOVE = "minus"
    IMPORT = "folder-input"
    FOLDER_OPEN = "folder-open"
    CLOCK = "clock"
    UNDO = "undo-2"
    REDO = "redo-2"
    INSPECTOR_SHOW = "panel-right-open"
    INSPECTOR_HIDE = "panel-right-close"
    RESOLUTION = "resolution"
    LOCK = "lock-keyhole"
    CHAIN = "link-2"
    CHEVRON_RIGHT = "chevron-right"
    CHEVRON_DOWN = "chevron-down"
    HOUSE = "house"
    ZOOM_IN = "zoom-in"
    HAND = "hand"
    RECTANGLE = "rectangle"
    LASSO = "lasso"
    BOUNDARY = "boundary"


def icon_tool_button(name: str, tooltip: str | None = None) -> QToolButton:
    """Create a square toolbar button with a name independent of its icon."""

    button = QToolButton()
    button.setAccessibleName(name)
    button.setToolTip(tooltip or name)
    button.setProperty("squareTool", True)
    tokens = DEFAULT_LAYOUT_TOKENS
    button.setFixedSize(tokens.control_height, tokens.control_height)
    button.setIconSize(QSize(tokens.control_icon_size, tokens.control_icon_size))
    return button


class _SvgIconEngine(QIconEngine):
    """Render the token-colored SVG at Qt's requested device resolution."""

    def __init__(self, svg: QByteArray) -> None:
        super().__init__()
        self._svg = svg
        self._renderer = QSvgRenderer(svg)
        self._pixmaps: dict[tuple[int, int, float, QIcon.Mode], QPixmap] = {}

    def clone(self) -> QIconEngine:
        return _SvgIconEngine(self._svg)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        return self.scaledPixmap(size, mode, state, 1.0)

    def scaledPixmap(  # noqa: N802 - Qt virtual.
        self, size: QSize, mode: QIcon.Mode, state: QIcon.State, scale: float
    ) -> QPixmap:
        key = (size.width(), size.height(), scale, mode)
        if key in self._pixmaps:
            return self._pixmaps[key]
        pixmap = QPixmap(
            floor(size.width() * scale + 0.5),
            floor(size.height() * scale + 0.5),
        )
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        side = min(pixmap.width(), pixmap.height())
        self._renderer.render(
            painter,
            QRectF(
                (pixmap.width() - side) / 2, (pixmap.height() - side) / 2, side, side
            ),
        )
        painter.end()
        if mode is not QIcon.Mode.Normal:
            pixmap = QApplication.style().generatedIconPixmap(
                mode, pixmap, QStyleOption()
            )
        pixmap.setDevicePixelRatio(scale)
        self._pixmaps[key] = pixmap
        return pixmap

    def paint(
        self, painter: QPainter, rect: QRect, mode: QIcon.Mode, state: QIcon.State
    ) -> None:
        pixmap = self.scaledPixmap(
            rect.size(), mode, state, painter.device().devicePixelRatioF()
        )
        painter.drawPixmap(rect, pixmap)


_icon_cache: dict[tuple[IconName, str], QIcon] = {}


def load_icon(name: IconName, color: str) -> QIcon:
    """Return a cached, token-colored Lucide line icon."""
    cache_key = (name, color)
    cached = _icon_cache.get(cache_key)
    if cached is not None:
        return cached

    icon_file = resources.files("ezqens.gui").joinpath(
        "assets",
        "icons",
        f"{name.value}.svg",
    )
    svg = icon_file.read_text(encoding="utf-8").replace("currentColor", color)
    icon = QIcon(_SvgIconEngine(QByteArray(svg.encode("utf-8"))))
    _icon_cache[cache_key] = icon
    return icon


def apply_disclosure_icon(
    button: QAbstractButton,
    *,
    expanded: bool,
    color: str,
) -> None:
    """Apply one restrained chevron while retaining a comfortable hit target."""

    button.setProperty("compactDisclosure", True)
    button.setProperty("disclosureExpanded", expanded)
    button.setIcon(
        load_icon(
            IconName.CHEVRON_DOWN if expanded else IconName.CHEVRON_RIGHT,
            color,
        ),
    )
    button.setIconSize(QSize(9, 9))
    button.setMinimumHeight(22)
