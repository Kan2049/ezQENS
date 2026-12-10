"""Generate the desktop icon formats from the approved SVG master."""

from io import BytesIO
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).with_name("icons")
GUI_ASSETS = ICONS.parents[1] / "src" / "ezqens" / "gui" / "assets"
WINDOWS_SIZES = (16, 24, 32, 48, 64, 128, 256)
MACOS_SIZES = (16, 32, 64, 128, 256, 512, 1024)


def render(renderer: QSvgRenderer, size: int) -> Image.Image:
    canvas = QImage(size, size, QImage.Format.Format_ARGB32)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not canvas.save(buffer, "PNG"):
        raise RuntimeError(f"Could not render the {size}px application icon")
    return Image.open(BytesIO(bytes(buffer.data()))).convert("RGBA")


def main() -> None:
    app = QGuiApplication(["ezQENS icon generator", "-platform", "offscreen"])
    renderer = QSvgRenderer(str(ICONS / "ezqens.svg"))
    if not renderer.isValid():
        raise ValueError("Invalid ezQENS SVG master")
    images = {size: render(renderer, size) for size in set(WINDOWS_SIZES + MACOS_SIZES)}
    images[256].save(
        GUI_ASSETS / "ezqens.ico",
        sizes=[(size, size) for size in WINDOWS_SIZES],
        append_images=[images[size] for size in WINDOWS_SIZES if size != 256],
    )
    images[1024].save(
        ICONS / "ezqens.icns",
        append_images=[images[size] for size in MACOS_SIZES if size != 1024],
    )
    app.quit()


if __name__ == "__main__":
    main()
