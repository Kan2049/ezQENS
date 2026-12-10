"""Generate the desktop icon formats from the approved SVG master."""

import subprocess
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QRect, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).with_name("icons")
GUI_ASSETS = ICONS.parents[1] / "src" / "ezqens" / "gui" / "assets"
WINDOWS_SIZES = (16, 24, 32, 48, 64, 128, 256)
WINDOWS_VIEW_BOX = QRect(96, 96, 832, 832)  # Four units outside the outline.
MACOS_SIZES = (16, 32, 128, 256, 512)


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


def save_macos_icon(renderer: QSvgRenderer) -> None:
    with TemporaryDirectory(prefix="ezqens-icons-") as directory:
        iconset = Path(directory) / "ezqens.iconset"
        iconset.mkdir()
        images = {
            pixels: render(renderer, pixels)
            for pixels in {size * scale for size in MACOS_SIZES for scale in (1, 2)}
        }
        for size in MACOS_SIZES:
            images[size].save(iconset / f"icon_{size}x{size}.png")
            images[2 * size].save(iconset / f"icon_{size}x{size}@2x.png")
        subprocess.run(
            [
                "/usr/bin/iconutil",
                "-c",
                "icns",
                "-o",
                str(ICONS / "ezqens.icns"),
                str(iconset),
            ],
            check=True,
        )


def main(*, windows_only: bool = False) -> None:
    app = QGuiApplication(["ezQENS icon generator", "-platform", "offscreen"])
    renderer = QSvgRenderer(str(ICONS / "ezqens.svg"))
    if not renderer.isValid():
        raise ValueError("Invalid ezQENS SVG master")
    if not windows_only:
        save_macos_icon(renderer)

    renderer.setViewBox(WINDOWS_VIEW_BOX)
    images = {size: render(renderer, size) for size in WINDOWS_SIZES}
    images[256].save(
        GUI_ASSETS / "ezqens.ico",
        sizes=[(size, size) for size in WINDOWS_SIZES],
        append_images=[images[size] for size in WINDOWS_SIZES if size != 256],
    )
    app.quit()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--windows-only", action="store_true")
    main(windows_only=parser.parse_args().windows_only)
