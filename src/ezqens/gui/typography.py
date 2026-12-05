"""Font configuration for desktop widgets and scientific figures."""

from pathlib import Path

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties, findfont, fontManager
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

_FONT_DIRECTORY = Path(__file__).with_name("assets") / "fonts"
_INTER_STYLES = ("Regular", "Medium", "SemiBold", "Bold")
_PLOT_FAMILIES = ("Arial", "Helvetica", "DejaVu Sans")
_CJK_FAMILIES = (
    "PingFang SC",
    "Hiragino Sans",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Source Han Sans SC",
    "Arial Unicode MS",
)


def configure_typography(application: QApplication) -> None:
    """Apply the desktop font defaults once, at application startup."""

    if application.property("ezqensTypographyConfigured"):
        return
    for style in _INTER_STYLES:
        path = _FONT_DIRECTORY / f"Inter-{style}.ttf"
        if QFontDatabase.addApplicationFont(str(path)) < 0:
            raise RuntimeError(f"Could not register the bundled font {path.name}")
    font = QFont(application.font())
    font.setFamily("Inter")
    application.setFont(font)
    plot_font = findfont(FontProperties(family=list(_PLOT_FAMILIES)))
    plot_family = FontProperties(fname=plot_font).get_name()
    installed = {font.name for font in fontManager.ttflist}
    plot_families = [
        *_PLOT_FAMILIES,
        *(name for name in _CJK_FAMILIES if name in installed),
    ]
    rcParams.update(
        {
            "font.family": plot_families,
            "font.sans-serif": plot_families,
            "mathtext.fontset": "custom",
            "mathtext.rm": plot_family,
            "mathtext.it": f"{plot_family}:italic",
            "mathtext.bf": f"{plot_family}:bold",
            "mathtext.bfit": f"{plot_family}:bold:italic",
            "mathtext.cal": plot_family,
            "mathtext.sf": plot_family,
            "mathtext.tt": plot_family,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    application.setProperty("ezqensTypographyConfigured", True)
