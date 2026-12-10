"""Build the windowed, one-directory ezQENS distribution."""

import sys
from pathlib import Path, PurePosixPath

from PySide6 import __all__ as pyside_modules

from ezqens import __version__

packaging_dir = Path(SPECPATH)
gui_assets = packaging_dir.parent / "src" / "ezqens" / "gui" / "assets"
icons = packaging_dir / "icons"
app_name = "ezQENS"
qt_modules = {"QtCore", "QtGui", "QtWidgets", "QtSvg"}

if sys.platform == "win32":
    # cW: implement the Windows onedir build and native metadata here.
    raise SystemExit("The ezQENS Windows spec is reserved for the Windows packaging round")
elif sys.platform == "darwin":
    bundle_id = "io.github.kan2049.ezqens"
    document_type = f"{bundle_id}.project"
    # The locked macOS QtGui binary links to QtDBus; its PySide binding is excluded.
    qt_frameworks = qt_modules | {"QtDBus"}
    qt_plugins = {
        "platforms/libqcocoa.dylib",
        "styles/libqmacstyle.dylib",
        "imageformats/libqico.dylib",
        "imageformats/libqsvg.dylib",
        "iconengines/libqsvgicon.dylib",
    }
else:
    raise SystemExit("This spec currently builds the macOS application")


def keep_qt_file(destination):
    parts = PurePosixPath(destination).parts
    if len(parts) == 1 and parts[0].startswith("Qt"):
        return parts[0] in qt_frameworks
    if parts[:3] == ("PySide6", "Qt", "plugins"):
        return "/".join(parts[3:]) in qt_plugins
    for part in parts:
        if part.startswith("Qt") and part.endswith(".framework"):
            return part.removesuffix(".framework") in qt_frameworks
    return True


analysis = Analysis(
    [str(packaging_dir / "launcher.py")],
    datas=[
        (str(gui_assets), "ezqens/gui/assets"),
        (str(icons / "ezqens.ico"), "ezqens/gui/assets"),
    ],
    excludes=[
        "tkinter",
        "_tkinter",
        *(f"PySide6.{name}" for name in sorted(set(pyside_modules) - qt_modules)),
    ],
    hooksconfig={"matplotlib": {"backends": ["QtAgg"]}},
)
analysis.binaries = [entry for entry in analysis.binaries if keep_qt_file(entry[0])]
analysis.datas = [entry for entry in analysis.datas if keep_qt_file(entry[0])]
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    exclude_binaries=True,
    name=app_name,
    console=False,
    upx=False,
)
distribution = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    upx=False,
    name=app_name,
)
app = BUNDLE(
    distribution,
    name=f"{app_name}.app",
    icon=str(icons / "ezqens.icns"),
    bundle_identifier=bundle_id,
    version=__version__,
    info_plist={
        "CFBundleVersion": __version__,
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "ezQENS Project",
                "CFBundleTypeRole": "Editor",
                "CFBundleTypeIconFile": "ezqens.icns",
                "LSItemContentTypes": [document_type],
                "LSHandlerRank": "Owner",
            },
        ],
        "UTExportedTypeDeclarations": [
            {
                "UTTypeIdentifier": document_type,
                "UTTypeDescription": "ezQENS Project",
                "UTTypeConformsTo": ["public.data", "public.content"],
                "UTTypeTagSpecification": {"public.filename-extension": ["ezqens"]},
            },
        ],
    },
)
