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
exe_options = {}

if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    version_parts = __version__.split(".")
    if len(version_parts) > 4 or any(
        not (part.isascii() and part.isdecimal()) for part in version_parts
    ):
        raise SystemExit(
            f"Windows packaging requires a numeric version with at most four fields: "
            f"{__version__!r}"
        )
    version_fields = tuple(int(part) for part in version_parts)
    if any(field > 65535 for field in version_fields):
        raise SystemExit(f"Windows version fields must be 0–65535: {__version__!r}")
    version_fields += (0,) * (4 - len(version_fields))
    version_text = ".".join(map(str, version_fields))
    exe_options = {
        "icon": str(icons / "ezqens.ico"),
        "version": VSVersionInfo(
            ffi=FixedFileInfo(filevers=version_fields, prodvers=version_fields),
            kids=[
                StringFileInfo(
                    [
                        StringTable(
                            "040904B0",
                            [
                                StringStruct("FileDescription", app_name),
                                StringStruct("FileVersion", version_text),
                                StringStruct("OriginalFilename", f"{app_name}.exe"),
                                StringStruct("ProductName", app_name),
                                StringStruct("ProductVersion", version_text),
                            ],
                        )
                    ]
                ),
                VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
            ],
        ),
    }
    qt_dlls = {f"Qt6{module[2:]}.dll" for module in qt_modules}
    qt_plugins = {
        "platforms/qwindows.dll",
        "styles/qmodernwindowsstyle.dll",
        "imageformats/qico.dll",
        "imageformats/qsvg.dll",
        "iconengines/qsvgicon.dll",
    }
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
    raise SystemExit("This spec builds the Windows and macOS applications")


def keep_qt_file(destination):
    if sys.platform == "win32":
        path = PurePosixPath(destination.replace("\\", "/"))
        parts = path.parts
        if parts[:2] == ("PySide6", "plugins"):
            return "/".join(parts[2:]) in qt_plugins
        if path.name.startswith("Qt6") and path.suffix == ".dll":
            return path.name in qt_dlls
        # Qt6Core uses Windows ICU. An unrelated ICU on PATH can shadow it.
        dll = path.name.lower()
        if dll in {"icu.dll", "icuin.dll", "icuuc.dll"} or (
            dll.startswith("icudt") and dll.endswith(".dll")
        ):
            return False
        return True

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
    **exe_options,
)
distribution = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    upx=False,
    name=app_name,
)
if sys.platform == "darwin":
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
