"""Generate wheel notices offline from the current installed runtime environment."""

from __future__ import annotations

import argparse
import platform
from collections import deque
from importlib.metadata import Distribution, distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
QT_WHEELS = {"pyside6", "pyside6-essentials", "pyside6-addons", "shiboken6"}
QT_TEXTS = ("GPL-2.0-only", "GPL-3.0-only", "LGPL-3.0-only")
ASSET_LICENSES = (
    ("Lucide icons (ISC and Feather MIT)", "icons/LICENSE-LUCIDE"),
    ("Inter fonts (SIL Open Font License)", "fonts/OFL.txt"),
)

QT_NOTICE = """Qt and Qt for Python
--------------------
ezQENS uses the LGPLv3 option for its use of Qt and Qt for Python (PySide6 and
Shiboken). The ezQENS imports are QtCore, QtGui, QtWidgets and QtSvg; no GPL-only
Qt add-on is required. The umbrella PySide6 distribution installs Addons;
installation alone does not establish that all Addons may be redistributed
under LGPLv3. Audit the actual frozen payload, including any Qt plugins and
their dependencies, before distribution. Do not copy the whole Qt installation
into a release bundle on the assumption that only the used modules are present.

For redistribution under LGPLv3, give recipients prominent notice of use and
include LGPLv3 and GPLv3 texts. Provide the complete corresponding library
sources for the exact shipped builds, including modifications and applicable
build/installation material, using a method permitted by the license; keep
that source or offer under the distributor's control. Allow recipients to
replace/relink the libraries with compatible modified versions, and do not
restrict modification of the LGPL portions or reverse engineering to debug
such modifications. Supply installation information if required by the license.
These notices do not by themselves provide source or a relinking mechanism.

Upstream licensing and bundled-component attributions:
  https://doc.qt.io/qt-6/licensing.html
  https://doc.qt.io/qt-6/licenses-used-in-qt.html
  https://doc.qt.io/qtforpython-6/licenses.html
  https://www.qt.io/development/open-source-lgpl-obligations

The GNU license texts below are verbatim from qt/qtbase v6.11.2, LICENSES/.
PySide6/Shiboken wheels may omit standalone license files. The GNU texts here
supplement their metadata; inspect the matching Qt and Qt for Python source
attributions for the exact modules/plugins retained in a release.
"""


def runtime_closure() -> dict[str, Distribution]:
    """Follow installed Requires-Dist markers, including any requested extras."""
    project = distribution("ezqens")
    pending = deque([(project, "")])
    visited: set[tuple[str, str]] = set()
    runtime: dict[str, Distribution] = {}
    while pending:
        wheel, extra = pending.popleft()
        name = canonicalize_name(wheel.name)
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        if name != "ezqens":
            runtime[name] = wheel
        for raw in wheel.requires or ():
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate(
                {"extra": extra}
            ):
                dependency = distribution(requirement.name)
                pending.extend((dependency, item) for item in ("", *requirement.extras))
    return runtime


def notice_text() -> str:
    lines = [
        "ezQENS third-party notices",
        f"Installed runtime wheel inventory: {platform.system()} {platform.machine()}",
        "Regenerate in the locked runtime environment on each build platform.",
        "Dependency notices are copied from installed wheel records; some wheels",
        "also list terms for optional components not present on this platform.",
        "",
        "Bundled ezQENS assets:",
    ]
    assets = ROOT / "src" / "ezqens" / "gui" / "assets"
    for label, relative_path in ASSET_LICENSES:
        license_text = (assets / relative_path).read_text(encoding="utf-8")
        lines += ["", f"--- {label} ---", license_text.rstrip("\n")]
    lines += ["", QT_NOTICE.rstrip()]
    for label in QT_TEXTS:
        path = ROOT / "scripts" / "license_texts" / f"{label}.txt"
        lines += [
            "",
            f"--- Qt / {label} ---",
            path.read_text(encoding="utf-8").rstrip(),
        ]
    for name, wheel in sorted(runtime_closure().items()):
        lines += ["", f"=== {wheel.name} {wheel.version} ==="]
        seen: set[str] = set()
        files = sorted(wheel.files or (), key=str)
        for entry in files:
            if not entry.name.casefold().startswith(
                ("license", "licence", "copying", "notice", "copyright", "ofl")
            ):
                continue
            raw = Path(entry.locate()).read_text(encoding="utf-8")
            text = "\n".join(line.rstrip() for line in raw.splitlines()).rstrip()
            if text not in seen:
                seen.add(text)
                lines += ["", f"--- {entry.as_posix()} ---", text]
        if not seen:
            if name not in QT_WHEELS:
                raise ValueError(f"{wheel.name}: installed wheel has no license text")
            lines.append("See Qt / Qt for Python notice and GNU license texts above.")
        bundled = []
        for entry in files:
            is_shared_library = entry.suffix.lower() in {".dll", ".dylib", ".so"}
            is_shared_library |= ".so." in entry.name
            framework_binary = f"{entry.name}.framework" in entry.parts[:-1]
            wheel_lib = any(part.endswith((".libs", ".dylibs")) for part in entry.parts)
            if (is_shared_library and (wheel_lib or name in QT_WHEELS)) or (
                framework_binary and name in QT_WHEELS
            ):
                bundled.append(entry.as_posix())
        if bundled:
            lines += ["", "Bundled shared libraries in this wheel:"] + bundled
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination text file")
    args = parser.parse_args()
    args.output.write_text(notice_text(), encoding="utf-8", newline="\n")
