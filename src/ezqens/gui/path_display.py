"""Format filesystem paths for display without changing their stored spelling."""

from pathlib import Path
from sys import platform
from typing import Literal

from PySide6.QtCore import QDir


def display_path(
    path: str | Path, *, posix: Literal["full", "home", "name"] = "full"
) -> str:
    if platform == "win32":
        return QDir.toNativeSeparators(str(Path(path).absolute()))
    if posix == "name":
        return Path(path).name
    if posix == "home" and platform in ("darwin", "linux"):
        try:
            relative = Path(path).relative_to(Path.home())
        except (ValueError, RuntimeError):
            pass
        else:
            return "~" if relative == Path() else f"~/{relative.as_posix()}"
    return str(path)


def display_file_error(error: Exception) -> str:
    """Keep the diagnostic text, formatting filenames supplied by filesystem errors."""

    text = str(error)
    if platform != "win32":
        return text
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, OSError):
            for path in (cause.filename, cause.filename2):
                if isinstance(path, str):
                    text = text.replace(repr(path), f"“{display_path(path)}”")
        cause = cause.__cause__
    return text
