"""Selection and file-destination UI for the workflow's one-file exports."""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from matplotlib import rc_context
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.spines import Spine
from matplotlib.text import Text
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from ezqens.gui.dialogs import (
    busy_feedback,
    choose_save_path,
    confirm_dialog,
    filename_suffix,
    show_message_dialog,
)
from ezqens.gui.path_display import display_file_error, display_path
from ezqens.gui.scientific_canvas import (
    SCIENTIFIC_BACKGROUND,
    SCIENTIFIC_MEASURED_COLOR,
    SCIENTIFIC_UNCERTAINTY_COLOR,
)
from ezqens.gui.workspace import (
    DatasetState,
    ProjectState,
    result_coverage,
    saved_result_label,
)
from ezqens.workflow import ResultWorkingCopy, SavedFitResult

type ResultItem = SavedFitResult | ResultWorkingCopy

_LAST_DIRECTORY = "export/last_directory"
_FILE_FILTER = "Tab-separated data (*.dat)"
_FIGURE_FORMATS = {
    "PNG image (*.png)": "png",
    "PDF document (*.pdf)": "pdf",
    "SVG image (*.svg)": "svg",
}
_LOCKED_FILE_HINT = (
    "\nThe file may be open in another program (for example Excel or Origin). "
    "Close it and try again."
)


@dataclass(frozen=True, eq=False)
class ExportTarget:
    project: ProjectState
    dataset: DatasetState
    item: ResultItem | None = None


@dataclass(frozen=True)
class ExportFile:
    target: ExportTarget
    parameters: bool

    @property
    def name(self) -> str:
        dataset = export_filename_part(self.target.dataset.name)
        item = self.target.item
        if item is None:
            return f"{dataset}_data.dat"
        assert isinstance(item, SavedFitResult)
        suffix = "parameters" if self.parameters else "fit"
        return f"{dataset}_{export_filename_part(item.name)}_{suffix}.dat"


def export_filename_part(name: str) -> str:
    return (
        "".join(
            "_" if char in '/\\:*?"<>|' or unicodedata.category(char) == "Cc" else char
            for char in name.replace("δ", "delta")
        ).rstrip(". ")
        or "_"
    )


def plan_files(
    targets: tuple[ExportTarget, ...], *, data: bool, parameters: bool
) -> tuple[ExportFile, ...]:
    return tuple(
        ExportFile(target, parameter_file)
        for target in targets
        for parameter_file in (False, True)
        if (parameters and target.item is not None if parameter_file else data)
    )


class ExportDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        targets: tuple[ExportTarget, ...],
        checked: tuple[ExportTarget, ...],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setModal(True)
        self.resize(560, 460)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(("Workspace", "Role / Coverage"))
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        projects: dict[ProjectState, QTreeWidgetItem] = {}
        datasets: dict[DatasetState, QTreeWidgetItem] = {}
        self.rows: list[tuple[ExportTarget, QTreeWidgetItem]] = []
        for target in targets:
            project, dataset, item = target.project, target.dataset, target.item
            if project not in projects:
                root = _checkable_row(project.name, branch=True)
                self.tree.addTopLevelItem(root)
                projects[project] = root
            if dataset not in datasets:
                branch = _checkable_row(
                    dataset.name,
                    dataset.dataset.role.value.title(),
                    branch=item is not None,
                )
                projects[project].addChild(branch)
                datasets[dataset] = branch
            row = datasets[dataset]
            if item is not None:
                snapshot = (
                    item.working_copy.snapshot
                    if isinstance(item, SavedFitResult)
                    else item.snapshot
                )
                assert snapshot is not None
                fitted, counted = result_coverage(snapshot)
                child = _checkable_row(
                    saved_result_label(item)
                    if isinstance(item, SavedFitResult)
                    else "Untitled *",
                    f"{fitted}/{counted} Q",
                )
                if isinstance(item, SavedFitResult) and item.best:
                    child.setToolTip(0, "Best")
                if isinstance(item, ResultWorkingCopy):
                    font = child.font(0)
                    font.setItalic(True)
                    child.setFont(0, font)
                row.addChild(child)
                row = child
            self.rows.append((target, row))
        for target, row in self.rows:
            if target in checked:
                row.setCheckState(0, Qt.CheckState.Checked)
        self.tree.expandAll()

        self.data_checkbox = QCheckBox("Data")
        self.parameters_checkbox = QCheckBox("Parameters")
        self.parameters_checkbox.setToolTip("Available for Result rows only")
        self.data_checkbox.setChecked(True)
        self.parameters_checkbox.setChecked(True)
        self.file_count_label = QLabel()
        self.export_button = QPushButton("Export…")
        self.export_button.setDefault(True)
        self.export_button.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        options = QHBoxLayout()
        options.addWidget(self.data_checkbox)
        options.addWidget(self.parameters_checkbox)
        options.addStretch()
        options.addWidget(self.file_count_label)
        commands = QHBoxLayout()
        commands.addStretch()
        commands.addWidget(cancel)
        commands.addWidget(self.export_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree)
        layout.addLayout(options)
        layout.addLayout(commands)
        self.tree.itemChanged.connect(self._update_count)
        self.data_checkbox.toggled.connect(self._update_count)
        self.parameters_checkbox.toggled.connect(self._update_count)
        self._update_count()

    @property
    def selected_targets(self) -> tuple[ExportTarget, ...]:
        return tuple(
            target
            for target, row in self.rows
            if row.checkState(0) == Qt.CheckState.Checked
        )

    def _update_count(self) -> None:
        count = len(
            plan_files(
                self.selected_targets,
                data=self.data_checkbox.isChecked(),
                parameters=self.parameters_checkbox.isChecked(),
            )
        )
        self.file_count_label.setText(f"{count} {'file' if count == 1 else 'files'}")
        self.export_button.setEnabled(count > 0)


def _checkable_row(
    name: str, detail: str = "", *, branch: bool = False
) -> QTreeWidgetItem:
    row = QTreeWidgetItem([name, detail])
    if branch:
        row.setFlags(row.flags() | Qt.ItemFlag.ItemIsAutoTristate)
    row.setCheckState(0, Qt.CheckState.Unchecked)
    return row


def confirm_measured_only(
    parent: QWidget, samples: tuple[tuple[str, bool], ...]
) -> bool:
    if not samples:
        return True
    if len(samples) == 1:
        name, has_resolution = samples[0]
        resolution = "" if has_resolution else " and no Resolution applied"
        message = (
            f"{name} has no fit Result{resolution}. Only the measured data "
            "(E, I, dI) for all Q will be exported."
        )
    else:
        lines = [
            name if has_resolution else f"{name} (no Resolution applied)"
            for name, has_resolution in samples
        ]
        message = (
            "These Samples have no fit Result. Only their measured data "
            "(E, I, dI) for all Q will be exported:\n" + "\n".join(lines)
        )
    return confirm_dialog(parent, "Export Measured Data Only", message)


def _is_available_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _default_directory(source: Path | None, settings: QSettings) -> Path:
    remembered = settings.value(_LAST_DIRECTORY, "", type=str)
    remembered_dir = (
        Path(remembered) if isinstance(remembered, str) and remembered else None
    )
    source_dir = source.absolute().parent if source is not None else None
    return (
        next(
            (
                path
                for path in (remembered_dir, source_dir)
                if path is not None and _is_available_directory(path)
            ),
            None,
        )
        or Path.home()
    )


def choose_destinations(
    parent: QWidget, files: tuple[ExportFile, ...], settings: QSettings
) -> tuple[Path, ...] | None:
    default = _default_directory(files[0].target.dataset.source_path, settings)
    paths: tuple[Path, ...]
    if len(files) == 1:
        path = choose_save_path(
            parent, "Export", files[0].name, {_FILE_FILTER: "dat"}, directory=default
        )
        if path is None:
            return None
        paths = (path,)
    else:
        chosen = QFileDialog.getExistingDirectory(parent, "Export", str(default))
        if not chosen:
            return None
        paths = _batch_paths(Path(chosen), files)
        existing = tuple(path for path in paths if os.path.lexists(path))
        if existing and not _confirm_replace(parent, existing):
            return None
    settings.setValue(_LAST_DIRECTORY, str(paths[0].parent))
    return paths


def save_figure(
    parent: QWidget,
    figure: Figure,
    name: str,
    source: Path | None,
    settings: QSettings,
    *,
    view_is_current: Callable[[], bool],
    fallback_parent: QWidget,
    overview_chrome: Callable[[], tuple[str, str]] | None = None,
) -> None:
    def dialog_parent() -> QWidget:
        return parent if isValid(parent) and parent.isVisible() else fallback_parent

    def check_view() -> bool:
        if view_is_current():
            return True
        show_message_dialog(
            dialog_parent(),
            "Save Figure",
            "The displayed figure changed while choosing a file. "
            "The figure was not saved.",
        )
        return False

    path = choose_save_path(
        parent,
        "Save Figure",
        f"{name}.png",
        _FIGURE_FORMATS,
        directory=_default_directory(source, settings),
        before_replace=check_view,
    )
    if path is None:
        if not isValid(parent):
            check_view()
        return
    if not check_view():
        return
    temporary = path.with_name(f".ezqens-figure-{uuid4().hex}")
    try:
        with busy_feedback(dialog_parent(), "Saving Figure…"):
            # Exclusive create with the ordinary process umask, like data export.
            stream = temporary.open("xb")
            installed = False
            try:
                with stream, rc_context({"savefig.bbox": None}), ExitStack() as restore:
                    # Export the current geometry, not a new layout at the output DPI.
                    restore.callback(
                        figure.set_layout_engine, figure.get_layout_engine()
                    )
                    figure.set_layout_engine("none")
                    if overview_chrome is not None:
                        _prepare_white_overview(figure, overview_chrome(), restore)
                    figure.savefig(
                        stream,
                        format=filename_suffix(path),
                        dpi=300,
                        facecolor=SCIENTIFIC_BACKGROUND,
                        transparent=False,
                    )
                os.replace(temporary, path)
                installed = True
            finally:
                if not installed:
                    temporary.unlink(missing_ok=True)
    except Exception as error:
        message = (
            "The figure was not saved. Any existing file at this location is "
            f"unchanged.\n{display_file_error(error)}"
        )
        if isinstance(error, PermissionError):
            message += _LOCKED_FILE_HINT
        show_message_dialog(dialog_parent(), "Save Figure Failed", message)
    else:
        settings.setValue(_LAST_DIRECTORY, str(path.parent))


def _prepare_white_overview(
    figure: Figure, chrome: tuple[str, str], restore: ExitStack
) -> None:
    """Keep overview labels readable on white without changing live styling."""
    text_color, border_color = map(to_rgba, chrome)
    for axes in figure.axes:
        restore.callback(axes.set_facecolor, axes.get_facecolor())
        axes.set_facecolor(SCIENTIFIC_BACKGROUND)
    for text in figure.findobj(Text):
        color = text.get_color()
        if to_rgba(color) == text_color:
            restore.callback(text.set_color, color)
            text.set_color(SCIENTIFIC_MEASURED_COLOR)
    for spine in figure.findobj(Spine):
        color = spine.get_edgecolor()
        if color == border_color:
            restore.callback(spine.set_edgecolor, color)
            spine.set_edgecolor(SCIENTIFIC_UNCERTAINTY_COLOR)
    for line in figure.findobj(Line2D):
        color = line.get_color()
        if to_rgba(color) == border_color:
            restore.callback(line.set_color, color)
            line.set_color(SCIENTIFIC_UNCERTAINTY_COLOR)


def _filename_key(name: str) -> str:
    """Compare names canonically without changing the spelling on disk."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _batch_paths(folder: Path, files: tuple[ExportFile, ...]) -> tuple[Path, ...]:
    used: set[str] = set()
    paths: list[Path] = []
    for file in files:
        name = file.name
        stem = name.removesuffix(".dat")
        suffix = 2
        key = _filename_key(name)
        while key in used:
            name = f"{stem}_{suffix}.dat"
            suffix += 1
            key = _filename_key(name)
        used.add(key)
        paths.append(folder / name)
    return tuple(paths)


def _confirm_replace(parent: QWidget, paths: tuple[Path, ...]) -> bool:
    return confirm_dialog(
        parent,
        "Replace Export Files",
        "Replace these existing files?\n"
        + "\n".join(display_path(path, posix="name") for path in paths),
        accept_text="Replace",
        destructive=True,
    )


def write_exports(
    parent: QWidget,
    files: tuple[ExportFile, ...],
    paths: tuple[Path, ...],
    write: Callable[[ExportFile, Path], None],
) -> None:
    failures: list[tuple[Path, OSError]] = []
    with busy_feedback(parent, "Exporting…"):
        for file, path in zip(files, paths, strict=True):
            try:
                write(file, path)
            except OSError as error:
                failures.append((path, error))
    if not failures:
        return
    if len(files) == 1:
        message = (
            "The file was not written. Any existing file at this location is "
            f"unchanged.\n{display_file_error(failures[0][1])}"
        )
    else:
        message = (
            f"{len(failures)} of {len(files)} files were not written. Any existing "
            "files at those locations are unchanged.\n"
            + "\n".join(
                f"{display_path(path, posix='name')} — {display_file_error(error)}"
                for path, error in failures
            )
        )
    if any(isinstance(error, PermissionError) for _, error in failures):
        message += _LOCKED_FILE_HINT
    show_message_dialog(parent, "Export Failed", message)
