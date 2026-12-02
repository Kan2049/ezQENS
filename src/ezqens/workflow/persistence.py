"""Self-contained project documents, independent of the desktop GUI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from ezqens.domain import QBins, ReducedDataset, SpectrumRole

from .manual import ManualFitDraft
from .masking import AutoMaskState
from .multi_q import FittingWorkspaceState, active_manual_draft
from .project import WorkflowProject

PROJECT_SUFFIX = ".ezqens"


class ProjectFileError(ValueError):
    """The project file could not be opened as an ezQENS document."""


def _validate_text(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


@dataclass(frozen=True, slots=True)
class DocumentDataset:
    dataset_id: str
    name: str
    source_order: int
    source_path: str | None
    auto_mask: AutoMaskState | None

    def __post_init__(self) -> None:
        _validate_text(self.dataset_id, "Dataset id")
        _validate_text(self.name, "Dataset name")
        if type(self.source_order) is not int or self.source_order < 0:
            raise ValueError("Dataset source order must be a nonnegative integer")
        if self.source_path is not None and not isinstance(self.source_path, str):
            raise ValueError("Dataset source path must be a string or None")
        if self.auto_mask is not None and not isinstance(self.auto_mask, AutoMaskState):
            raise ValueError("Dataset AutoMask must be an AutoMaskState or None")


@dataclass(frozen=True, slots=True)
class DocumentQMethod:
    name: str
    q_bins: QBins

    def __post_init__(self) -> None:
        _validate_text(self.name, "Q Method name")
        if not isinstance(self.q_bins, QBins):
            raise ValueError("Q Method requires QBins")


@dataclass(frozen=True, slots=True)
class DocumentFitting:
    dataset_id: str
    draft: ManualFitDraft
    workspace: FittingWorkspaceState
    editing_retired: bool = False

    def __post_init__(self) -> None:
        _validate_text(self.dataset_id, "Fitting Dataset id")
        if not isinstance(self.draft, ManualFitDraft):
            raise ValueError("Fitting requires a ManualFitDraft")
        if not isinstance(self.workspace, FittingWorkspaceState):
            raise ValueError("Fitting requires a FittingWorkspaceState")
        if not isinstance(self.editing_retired, bool):
            raise ValueError("Fitting editing_retired must be boolean")
        if self.draft.sample_id != self.dataset_id:
            raise ValueError("Fitting draft belongs to a different Dataset")
        if active_manual_draft(self.workspace, self.draft) is not self.draft:
            raise ValueError("Fitting draft does not match the active workspace item")


@dataclass(frozen=True, slots=True)
class DocumentPreservedSource:
    dataset_id: str
    dataset: ReducedDataset

    def __post_init__(self) -> None:
        _validate_text(self.dataset_id, "Preserved-source Dataset id")
        if not isinstance(self.dataset, ReducedDataset):
            raise ValueError("Preserved source requires a ReducedDataset")


@dataclass(frozen=True, slots=True)
class ProjectDocument:
    """A Project and its durable application state, in sidebar order."""

    name: str
    project: WorkflowProject
    datasets: tuple[DocumentDataset, ...]
    q_methods: tuple[DocumentQMethod, ...] = ()
    fittings: tuple[DocumentFitting, ...] = ()
    preserved_sources: tuple[DocumentPreservedSource, ...] = ()

    def __post_init__(self) -> None:
        _validate_text(self.name, "Project document name")
        if not isinstance(self.project, WorkflowProject):
            raise ValueError("Project document requires a WorkflowProject")
        for field, cls in (
            ("datasets", DocumentDataset),
            ("q_methods", DocumentQMethod),
            ("fittings", DocumentFitting),
            ("preserved_sources", DocumentPreservedSource),
        ):
            items = tuple(getattr(self, field))
            if any(not isinstance(item, cls) for item in items):
                raise ValueError(f"Invalid record in Project document {field}")
            object.__setattr__(self, field, items)
        project_datasets = {
            entry.dataset_id: entry.dataset for entry in self.project.datasets
        }
        ids = tuple(entry.dataset_id for entry in self.datasets)
        if len(set(ids)) != len(ids) or set(ids) != project_datasets.keys():
            raise ValueError("Document Datasets must cover the Project Datasets once")
        for records, label in (
            (self.fittings, "Fittings"),
            (self.preserved_sources, "Preserved sources"),
        ):
            owners = tuple(entry.dataset_id for entry in records)
            if (
                len(set(owners)) != len(owners)
                or not set(owners) <= project_datasets.keys()
            ):
                raise ValueError(f"{label} must have unique Project Dataset ids")
        for fitting in self.fittings:
            dataset = project_datasets[fitting.dataset_id]
            if fitting.draft.project_id != self.project.project_id:
                raise ValueError("Fitting draft belongs to another Project")
            if not fitting.editing_retired and (
                dataset.role is not SpectrumRole.SAMPLE
                or len(fitting.draft.setups) != len(dataset.spectra)
            ):
                raise ValueError(
                    "Editable fitting requires a current Sample and "
                    "matching Group count"
                )


def save_project(path: Path | str, document: ProjectDocument) -> Path:
    """Atomically save one complete Project, exactly at the given path."""

    from ._project_codec import write_archive

    if not isinstance(document, ProjectDocument):
        raise ValueError("Saving requires a ProjectDocument")
    destination = Path(path)
    temporary = destination.with_name(f".ezqens-project-{uuid4().hex}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as stream:
                write_archive(stream, document)
        finally:
            os.close(descriptor)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def open_project(path: Path | str) -> ProjectDocument:
    """Read one complete Project, with a new identity for this Open."""

    from ._project_codec import read_archive

    try:
        with Path(path).open("rb") as stream:
            return read_archive(stream, f"project-{uuid4().hex}")
    except Exception as error:
        raise ProjectFileError(f"Could not open ezQENS project: {error}") from error
