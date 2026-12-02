"""Private v1 Project archive codec. Only concrete workflow types are allowed."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable
from dataclasses import fields
from datetime import UTC, datetime
from enum import Enum
from functools import cache
from types import UnionType
from typing import BinaryIO, Union, cast, get_args, get_origin, get_type_hints
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import numpy.typing as npt

import ezqens
from ezqens.batch.core import MultiQFitOutcome, MultiQFitStatus
from ezqens.domain import diagnostics
from ezqens.domain import models as domain
from ezqens.fitting import models as fit
from ezqens.fitting.manual import ManualParameterIntent
from ezqens.preprocessing import edge_padding as padding
from ezqens.preprocessing.fitting_selection import FittingRange, FittingSelection
from ezqens.resolution import preparation as resolution

from . import manual_state, multi_q, project, results
from .manual import ManualFitDraft, ManualGroupSetup
from .masking import AutoMaskState, BoundaryCoordinates
from .persistence import (
    DocumentDataset,
    DocumentFitting,
    DocumentPreservedSource,
    DocumentQMethod,
    ProjectDocument,
)

_FORMAT = "ezqens-project"
_VERSION = 1
_MANIFEST = "manifest.json"
_DOCUMENT = "document.json"
_DTYPES = frozenset(np.dtype(dtype) for dtype in ("<f8", ">f8", "?"))

# Names are archive format tags, not module paths. Loading never imports a
# name from a file and never evaluates serialized code.
_RECORDS: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        ProjectDocument,
        DocumentDataset,
        DocumentFitting,
        DocumentPreservedSource,
        DocumentQMethod,
        AutoMaskState,
        BoundaryCoordinates,
        project.WorkflowProject,
        project.ProjectDataset,
        project.ResolutionAssociation,
        project.CommittedFittingSelection,
        domain.ReducedDataset,
        domain.Spectrum,
        domain.QBins,
        domain.SourceMetadata,
        domain.SourceColumnMetadata,
        diagnostics.ImportDiagnostic,
        domain.FractionalCoverage,
        domain.QRebinSpecification,
        domain.QExclusionInterval,
        FittingRange,
        FittingSelection,
        padding.EdgePaddingDetectionResult,
        padding.SpectrumPaddingResult,
        padding.BoundaryPaddingResult,
        ManualFitDraft,
        ManualGroupSetup,
        ManualParameterIntent,
        manual_state.ManualModelState,
        manual_state.ManualLorentzianState,
        manual_state.ManualCenterGroupState,
        manual_state.ManualParameterTieState,
        multi_q.FittingWorkspaceState,
        multi_q.FittingMethod,
        multi_q.MethodComposition,
        multi_q.MethodParameterState,
        multi_q.MethodRelationships,
        multi_q.MethodRelationshipGroup,
        multi_q.MethodCenterRelation,
        multi_q.MethodTransferOptions,
        multi_q.SavedFittingMethod,
        multi_q.SavedFitResult,
        multi_q.ResultWorkingCopy,
        results.ResultSnapshot,
        results.UnifiedResult,
        results.QResult,
        MultiQFitOutcome,
        fit.StandardModelCandidate,
        fit.FitResult,
        fit.FitContextBinding,
        fit.FitProvenance,
        fit.FitStatistics,
        fit.FitDiagnostics,
        fit.ResidualDiagnostics,
        fit.AlternativeStartResult,
        fit.ModelEvaluation,
        fit.ComponentCurve,
        fit.ParameterEstimate,
        fit.ParameterReference,
        fit.ParameterConfiguration,
        fit.ComponentIdentity,
        fit.SpectralModelDefinition,
        fit.LorentzianComponent,
        fit.CenterGroup,
        fit.ParameterTieGroup,
        fit.ManualFitReadinessDiagnostic,
        resolution.PreparedResolution,
        resolution.PreparedResolutionSpectrum,
        resolution.ResolutionPaddingComparison,
        resolution.ResolutionSupport,
        resolution.ResolutionAcceptance,
        resolution.ResolutionAcceptanceProvenance,
        resolution.ResolutionDiagnostic,
    )
}
_ENUMS: dict[str, type[Enum]] = {
    cls.__name__: cls
    for cls in (
        diagnostics.DiagnosticSeverity,
        domain.SpectrumRole,
        domain.ReducedDataFormat,
        domain.FractionalCoverageOrigin,
        padding.BoundarySide,
        padding.PaddingStatus,
        fit.BackgroundModel,
        fit.ComponentFamily,
        fit.ParameterFamily,
        fit.ManualFitDiagnosticCode,
        multi_q.MethodCenterMode,
        MultiQFitStatus,
        results.ResultOrigin,
        results.NumberingMark,
        resolution.ResolutionSupportSource,
        resolution.ResolutionAcceptanceDecision,
        resolution.ResolutionAcceptanceSource,
        resolution.ResolutionAcceptanceWarning,
    )
}
_PROJECT_IDS = frozenset(("WorkflowProject", "ProjectDataset", "ManualFitDraft"))
_SAMPLE_IDS = frozenset(("UnifiedResult", "ResultWorkingCopy"))

type _Row = dict[str, object]
type _Array = npt.NDArray[np.generic]
type _Check = Callable[[object], bool]


def _compile_check(hint: object) -> _Check:
    if hint is float:
        return lambda value: type(value) in (float, int)
    if isinstance(hint, type) and (
        hint in (str, int, bool, type(None))
        or hint in _RECORDS.values()
        or hint in _ENUMS.values()
    ):
        return lambda value: type(value) is hint
    if hint == npt.NDArray[np.float64]:
        return lambda value: (
            type(value) is np.ndarray
            and value.dtype in _DTYPES
            and value.dtype.kind == "f"
        )
    if hint == npt.NDArray[np.bool_]:
        return lambda value: (
            type(value) is np.ndarray and value.dtype == np.dtype(np.bool_)
        )

    origin, args = get_origin(hint), get_args(hint)
    if origin is UnionType or origin is Union:
        non_null = tuple(arg for arg in args if arg is not type(None))
        if (len(non_null) == 1 and len(args) == 2) or all(
            arg in _RECORDS.values() for arg in non_null
        ):
            members = tuple(_compile_check(arg) for arg in args)
            return lambda value: any(check(value) for check in members)
    if origin is tuple and args:
        if len(args) == 2 and args[1] is Ellipsis:
            item_check = _compile_check(args[0])
            return lambda value: (
                type(value) is tuple and all(item_check(item) for item in value)
            )
        positions = tuple(_compile_check(arg) for arg in args)
        return lambda value: (
            type(value) is tuple
            and len(value) == len(positions)
            and all(check(item) for check, item in zip(positions, value, strict=True))
        )
    if origin is frozenset and args == (int,):
        return lambda value: (
            type(value) is frozenset and all(type(item) is int for item in value)
        )
    raise TypeError(f"Unsupported Project field hint: {hint!r}")


@cache
def _field_checks(record: str) -> dict[str, _Check]:
    cls = _RECORDS[record]
    hints = get_type_hints(cls)
    return {
        field.name: _compile_check(hints[field.name])
        for field in fields(cls)
        if field.init
    }


def _validate_fields(record: str, values: _Row) -> None:
    for name, check in _field_checks(record).items():
        if not check(values[name]):
            raise ValueError(f"Invalid value for Project field {record}.{name}")


def _object(value: object, label: str, *keys: str) -> _Row:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a JSON object")
    if keys and set(value) != set(keys):
        raise ValueError(f"Invalid fields for {label}")
    return cast(_Row, value)


def _items(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Invalid object-table sequence")
    return cast(list[object], value)


def _index(value: object, size: int | None = None) -> int:
    if type(value) is not int or value < 0 or (size is not None and value >= size):
        raise ValueError("Invalid or dangling project reference")
    return value


def _unique_pairs(pairs: list[tuple[str, object]]) -> _Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field in project file")
    return result


def _bad_constant(value: str) -> object:
    raise ValueError(f"Untagged nonfinite JSON value: {value}")


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _read_json(archive: ZipFile, name: str) -> object:
    return cast(
        object,
        json.loads(
            archive.read(name).decode("utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_bad_constant,
        ),
    )


def _array_member(index: int) -> str:
    return f"arrays/{index}.npy"


class _Encoder:
    def __init__(self) -> None:
        self.refs: dict[int, int] = {}
        self.rows: list[_Row] = []
        self.arrays: list[_Array] = []
        self.array_indices: dict[tuple[str, tuple[int, ...], bytes], int] = {}

    def value(self, value: object) -> object:
        if isinstance(value, Enum):
            tag = type(value).__name__
            if _ENUMS.get(tag) is not type(value):
                raise ValueError(f"Unsupported Project enum: {tag}")
            return {"enum": tag, "value": value.value}
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float:
            return (
                value
                if math.isfinite(value)
                else {"float": struct.pack(">d", value).hex()}
            )
        key = id(value)
        if key not in self.refs:
            self.refs[key] = index = len(self.rows)
            self.rows.append({})
            self.rows[index] = self.record(value)
        return {"ref": self.refs[key]}

    def record(self, value: object) -> _Row:
        if isinstance(value, np.ndarray):
            if value.dtype not in _DTYPES:
                raise ValueError(f"Unsupported Project array dtype: {value.dtype}")
            key = (value.dtype.str, value.shape, value.tobytes())
            if key not in self.array_indices:
                self.array_indices[key] = len(self.arrays)
                self.arrays.append(value)
            return {"array": self.array_indices[key]}
        if type(value) is tuple:
            return {"tuple": [self.value(item) for item in value]}
        if type(value) is frozenset:
            # The persisted sets contain scalar Group indices. Serialize scalars
            # before sorting so the order never depends on Python hash order.
            if any(type(item) is not int for item in value):
                raise ValueError("Unsupported Project frozenset member")
            return {"frozenset": sorted(value)}
        cls = type(value)
        name = cls.__name__
        if _RECORDS.get(name) is not cls:
            raise ValueError(f"Unsupported Project object type: {name}")
        values = {field: getattr(value, field) for field in _field_checks(name)}
        _validate_fields(name, values)
        return {
            "type": name,
            "fields": {field: self.value(item) for field, item in values.items()},
        }


def _remap_project_ids(root: object, rows: list[_Row], new_id: str) -> None:
    def referenced(encoded: object) -> _Row:
        ref = _object(encoded, "object reference", "ref")
        return rows[_index(ref["ref"], len(rows))]

    document = referenced(root)
    if document.get("type") != "ProjectDocument":
        raise ValueError("Project file root must be a ProjectDocument")
    project_row = referenced(
        _object(document.get("fields"), "document fields").get("project")
    )
    if project_row.get("type") != "WorkflowProject":
        raise ValueError("Project file requires a WorkflowProject")
    original = _object(project_row.get("fields"), "Project fields").get("project_id")
    if not isinstance(original, str) or not original.strip():
        raise ValueError("Invalid stored Project identity")
    identity_tuples: set[int] = set()
    for row in rows:
        tag = row.get("type")
        if isinstance(tag, str) and tag in _PROJECT_IDS | _SAMPLE_IDS:
            attrs = _object(row.get("fields"), "project-owned object fields")
            if tag in _PROJECT_IDS:
                if attrs.get("project_id") != original:
                    raise ValueError("Object belongs to a different Project")
                attrs["project_id"] = new_id
            else:
                ref = _object(
                    attrs.get("sample_identity"), "Sample identity reference", "ref"
                )
                identity_tuples.add(_index(ref["ref"], len(rows)))
    for index in identity_tuples:
        identity = _items(
            _object(rows[index], "Sample identity tuple", "tuple")["tuple"]
        )
        if (
            len(identity) != 2
            or identity[0] != original
            or not isinstance(identity[1], str)
        ):
            raise ValueError("Invalid stored Project/Sample identity")
        identity[0] = new_id


class _Decoder:
    def __init__(self, rows: list[_Row], archive: ZipFile) -> None:
        self.rows = rows
        self.archive = archive
        self.loading: set[int] = set()
        self.loaded: dict[int, object] = {}
        self.arrays: dict[str, _Array] = {}

    def value(self, value: object) -> object:
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError("Nonfinite Project number must be tagged")
            return value
        tag = _object(value, "encoded value")
        if tag.keys() == {"ref"}:
            index = _index(tag["ref"], len(self.rows))
            if index not in self.loaded:
                if index in self.loading:
                    raise ValueError("Cyclic Project object reference")
                self.loading.add(index)
                self.loaded[index] = self.record(self.rows[index])
                self.loading.remove(index)
            return self.loaded[index]
        if tag.keys() == {"enum", "value"}:
            name, member = tag["enum"], tag["value"]
            if (
                not isinstance(name, str)
                or name not in _ENUMS
                or not isinstance(member, str)
            ):
                raise ValueError("Unknown Project enum")
            return _ENUMS[name](member)
        if tag.keys() == {"float"} and isinstance(bits := tag["float"], str):
            (number,) = struct.unpack(">d", bytes.fromhex(bits))
            if len(bits) == 16 and not math.isfinite(number):
                return cast(float, number)
        raise ValueError("Unknown Project value tag")

    def record(self, row: _Row) -> object:
        if row.keys() == {"tuple"}:
            return tuple(self.value(item) for item in _items(row["tuple"]))
        if row.keys() == {"frozenset"}:
            items = _items(row["frozenset"])
            members = frozenset(items)
            if len(members) != len(items):
                raise ValueError("Invalid Project frozenset")
            return members
        if row.keys() == {"array"}:
            return self.array(_array_member(_index(row["array"])))
        _object(row, "Project record", "type", "fields")
        name = row["type"]
        if not isinstance(name, str) or name not in _RECORDS:
            raise ValueError(f"Unknown Project object type: {name}")
        cls = _RECORDS[name]
        attrs = _object(row["fields"], name)
        if attrs.keys() != _field_checks(name).keys():
            raise ValueError(f"Invalid fields for Project object {name}")
        kwargs = {key: self.value(value) for key, value in attrs.items()}
        _validate_fields(name, kwargs)
        if name == "ResultSnapshot":
            return results._issue_unified_result(
                cast(results.UnifiedResult, kwargs["result"])
            )
        if name == "ResultWorkingCopy":
            return multi_q._issue_working_copy(
                cast(results.ResultSnapshot | None, kwargs["snapshot"]),
                cast(
                    tuple[manual_state.ManualModelState | None, ...],
                    kwargs["draft_states"],
                ),
                cast(tuple[str, str], kwargs["sample_identity"]),
            )
        if name == "SavedFitResult":
            return multi_q._issue_saved_result(
                cast(str, kwargs["name"]),
                cast(results.ResultSnapshot, kwargs["snapshot"]),
                best=cast(bool, kwargs["best"]),
                draft_states=cast(
                    tuple[manual_state.ManualModelState | None, ...],
                    kwargs["draft_states"],
                ),
                modified_copy=cast(
                    multi_q.ResultWorkingCopy | None, kwargs["modified_copy"]
                ),
            )
        # The class is from the concrete allowlist above. Constructor shape and
        # field values are checked at runtime; InitVars aren't supplied.
        return cls(**kwargs)

    def array(self, name: str) -> _Array:
        if name in self.arrays:
            # Equal bytes share a file member, not the identity of distinct arrays.
            array = self.arrays[name].copy()
        else:
            with self.archive.open(name) as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise ValueError(f"Project array {name} is not an NPY file")
                stream.seek(0)
                array = np.load(stream, allow_pickle=False)
                if not isinstance(array, np.ndarray) or array.dtype not in _DTYPES:
                    raise ValueError(f"Disallowed Project array dtype in {name}")
                if stream.read(1):
                    raise ValueError(f"Trailing data in Project array {name}")
            self.arrays[name] = array
        array.setflags(write=False)
        return array


def _member(name: str) -> ZipInfo:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    return info


def _now() -> datetime:
    return datetime.now(UTC)


def write_archive(stream: BinaryIO, document: ProjectDocument) -> None:
    encoder = _Encoder()
    root = encoder.value(document)
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            _member(_MANIFEST),
            _json_text(
                {
                    "format": _FORMAT,
                    "format_version": _VERSION,
                    "app_version": ezqens.__version__,
                    "saved_at": _now().isoformat(),
                }
            ),
        )
        archive.writestr(
            _member(_DOCUMENT), _json_text({"root": root, "objects": encoder.rows})
        )
        for index, array in enumerate(encoder.arrays):
            with archive.open(
                _member(_array_member(index)), "w", force_zip64=True
            ) as member:
                np.save(member, array, allow_pickle=False)


def read_archive(stream: BinaryIO, project_id: str) -> ProjectDocument:
    with ZipFile(stream) as archive:
        names = archive.namelist()
        members = set(names)
        if len(members) != len(names) or not {_MANIFEST, _DOCUMENT} <= members:
            raise ValueError("Missing or duplicate Project archive members")
        manifest = _object(_read_json(archive, _MANIFEST), "Project manifest")
        format_name = manifest.get("format")
        if type(format_name) is not str or format_name != _FORMAT:
            raise ValueError("This file is not an ezQENS project")
        version = manifest.get("format_version")
        if type(version) is not int or version != _VERSION:
            raise ValueError(
                "This project file uses a newer or unknown ezQENS file format "
                f"(version {version!s}) and cannot be opened by this version."
            )
        _object(
            manifest,
            "Project manifest",
            "format",
            "format_version",
            "app_version",
            "saved_at",
        )
        app_version = manifest["app_version"]
        if type(app_version) is not str or not app_version:
            raise ValueError("Project manifest app_version must be a non-empty string")
        saved_at = manifest["saved_at"]
        if type(saved_at) is not str:
            raise ValueError(
                "Project manifest saved_at must be a timezone-aware ISO-8601 string"
            )
        try:
            saved_time = datetime.fromisoformat(saved_at)
        except ValueError as error:
            raise ValueError(
                "Project manifest saved_at must be a timezone-aware ISO-8601 string"
            ) from error
        if saved_time.tzinfo is None:
            raise ValueError(
                "Project manifest saved_at must be a timezone-aware ISO-8601 string"
            )
        table = _object(
            _read_json(archive, _DOCUMENT), "Project object table", "root", "objects"
        )
        rows = [_object(row, "Project object row") for row in _items(table["objects"])]
        _remap_project_ids(table["root"], rows, project_id)
        decoder = _Decoder(rows, archive)
        document = decoder.value(table["root"])
        if not isinstance(document, ProjectDocument):
            raise ValueError("Project file root must be a ProjectDocument")
        if len(decoder.loaded) != len(rows):
            raise ValueError("Unreferenced Project objects")
        if members != {_MANIFEST, _DOCUMENT, *decoder.arrays}:
            raise ValueError("Unexpected or missing Project archive members")
        return document
