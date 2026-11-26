"""Tab-separated v1.0 exports of current inputs and retained Result evidence."""

from __future__ import annotations

import csv
import math
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from uuid import uuid4

import numpy as np

from ezqens import __version__
from ezqens.derived import DerivedQENSPoint, DerivedValueStatus
from ezqens.domain import DiagnosticSeverity, ReducedDataset, SpectrumRole
from ezqens.fitting import (
    BackgroundModel,
    ComponentFamily,
    FitResult,
    ParameterEstimate,
    ParameterFamily,
    ParameterMetadata,
    manual_parameter_metadata,
)
from ezqens.resolution import (
    ResolutionPreparationError,
    validate_exact_q_association,
)

from .multi_q import (
    FittingWorkspaceState,
    ResultDisplayStatus,
    ResultWorkingCopy,
    SavedFitResult,
    _result_q_display_status,
    derive_result_in_context,
)
from .project import (
    ManualFitContext,
    ManualFitContextResolution,
    ProjectDataset,
    WorkflowProject,
    _selection_for,
    applied_resolution,
    project_dataset,
    resolve_manual_fit_contexts,
)
from .results import QResult

type ResultItem = SavedFitResult | ResultWorkingCopy
type Cell = float | int | str | None

# Match the Q list's display words, without importing the desktop package.
_STATUS = {
    ResultDisplayStatus.FITTED_CURRENT: "Success",
    ResultDisplayStatus.NEEDS_FIT: "Needs fit",
    ResultDisplayStatus.NOT_FITTED: "Not fitted",
    ResultDisplayStatus.FAILED: "Failed",
    ResultDisplayStatus.BLOCKED: "Blocked",
    ResultDisplayStatus.EXCLUDED: "Excluded",
}
_UNFITTED_NOTE = {
    ResultDisplayStatus.NEEDS_FIT: "Parameters have not been fitted",
    ResultDisplayStatus.NOT_FITTED: "No fitted evidence",
    ResultDisplayStatus.FAILED: "Fit failed",
    ResultDisplayStatus.BLOCKED: "Fit blocked",
    ResultDisplayStatus.EXCLUDED: "Excluded from fit",
}
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _text(value: str) -> str:
    return _CONTROL_CHARACTERS.sub(" ", value)


def _cell(value: Cell) -> str:
    if value is None or isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, str):
        return _text(value)
    return repr(value) if isinstance(value, float) else str(value)


def _table_cell(value: Cell) -> str:
    return _cell(value).replace("#", " ")


def _source_name(dataset: ReducedDataset) -> str | None:
    reference = (
        dataset.source_metadata.source_filename
        if dataset.source_metadata is not None
        else dataset.source_reference
    )
    return None if reference is None else re.split(r"[/\\]", reference)[-1]


@dataclass(frozen=True, slots=True)
class _QExport:
    status: ResultDisplayStatus
    current_fit: FitResult | None = None
    point: QResult | None = None
    notes: tuple[str, ...] = ()
    context: ManualFitContext | None = None


def _working_copy(
    project: WorkflowProject,
    sample: ProjectDataset,
    workspace: FittingWorkspaceState,
    item: ResultItem,
) -> tuple[str, ResultWorkingCopy]:
    if isinstance(item, SavedFitResult) and any(
        saved is item for saved in workspace.saved_results
    ):
        name, working = item.name, item.working_copy
    elif isinstance(item, ResultWorkingCopy) and item is workspace.untitled:
        name, working = "Untitled", item
    else:
        raise ValueError("Result item must belong to the supplied workspace")
    if working.sample_identity != (project.project_id, sample.dataset_id):
        raise ValueError("Result item belongs to another Project or Sample")
    return name, working


def _result_rows(
    contexts: Sequence[ManualFitContextResolution],
    working: ResultWorkingCopy | None,
) -> tuple[_QExport, ...]:
    count = len(contexts)
    if working is None:
        return tuple(_QExport(ResultDisplayStatus.NOT_FITTED) for _ in range(count))
    if len(working.draft_states) != count:
        return tuple(
            _QExport(ResultDisplayStatus.NEEDS_FIT, notes=("Q topology changed",))
            for _ in range(count)
        )
    rows: list[_QExport] = []
    snapshot = working.snapshot
    for index, model in enumerate(working.draft_states):
        point = None if snapshot is None else snapshot.result.point(index)
        resolved = (
            contexts[index]
            if point is not None and point.fit_result is not None
            else None
        )
        context = None if resolved is None else resolved.context
        status = _result_q_display_status(snapshot, model, index, context)
        if status is ResultDisplayStatus.FITTED_CURRENT:
            assert point is not None
            rows.append(_QExport(status, point.fit_result, point, context=context))
            continue
        notes: list[str] = []
        if point is not None and point.fit_result is not None:
            if model is not point.working_state:
                notes.append("Parameters edited after fit")
            if resolved is not None and context is None:
                for diagnostic in resolved.diagnostics:
                    notes.append(diagnostic.message)
                    notes.extend(
                        item.message for item in diagnostic.resolution_diagnostics
                    )
            elif (
                context is not None
                and _result_q_display_status(
                    snapshot, point.working_state, index, context
                )
                is ResultDisplayStatus.NEEDS_FIT
            ):
                notes.append("Scientific inputs changed since fit")
        elif point is not None:
            if point.optimizer_message is not None:
                notes.append(point.optimizer_message)
            if point.outcome.error_message is not None:
                notes.append(point.outcome.error_message)
            notes.extend(item.message for item in point.outcome.diagnostics)
        if not notes:
            notes.append(_UNFITTED_NOTE[status])
        rows.append(_QExport(status, point=point, notes=tuple(dict.fromkeys(notes))))
    return tuple(rows)


def _max_lorentzians(rows: Sequence[_QExport]) -> int:
    return max(
        (
            number
            for row in rows
            if row.current_fit is not None and row.point is not None
            for _, number in row.point.lorentzian_numbers
        ),
        default=0,
    )


def _measured_columns(
    energy: Iterable[float],
    intensity: Iterable[float],
    uncertainty: Iterable[float],
) -> tuple[Iterator[float], ...]:
    return tuple(map(float, values) for values in (energy, intensity, uncertainty))


def _has_elastic(fit: FitResult) -> bool:
    model = fit.fitted_model
    return model is not None and model.elastic_area is not None


def _has_background(fit: FitResult) -> bool:
    model = fit.fitted_model
    return model is not None and model.background is not BackgroundModel.NONE


def _data_columns(
    dataset: ProjectDataset,
    project: WorkflowProject,
    resolution: ProjectDataset | None,
    rows: Sequence[_QExport],
) -> tuple[list[str], list[Iterable[Cell]]]:
    data = dataset.dataset
    selection = _selection_for(project, dataset.dataset_id) if rows else None
    matched_resolution = resolution is not None
    if resolution is not None:
        try:
            validate_exact_q_association(data, resolution.dataset)
        except ResolutionPreparationError:
            matched_resolution = False
    lmax = _max_lorentzians(rows)
    fits = tuple(row.current_fit for row in rows if row.current_fit is not None)
    has_elastic = any(map(_has_elastic, fits))
    has_background = any(map(_has_background, fits))
    intensity = data.intensity_unit
    fit_names = (
        f"Fit ({intensity})",
        *((f"Elastic ({intensity})",) if has_elastic else ()),
        *(f"L{k} ({intensity})" for k in range(1, lmax + 1)),
        *((f"Background ({intensity})",) if has_background else ()),
        f"Residual ({intensity})",
        "Std residual",
    )
    names: list[str] = []
    columns: list[Iterable[Cell]] = []
    for i, spectrum in enumerate(data.spectra):
        prefix = f"Q{i + 1:02d} "
        energy, intensity, uncertainty = (
            data.energy_unit,
            data.intensity_unit,
            data.uncertainty_unit,
        )
        names.extend(
            prefix + f
            for f in (
                f"E ({energy})",
                f"I ({intensity})",
                f"dI ({uncertainty})",
            )
        )
        columns.extend(
            _measured_columns(
                spectrum.energy,
                spectrum.intensity,
                spectrum.uncertainty,
            )
        )
        if not rows:
            continue
        names.extend(prefix + f for f in ("Used in fit", *fit_names))
        mask = None if selection is None else selection.retained_mask(i)
        columns.append(() if mask is None else map(int, mask))
        row = rows[i]
        fit = row.current_fit
        if fit is None:
            columns.extend([()] * len(fit_names))
        else:
            assert row.point is not None and mask is not None
            if not np.array_equal(spectrum.energy[mask], fit.evaluation.energy):
                raise ValueError("stored fit points do not match the retained mask")
            evaluation = fit.evaluation
            numbers = {n: identity for identity, n in row.point.lorentzian_numbers}
            values = (
                evaluation.total,
                *(
                    (evaluation.elastic if _has_elastic(fit) else None,)
                    if has_elastic
                    else ()
                ),
                *(
                    evaluation.component_curve(numbers[k]) if k in numbers else None
                    for k in range(1, lmax + 1)
                ),
                *(
                    (evaluation.background if _has_background(fit) else None,)
                    if has_background
                    else ()
                ),
                fit.raw_residuals,
                fit.standardized_residuals,
            )
            for curve in values:
                if curve is None:
                    columns.append(())
                else:
                    aligned = np.full(spectrum.energy.shape, np.nan)
                    aligned[mask] = curve
                    columns.append(map(float, aligned))
        res = data if resolution is None else resolution.dataset
        names.extend(
            prefix + f
            for f in (
                f"E res ({res.energy_unit})",
                f"I res ({res.intensity_unit})",
                f"dI res ({res.uncertainty_unit})",
            )
        )
        if resolution is None or not matched_resolution:
            columns.extend(((), (), ()))
        else:
            measured = res.spectra[i]
            columns.extend(
                _measured_columns(
                    measured.energy,
                    measured.intensity,
                    measured.uncertainty,
                )
            )
    return names, columns


type ParameterKey = tuple[ComponentFamily, int, ParameterFamily]


def _parameter_values(
    data: ReducedDataset,
    row: _QExport,
) -> dict[ParameterKey, tuple[ParameterMetadata, ParameterEstimate]]:
    fit = row.current_fit
    if fit is None:
        return {}
    assert row.point is not None and fit.fitted_model is not None
    numbers = dict(row.point.lorentzian_numbers)
    values: dict[ParameterKey, tuple[ParameterMetadata, ParameterEstimate]] = {}
    for item in manual_parameter_metadata(
        fit.fitted_model,
        energy_unit=data.energy_unit,
        intensity_unit=data.intensity_unit,
    ):
        reference = item.reference
        component = reference.component
        number = (
            numbers[component] if component.family is ComponentFamily.LORENTZIAN else 0
        )
        key = (component.family, number, reference.family)
        values[key] = item, fit.parameter_by_reference(reference)
    return values


def _header(
    dataset: ReducedDataset,
    dataset_name: str,
    resolution: ProjectDataset | None,
    resolution_name: str | None,
    result_name: str | None,
    rows: Sequence[_QExport],
    legend: str,
    derived: Sequence[DerivedQENSPoint | None] = (),
    *,
    contexts: Sequence[ManualFitContextResolution] = (),
) -> Iterator[str]:
    version = (
        ("ezQENS version", __version__),
        ("Export time", datetime.now().astimezone().isoformat(timespec="seconds")),
        ("Dataset", dataset_name),
        ("Source file", _source_name(dataset)),
        ("Resolution", resolution_name if resolution is not None else None),
        (
            "Resolution file",
            None if resolution is None else _source_name(resolution.dataset),
        ),
        ("Result", result_name),
        ("X Units", dataset.energy_unit),
        ("Y Units", dataset.intensity_unit),
        ("dY Units", dataset.uncertainty_unit),
        ("Group Units", "wavevector:A-1"),
        ("Group Label", "Q"),
        ("Number of Groups", len(dataset.spectra)),
    )
    for key, value in version:
        yield f"#{key}: {_cell(value)}"
    for prefix, data in (
        ("", dataset),
        ("Resolution ", None if resolution is None else resolution.dataset),
    ):
        metadata = None if data is None else data.source_metadata
        if metadata is not None:
            for label, metadata_value in (
                ("Instrument", metadata.instrument),
                ("Sample", metadata.sample),
                ("Title", metadata.title),
                ("Temperature (K)", metadata.temperature_kelvin),
                ("Wavelength (A)", metadata.wavelength_angstrom),
            ):
                if metadata_value is not None:
                    yield f"#{prefix}{label}: {_cell(metadata_value)}"
    for i, spectrum in enumerate(dataset.spectra):
        q = None if dataset.q_bins is None else float(dataset.q_bins.q_values[i])
        row = rows[i] if rows else None
        fit = None if row is None else row.current_fit
        chi2 = None if fit is None else fit.statistics.reduced_chi_square
        status = None if row is None else _STATUS[row.status]
        warnings: list[str] = []
        for diagnostic in dataset.diagnostics:
            if diagnostic.group in (None, spectrum.group_label) and (
                diagnostic.severity is DiagnosticSeverity.WARNING
            ):
                warnings.append(str(diagnostic.code))
        context = contexts[i].context if contexts else None
        if context is not None:
            prepared = context.prepared_resolution
            warnings.extend(
                item.code
                for item in (
                    *prepared.spectra[i].diagnostics,
                    *prepared.diagnostics,
                )
                if item.group_index in (None, i)
                and item.severity is DiagnosticSeverity.WARNING
            )
        if row is not None and row.point is not None:
            warnings.extend(
                str(item.code)
                for item in row.point.outcome.diagnostics
                if item.severity is DiagnosticSeverity.WARNING
            )
        if fit is not None and derived and (point := derived[i]) is not None:
            warnings.extend(str(item.code) for item in point.warnings)
        yield (
            f"#Q{i + 1:02d}: Q={_cell(q)}; label={_text(spectrum.group_label)}; "
            f"status={_cell(status)}; reduced chi-square={_cell(chi2)}; "
            f"warnings={_cell(', '.join(dict.fromkeys(warnings)) or None)}"
        )
    yield f"#Columns: {legend}; NaN = no value."


def _write(
    destination: Path | str,
    header: Iterable[str],
    columns: Iterable[str],
    rows: Iterable[Iterable[Cell]],
) -> Path:
    path = Path(destination)
    temporary = path.with_name(f".ezqens-export-{uuid4().hex}")
    # Exclusive creation lets the OS apply the process umask to ordinary
    # file permissions without changing the umask.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n", closefd=False
            ) as stream:
                for line in header:
                    stream.write(_text(line) + "\n")
                writer = csv.writer(
                    stream,
                    delimiter="\t",
                    lineterminator="\n",
                    quoting=csv.QUOTE_MINIMAL,
                )
                writer.writerow(map(_table_cell, columns))
                writer.writerows(map(_table_cell, row) for row in rows)
        finally:
            os.close(descriptor)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def export_data(
    project: WorkflowProject,
    dataset: ProjectDataset,
    destination: Path | str,
    *,
    dataset_name: str,
    resolution_name: str | None = None,
    workspace: FittingWorkspaceState | None = None,
    item: ResultItem | None = None,
) -> Path:
    """Write all measured Q data and optionally one Sample item's current fits."""
    dataset = project_dataset(project, dataset)
    role = dataset.dataset.role
    if role not in (SpectrumRole.SAMPLE, SpectrumRole.RESOLUTION):
        raise ValueError("data export requires a Sample or Resolution")
    result_name = None
    working = None
    if item is not None:
        if role is not SpectrumRole.SAMPLE or workspace is None:
            raise ValueError("Result export requires its Sample workspace")
        result_name, working = _working_copy(project, dataset, workspace, item)
    resolution = None if item is None else applied_resolution(project, dataset)
    contexts = () if item is None else resolve_manual_fit_contexts(project, dataset)
    rows = _result_rows(contexts, working) if contexts else ()
    columns, values = _data_columns(dataset, project, resolution, rows)
    if role is SpectrumRole.RESOLUTION:
        legend = "Measured resolution on original grids"
    elif item is None:
        legend = "Measured data only; no fit result was exported"
    else:
        legend = (
            "Elastic is the shifted, scaled prepared-Resolution profile. Each L is "
            "a Lorentzian convolved with the prepared kernel. Neither includes the "
            "background. Background is added unconvolved: Fit = Elastic + ΣL + "
            "Background. E res, I res and dI res are the unprocessed measured "
            "Resolution on its own energy grid, not the normalized fitting kernel. "
            "Their rows need not share the Sample energy. Residual = model - data. "
            "Std residual = (model - data) / sigma, where sigma is the exported dI "
            "at retained points, with no floor. At a non-Success Q, Used in fit = 1 "
            "means only that the point is eligible under the current mask. "
            "Elastic, L and Background columns appear only when at least one current "
            "fitted Q has that component; elsewhere they are NaN, and an absent "
            "component contributes zero to Fit"
        )
    return _write(
        destination,
        _header(
            dataset.dataset,
            dataset_name,
            resolution,
            resolution_name,
            result_name,
            rows,
            legend,
            contexts=contexts,
        ),
        columns,
        zip_longest(*values),
    )


def export_parameters(
    project: WorkflowProject,
    sample: ProjectDataset,
    destination: Path | str,
    *,
    dataset_name: str,
    workspace: FittingWorkspaceState,
    item: ResultItem,
    resolution_name: str | None = None,
) -> Path:
    """Write one row per Sample Q for the supplied saved or untitled Result item."""
    sample = project_dataset(project, sample)
    data = sample.dataset
    if data.role is not SpectrumRole.SAMPLE:
        raise ValueError("parameter export requires a Sample")
    name, working = _working_copy(project, sample, workspace, item)
    if working.snapshot is None:
        raise ValueError("parameter export requires an item with a Result")
    contexts = resolve_manual_fit_contexts(project, sample)
    rows = _result_rows(contexts, working)
    derived: Sequence[DerivedQENSPoint | None]
    if data.q_bins is not None and len(rows) == working.snapshot.result.total_count:
        derived = derive_result_in_context(
            working.snapshot, data.q_bins, tuple(row.context for row in rows)
        ).points
    else:
        derived = (None,) * len(rows)
    estimates = tuple(_parameter_values(data, row) for row in rows)
    metadata = {key: item[0] for values in estimates for key, item in values.items()}
    keys = [
        key
        for component, number in (
            (ComponentFamily.ELASTIC, 0),
            *(
                (ComponentFamily.LORENTZIAN, k)
                for k in range(1, _max_lorentzians(rows) + 1)
            ),
            (ComponentFamily.BACKGROUND, 0),
        )
        for family in ParameterFamily
        if (key := (component, number, family)) in metadata
    ]
    columns = ["Q index", "Q (1/Angstrom)", "Status"]
    lmax = _max_lorentzians(rows)
    for key in keys:
        kind, number, _ = key
        label = (
            f"L{number}" if kind is ComponentFamily.LORENTZIAN else kind.value.title()
        )
        meta = metadata[key]
        columns.extend(
            (
                f"{label} {meta.display_label} ({meta.unit})",
                f"{label} {meta.display_label} error ({meta.unit})",
            )
        )
    for number in range(1, lmax + 1):
        columns.extend((f"L{number} tau (ps)", f"L{number} tau error (ps)"))
    columns.extend(("EISF", "EISF error", "Notes"))

    def records() -> Iterator[list[Cell]]:
        for i, (row, parameters, point) in enumerate(
            zip(rows, estimates, derived, strict=True)
        ):
            q = None if data.q_bins is None else float(data.q_bins.q_values[i])
            values: list[Cell] = [i + 1, q, _STATUS[row.status]]
            for key in keys:
                entry = parameters.get(key)
                if entry is None:
                    values.extend((None, None))
                else:
                    estimate = entry[1]
                    values.extend(
                        (
                            estimate.value,
                            estimate.standard_error if estimate.free else None,
                        )
                    )
            taus = {}
            eisf = None
            notes = list(row.notes)
            if (
                row.current_fit is not None
                and row.point is not None
                and point is not None
            ):
                numbers = dict(row.point.lorentzian_numbers)
                taus = {numbers[lor.component]: lor for lor in point.lorentzians}
                eisf = point.eisf
                notes.extend(warning.message for warning in point.warnings)
                if point.source_outcome.derived_result_excluded:
                    notes.append("Excluded from derived results")
            for number in range(1, lmax + 1):
                lor = taus.get(number)
                if lor is None or lor.validity is not DerivedValueStatus.AVAILABLE:
                    values.extend((None, None))
                else:
                    values.extend((lor.tau_ps, lor.tau_standard_error_ps))
            values.extend(
                (
                    None if eisf is None else eisf.value,
                    None if eisf is None else eisf.standard_error,
                    "; ".join(dict.fromkeys(notes)) or None,
                )
            )
            yield values

    legend = (
        "Q index is 1-based; FWHM is intrinsic; errors are statistical "
        "standard errors (not estimated for fixed parameters)"
    )
    return _write(
        destination,
        _header(
            data,
            dataset_name,
            applied_resolution(project, sample),
            resolution_name,
            name,
            rows,
            legend,
            derived,
            contexts=contexts,
        ),
        columns,
        records(),
    )
