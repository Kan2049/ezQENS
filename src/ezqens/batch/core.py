"""Independent anchor-outward Multi-Q fitting through the single-Q core."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ezqens.domain import DiagnosticSeverity
from ezqens.fitting.core import fit_single_q, manual_fit_readiness
from ezqens.fitting.models import (
    BACKGROUND_COMPONENT,
    ELASTIC_COMPONENT,
    CenterGroup,
    FitResult,
    LorentzianComponent,
    ManualFitDiagnosticCode,
    ManualFitReadinessDiagnostic,
    ParameterConfiguration,
    ParameterFamily,
    ParameterReference,
    ParameterTieGroup,
    SpectralModelDefinition,
)
from ezqens.preprocessing import FittingSelection
from ezqens.resolution import PreparedResolution


class MultiQFitStatus(StrEnum):
    """Execution state for one Q group in a single branch."""

    SUCCESS = "success"
    FAILED = "failed"
    BLOCKED = "blocked"
    EXCLUDED = "excluded"
    NOT_RUN = "not_run"


class MultiQExecutionStatus(StrEnum):
    """Terminal state of one anchor-defined execution."""

    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class MultiQFitOutcome:
    """One independent per-Q outcome, including retained failed evidence."""

    group_index: int
    status: MultiQFitStatus
    fit_result: FitResult | None = None
    seed_group_index: int | None = None
    diagnostics: tuple[ManualFitReadinessDiagnostic, ...] = ()
    error_type: str | None = None
    error_message: str | None = None
    derived_result_excluded: bool = False

    def __post_init__(self) -> None:
        diagnostics = tuple(self.diagnostics)
        if isinstance(self.group_index, bool) or not isinstance(self.group_index, int):
            raise ValueError("group_index must be an integer")
        if self.group_index < 0:
            raise ValueError("group_index must be nonnegative")
        if not isinstance(self.status, MultiQFitStatus):
            raise ValueError("status must be a MultiQFitStatus")
        if not isinstance(self.derived_result_excluded, bool):
            raise ValueError("derived_result_excluded must be boolean")
        if self.status is MultiQFitStatus.SUCCESS:
            if (
                self.fit_result is None
                or not self.fit_result.diagnostics.optimizer_success
            ):
                raise ValueError("SUCCESS requires a usable successful FitResult")
        elif self.status is MultiQFitStatus.BLOCKED:
            if self.fit_result is not None:
                raise ValueError("BLOCKED must not contain a FitResult")
            if not any(
                diagnostic.severity is DiagnosticSeverity.ERROR
                for diagnostic in diagnostics
            ):
                raise ValueError("BLOCKED requires an error diagnostic")
        elif self.status is MultiQFitStatus.EXCLUDED:
            if (
                any(
                    value is not None
                    for value in (
                        self.fit_result,
                        self.seed_group_index,
                        self.error_type,
                        self.error_message,
                    )
                )
                or diagnostics
            ):
                raise ValueError("EXCLUDED must not contain execution evidence")
        elif self.status is MultiQFitStatus.NOT_RUN:
            if (
                any(
                    value is not None
                    for value in (
                        self.fit_result,
                        self.seed_group_index,
                        self.error_type,
                        self.error_message,
                    )
                )
                or diagnostics
            ):
                raise ValueError("NOT_RUN must not contain execution evidence")
        object.__setattr__(self, "diagnostics", diagnostics)


@dataclass(frozen=True, slots=True)
class MultiQBranchResult:
    """Ordered outcomes for one fixed-composition anchor-defined branch."""

    anchor_group_index: int
    status: MultiQExecutionStatus
    outcomes: tuple[MultiQFitOutcome, ...]

    def __post_init__(self) -> None:
        outcomes = tuple(self.outcomes)
        if not outcomes:
            raise ValueError("a Multi-Q branch requires at least one group")
        if tuple(item.group_index for item in outcomes) != tuple(range(len(outcomes))):
            raise ValueError("Multi-Q outcomes must follow dataset group order")
        if not 0 <= self.anchor_group_index < len(outcomes):
            raise ValueError("anchor_group_index is outside the branch")
        if outcomes[self.anchor_group_index].status is not MultiQFitStatus.SUCCESS:
            raise ValueError("the anchor outcome must retain a successful FitResult")
        if not isinstance(self.status, MultiQExecutionStatus):
            raise ValueError("status must be a MultiQExecutionStatus")
        if self.status is MultiQExecutionStatus.COMPLETED and any(
            item.status is MultiQFitStatus.NOT_RUN for item in outcomes
        ):
            raise ValueError("a completed branch cannot contain NOT_RUN targets")
        object.__setattr__(self, "outcomes", outcomes)

    def outcome(self, group_index: int) -> MultiQFitOutcome:
        """Return one outcome by ordered group index."""

        return self.outcomes[group_index]


def _blocked_diagnostic(
    group_index: int,
    message: str,
) -> ManualFitReadinessDiagnostic:
    return ManualFitReadinessDiagnostic(
        code=ManualFitDiagnosticCode.INVALID_PARAMETER_CONFIGURATION,
        severity=DiagnosticSeverity.ERROR,
        message=message,
        group_index=group_index,
    )


def _branch_composition(model: SpectralModelDefinition) -> tuple[object, ...]:
    """Return only the Method composition that is mandatory across a branch."""

    return (
        model.elastic_area is not None,
        model.background,
        frozenset(component.identity for component in model.lorentzians),
    )


def _legacy_center_reference(model: SpectralModelDefinition) -> ParameterReference:
    if model.elastic_area is not None and model.elastic_center_group is None:
        return ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER)
    for component in model.lorentzians:
        if component.center is None and component.center_group is None:
            return ParameterReference(component.identity, ParameterFamily.CENTER)
    raise ValueError("model has no legacy shared-center reference")


def _center_group_reference(
    model: SpectralModelDefinition,
    group_id: str,
) -> ParameterReference:
    if model.elastic_area is not None and model.elastic_center_group == group_id:
        return ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER)
    for component in model.lorentzians:
        if component.center_group == group_id:
            return ParameterReference(component.identity, ParameterFamily.CENTER)
    raise ValueError(f"center group is not referenced: {group_id}")


def _seeded_parameter(
    configuration: ParameterConfiguration,
    value: float,
) -> ParameterConfiguration:
    if not configuration.free:
        return configuration
    if not np.isfinite(value):
        raise ValueError("a predecessor fitted parameter value is nonfinite")
    # Target-local bounds and fixed/free state remain authoritative.  A source
    # estimate outside them is reduced only to a legal execution-time start;
    # the single-Q core performs its usual strict-interior adjustment.
    initial = min(max(value, configuration.lower_bound), configuration.upper_bound)
    return ParameterConfiguration(
        initial_value=initial,
        lower_bound=configuration.lower_bound,
        upper_bound=configuration.upper_bound,
        free=configuration.free,
    )


def _center_slot_references(
    model: SpectralModelDefinition,
    reference: ParameterReference,
) -> tuple[ParameterReference, ...]:
    if reference.component == ELASTIC_COMPONENT:
        group_id = model.elastic_center_group
        independent = False
    else:
        component = next(
            item for item in model.lorentzians if item.identity == reference.component
        )
        group_id = component.center_group
        independent = component.center is not None
    if group_id is not None:
        members: list[ParameterReference] = []
        if model.elastic_area is not None and model.elastic_center_group == group_id:
            members.append(
                ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER)
            )
        members.extend(
            ParameterReference(item.identity, ParameterFamily.CENTER)
            for item in model.lorentzians
            if item.center_group == group_id
        )
        return tuple(members)
    if independent:
        return (reference,)
    members = []
    if model.elastic_area is not None and model.elastic_center_group is None:
        members.append(ParameterReference(ELASTIC_COMPONENT, ParameterFamily.CENTER))
    members.extend(
        ParameterReference(item.identity, ParameterFamily.CENTER)
        for item in model.lorentzians
        if item.center is None and item.center_group is None
    )
    return tuple(members)


def _target_slot_references(
    model: SpectralModelDefinition,
    reference: ParameterReference,
) -> tuple[ParameterReference, ...]:
    tie = model.tie_for(reference)
    if tie is not None:
        return tie.members
    if reference.family is ParameterFamily.CENTER:
        return _center_slot_references(model, reference)
    return (reference,)


def _fallback_diagnostic(
    target: SpectralModelDefinition,
    group_index: int,
    previous_values: Mapping[ParameterReference, float],
) -> ManualFitReadinessDiagnostic:
    members = tuple(
        ref for ref in target.parameter_references() if ref in previous_values
    )
    labels = {
        component.identity: f"L{number}"
        for number, component in enumerate(target.lorentzians, start=1)
    }
    labels[ELASTIC_COMPONENT] = "Elastic"
    labels[BACKGROUND_COMPONENT] = "Background"
    names = "/".join(labels[member.component] for member in members)
    family = members[0].family
    family_name = "FWHM" if family is ParameterFamily.FWHM else family.value.title()
    values = ", ".join(f"{previous_values[member]:.6g}" for member in members)
    return ManualFitReadinessDiagnostic(
        code=ManualFitDiagnosticCode.AMBIGUOUS_SEED_USED_TARGET_START,
        severity=DiagnosticSeverity.INFO,
        message=(
            f"{names} {family_name}: start came from this Q's setting "
            "(its own or the transferred anchor value) because the previous Q's "
            f"member values differ ({values})."
        ),
        group_index=group_index,
    )


def _seed_model_from_result(
    target: SpectralModelDefinition,
    predecessor: FitResult,
    *,
    on_ambiguous_seed: Callable[[Mapping[ParameterReference, float]], None]
    | None = None,
) -> SpectralModelDefinition:
    def seeded(reference: ParameterReference) -> ParameterConfiguration:
        configuration = target.parameter_configuration(reference)
        if not configuration.free:
            return configuration
        members = _target_slot_references(target, reference)
        source_values = tuple(
            predecessor.parameter_by_reference(member).value for member in members
        )
        if not source_values:
            raise ValueError("target optimizer parameter has no identity mapping")
        first = source_values[0]
        if any(value != first for value in source_values[1:]):
            if on_ambiguous_seed is not None:
                on_ambiguous_seed(dict(zip(members, source_values, strict=True)))
                return _seeded_parameter(configuration, configuration.initial_value)
            raise ValueError(
                "predecessor values cannot be mapped unambiguously into a target "
                "shared parameter"
            )
        return _seeded_parameter(configuration, first)

    energy_shift = None
    if target.energy_shift is not None:
        energy_shift = seeded(_legacy_center_reference(target))
    elastic_area = None
    if target.elastic_area is not None:
        elastic_area = seeded(
            ParameterReference(ELASTIC_COMPONENT, ParameterFamily.AREA)
        )
    lorentzians = tuple(
        LorentzianComponent(
            area=seeded(ParameterReference(component.identity, ParameterFamily.AREA)),
            fwhm=seeded(ParameterReference(component.identity, ParameterFamily.FWHM)),
            center=(
                seeded(ParameterReference(component.identity, ParameterFamily.CENTER))
                if component.center is not None
                else None
            ),
            center_group=component.center_group,
            identity=component.identity,
        )
        for component in target.lorentzians
    )
    b0 = (
        seeded(ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.OFFSET))
        if target.b0 is not None
        else None
    )
    b1 = (
        seeded(ParameterReference(BACKGROUND_COMPONENT, ParameterFamily.SLOPE))
        if target.b1 is not None
        else None
    )
    center_groups = tuple(
        CenterGroup(
            group_id=group.group_id,
            parameter=seeded(_center_group_reference(target, group.group_id)),
        )
        for group in target.center_groups
    )
    parameter_ties = tuple(
        ParameterTieGroup(
            group_id=group.group_id,
            members=group.members,
            parameter=seeded(group.members[0]),
        )
        for group in target.parameter_ties
    )
    return SpectralModelDefinition(
        energy_shift=energy_shift,
        elastic_area=elastic_area,
        lorentzians=lorentzians,
        background=target.background,
        b0=b0,
        b1=b1,
        center_groups=center_groups,
        elastic_center_group=target.elastic_center_group,
        parameter_ties=parameter_ties,
    )


def _usable_result(
    result: FitResult,
    *,
    prepared_resolution: PreparedResolution,
    selection: FittingSelection,
    group_index: int,
    branch_composition: tuple[object, ...],
) -> bool:
    expected_references = tuple(result.configuration.parameter_references())
    result_references = tuple(
        reference
        for parameter in result.parameters
        for reference in parameter.references
    )
    binding = result.context_binding
    return (
        binding is not None
        and binding.prepared_resolution is prepared_resolution
        and binding.selection is selection
        and binding.group_index == group_index
        and result.diagnostics.optimizer_success
        and result.provenance.group_index == group_index
        and _branch_composition(result.configuration) == branch_composition
        and all(np.isfinite(parameter.value) for parameter in result.parameters)
        and len(result_references) == len(set(result_references))
        and set(result_references) == set(expected_references)
    )


def _physical_side_indices(
    prepared_resolution: PreparedResolution,
    anchor_group_index: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    q_bins = prepared_resolution.sample_dataset.q_bins
    if q_bins is None:
        raise ValueError("Multi-Q execution requires assigned representative Q values")
    q_values = q_bins.q_values
    if q_values.size != len(prepared_resolution.spectra):
        raise ValueError("representative Q-value count must match prepared groups")
    if np.unique(q_values).size != q_values.size:
        raise ValueError(
            "Multi-Q execution requires unique representative Q values to define "
            "physical lower-Q and higher-Q traversal"
        )
    anchor_q = float(q_values[anchor_group_index])
    lower = tuple(
        sorted(
            (
                index
                for index, q_value in enumerate(q_values)
                if float(q_value) < anchor_q
            ),
            key=lambda index: float(q_values[index]),
            reverse=True,
        )
    )
    higher = tuple(
        sorted(
            (
                index
                for index, q_value in enumerate(q_values)
                if float(q_value) > anchor_q
            ),
            key=lambda index: float(q_values[index]),
        )
    )
    if len(lower) + len(higher) != q_values.size - 1:
        raise ValueError("representative Q values do not define two physical sides")
    return lower, higher


def _validated_group_indices(
    values: Collection[int],
    *,
    group_count: int,
    name: str,
) -> frozenset[int]:
    indices = tuple(values)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in indices):
        raise ValueError(f"{name} must contain integer group indices")
    if any(not 0 <= value < group_count for value in indices):
        raise ValueError(f"{name} contains a group outside the dataset")
    return frozenset(indices)


def execute_multi_q_branch(
    prepared_resolution: PreparedResolution,
    selection: FittingSelection,
    configurations_by_group: Sequence[SpectralModelDefinition | None],
    *,
    anchor_group_index: int,
    anchor_fit: FitResult,
    use_target_start_for_ambiguous_seed: bool = False,
    configuration_blockers: Mapping[int, str] | None = None,
    fit_excluded_groups: Collection[int] = (),
    derived_result_excluded_groups: Collection[int] = (),
    cancel_requested: Callable[[], bool] | None = None,
    group_started_callback: Callable[[int], object] | None = None,
    progress_callback: Callable[[MultiQFitOutcome], object] | None = None,
    max_nfev: int = 2500,
) -> MultiQBranchResult:
    """Fit one fixed composition independently from a retained anchor outward.

    The lower and higher sides maintain independent most-recent-success seed
    chains.  Per-Q configurations already contain target-local bounds, free
    state, fitting selection, and scientific constraints; only initial values
    are replaced from the predecessor result.  When supplied,
    group_started_callback receives each non-excluded target immediately before
    its processing begins, while progress_callback receives each authoritative
    terminal outcome. A configuration_blockers entry supplies the reason for
    an unavailable target configuration. Observer return values are ignored.
    By default, unequal predecessor values for a free shared slot block the
    target. Opting in uses that slot's legal target start instead and records an
    INFO diagnostic on each SUCCESS or FAILED outcome per affected slot.
    """

    if not isinstance(prepared_resolution, PreparedResolution):
        raise ValueError("prepared_resolution must be a PreparedResolution")
    if not isinstance(selection, FittingSelection):
        raise ValueError("selection must be a FittingSelection")
    if selection.dataset is not prepared_resolution.sample_dataset:
        raise ValueError("selection must reference the prepared sample dataset")
    if isinstance(anchor_group_index, bool) or not isinstance(anchor_group_index, int):
        raise ValueError("anchor_group_index must be an integer")
    group_count = len(prepared_resolution.spectra)
    if not 0 <= anchor_group_index < group_count:
        raise ValueError("anchor_group_index is outside the prepared resolution")
    configurations = tuple(configurations_by_group)
    if len(configurations) != group_count:
        raise ValueError("configuration count must match prepared Q-group count")
    if not isinstance(anchor_fit, FitResult):
        raise ValueError("anchor_fit must be a FitResult")
    branch_composition = _branch_composition(anchor_fit.configuration)
    if not _usable_result(
        anchor_fit,
        prepared_resolution=prepared_resolution,
        selection=selection,
        group_index=anchor_group_index,
        branch_composition=branch_composition,
    ):
        raise ValueError(
            "anchor_fit must be a usable fit from the active anchor scientific context"
        )
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    fit_excluded = _validated_group_indices(
        fit_excluded_groups,
        group_count=group_count,
        name="fit_excluded_groups",
    )
    derived_excluded = _validated_group_indices(
        derived_result_excluded_groups,
        group_count=group_count,
        name="derived_result_excluded_groups",
    )
    if anchor_group_index in fit_excluded:
        raise ValueError("the anchor group cannot be excluded from spectral fitting")
    lower_indices, higher_indices = _physical_side_indices(
        prepared_resolution,
        anchor_group_index,
    )

    outcomes = [
        MultiQFitOutcome(
            index,
            (
                MultiQFitStatus.EXCLUDED
                if index in fit_excluded
                else MultiQFitStatus.NOT_RUN
            ),
            derived_result_excluded=index in derived_excluded,
        )
        for index in range(group_count)
    ]
    outcomes[anchor_group_index] = MultiQFitOutcome(
        anchor_group_index,
        MultiQFitStatus.SUCCESS,
        fit_result=anchor_fit,
        derived_result_excluded=anchor_group_index in derived_excluded,
    )
    cancelled = False

    def publish(outcome: MultiQFitOutcome) -> None:
        if progress_callback is not None:
            try:
                progress_callback(outcome)
            except Exception:
                pass

    def publish_started(group_index: int) -> None:
        if group_started_callback is not None:
            try:
                group_started_callback(group_index)
            except Exception:
                pass

    def finalize(outcome: MultiQFitOutcome) -> None:
        if outcome.status is MultiQFitStatus.NOT_RUN:
            raise RuntimeError("a NOT_RUN outcome cannot be finalized")
        outcomes[outcome.group_index] = outcome
        publish(outcome)

    publish(outcomes[anchor_group_index])
    for group_index in range(group_count):
        if outcomes[group_index].status is MultiQFitStatus.EXCLUDED:
            publish(outcomes[group_index])

    def run_side(indices: Sequence[int]) -> None:
        nonlocal cancelled
        predecessor = anchor_fit
        predecessor_index = anchor_group_index
        for group_index in indices:
            if group_index in fit_excluded:
                continue
            if cancel_requested is not None and cancel_requested():
                cancelled = True
                return
            publish_started(group_index)
            target = configurations[group_index]
            if target is None:
                reason = (
                    None
                    if configuration_blockers is None
                    else configuration_blockers.get(group_index)
                )
                diagnostic = _blocked_diagnostic(
                    group_index,
                    reason or "target Q has no resolved spectral-model configuration",
                )
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.BLOCKED,
                        diagnostics=(diagnostic,),
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            if _branch_composition(target) != branch_composition:
                diagnostic = _blocked_diagnostic(
                    group_index,
                    "target Q model composition does not match the anchor branch",
                )
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.BLOCKED,
                        diagnostics=(diagnostic,),
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            fallback_values: list[Mapping[ParameterReference, float]] = []
            try:
                seeded = _seed_model_from_result(
                    target,
                    predecessor,
                    on_ambiguous_seed=(
                        fallback_values.append
                        if use_target_start_for_ambiguous_seed
                        else None
                    ),
                )
            except (KeyError, ValueError) as error:
                diagnostic = _blocked_diagnostic(group_index, str(error))
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.BLOCKED,
                        diagnostics=(diagnostic,),
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            readiness = manual_fit_readiness(
                prepared_resolution,
                selection,
                group_index,
                seeded,
            )
            if not readiness.runnable:
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.BLOCKED,
                        seed_group_index=predecessor_index,
                        diagnostics=readiness.diagnostics,
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            fallback_slots = {frozenset(values): values for values in fallback_values}
            seed_diagnostics = tuple(
                _fallback_diagnostic(target, group_index, values)
                for values in fallback_slots.values()
            )
            try:
                result = fit_single_q(
                    prepared_resolution,
                    selection,
                    group_index,
                    seeded,
                    max_nfev=max_nfev,
                )
            except (RuntimeError, ValueError) as error:
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.FAILED,
                        seed_group_index=predecessor_index,
                        diagnostics=seed_diagnostics,
                        error_type=type(error).__name__,
                        error_message=str(error),
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            if not _usable_result(
                result,
                prepared_resolution=prepared_resolution,
                selection=selection,
                group_index=group_index,
                branch_composition=branch_composition,
            ):
                finalize(
                    MultiQFitOutcome(
                        group_index,
                        MultiQFitStatus.FAILED,
                        fit_result=result,
                        seed_group_index=predecessor_index,
                        diagnostics=seed_diagnostics,
                        error_type="UnusableFitResult",
                        error_message=(
                            "single-Q fitting did not produce a usable result"
                        ),
                        derived_result_excluded=group_index in derived_excluded,
                    )
                )
                continue
            outcome = MultiQFitOutcome(
                group_index,
                MultiQFitStatus.SUCCESS,
                fit_result=result,
                seed_group_index=predecessor_index,
                diagnostics=seed_diagnostics,
                derived_result_excluded=group_index in derived_excluded,
            )
            finalize(outcome)
            predecessor = result
            predecessor_index = group_index

    run_side(lower_indices)
    if not cancelled:
        run_side(higher_indices)
    return MultiQBranchResult(
        anchor_group_index=anchor_group_index,
        status=(
            MultiQExecutionStatus.CANCELLED
            if cancelled
            else MultiQExecutionStatus.COMPLETED
        ),
        outcomes=tuple(outcomes),
    )
