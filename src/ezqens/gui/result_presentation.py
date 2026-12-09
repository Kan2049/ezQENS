"""GUI-only names and colors for typed Result component identities."""

from ezqens.domain import DiagnosticSeverity
from ezqens.fitting import (
    BackgroundModel,
    ComponentIdentity,
    FitResult,
    ParameterConfiguration,
    SpectralModelDefinition,
    StandardModelCandidate,
)
from ezqens.gui.scientific_canvas import SCIENTIFIC_LORENTZIAN_COLORS
from ezqens.workflow import ManualModelState, QResult, SavedFitResult, UnifiedResult


def saved_result_has_changes(entry: SavedFitResult) -> bool:
    """Compare the working Result and parameters with their saved baseline."""
    working = entry.modified_copy
    return working is not None and (
        working.snapshot is not entry.snapshot
        or working.draft_states != entry.draft_states
    )


def model_display_label(
    model: ManualModelState | SpectralModelDefinition | StandardModelCandidate | None,
) -> str:
    """Label the displayed model without changing its stored representation."""

    if model is None:
        return "None"
    if isinstance(model, StandardModelCandidate):
        elastic, count, fixed_zero_slope = True, model.lorentzian_count, False
    else:
        elastic, count = model.elastic_area is not None, len(model.lorentzians)
        slope = model.b1
        fixed_zero_slope = (
            slope is not None
            and not slope.free
            and (
                slope.initial_value
                if isinstance(slope, ParameterConfiguration)
                else slope.current_value
            )
            == 0.0
        )
    parts = ["δ"] if elastic else []
    if count:
        parts.append(f"{count}L")
    if model.background is not BackgroundModel.NONE:
        parts.append("B0" if fixed_zero_slope else model.background.value)
    return "+".join(parts) or "None"


def fit_lorentzian_slots(
    fit: FitResult, point: QResult | None = None
) -> dict[ComponentIdentity, int]:
    """Number a displayed fit, respecting any position swap stored on its Result."""
    if point is not None and point.fit_result is fit and point.numbering_marks:
        return {identity: number - 1 for identity, number in point.lorentzian_numbers}
    return {
        component.identity: slot
        for slot, component in enumerate(fit.configuration.lorentzians)
    }


def lorentzian_slots(
    result: UnifiedResult | None,
    model: ManualModelState | None = None,
    *,
    group_index: int = 0,
) -> dict[ComponentIdentity, int]:
    """Project one Q's working-state numbers to zero-based plotting slots."""
    if model is None and result is not None:
        model = result.point(group_index).working_state
    return (
        {}
        if model is None
        else {identity: number - 1 for identity, number in model.lorentzian_numbers}
    )


def series_color(slot: int) -> str:
    return SCIENTIFIC_LORENTZIAN_COLORS[slot % len(SCIENTIFIC_LORENTZIAN_COLORS)]


def outcome_diagnostic_text(severity: DiagnosticSeverity, message: str) -> str:
    """Distinguish informational notes without changing the outcome or message."""

    return f"Info: {message}" if severity is DiagnosticSeverity.INFO else message
