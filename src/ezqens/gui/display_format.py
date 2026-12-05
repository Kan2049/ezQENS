"""Presentation-only formatting for scientific numbers and declared units."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from math import isfinite

from ezqens.domain import QBins, ReducedDataset

_ARBITRARY_UNITS = re.compile(r"\b(?:arbitrary units?|arb\. units?)\b", re.IGNORECASE)


def format_unit(unit: str) -> str:
    """Abbreviate arbitrary units, including inside composite display units."""
    return _ARBITRARY_UNITS.sub("arb. units", unit)


def format_number(value: float | None) -> str:
    """Present up to two decimals without modifying the underlying value."""
    if value is None:
        return ""
    numeric = float(value)
    if not isfinite(numeric):
        return str(numeric)
    if numeric == 0:
        return "0"
    decimal = f"{numeric:.2f}"
    if abs(numeric) < 0.01 or len(decimal.partition(".")[0].lstrip("-")) >= 6:
        with localcontext() as context:
            context.rounding = ROUND_HALF_EVEN
            mantissa, exponent = format(Decimal(str(numeric)), ".2e").split("e")
        return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
    return decimal.rstrip("0").rstrip(".")


def format_group_context(index: int, q_bins: QBins | None) -> str:
    """Use the navigation group number and include Q when assigned."""

    group = f"Group {index + 1}"
    if q_bins is not None and 0 <= index < q_bins.group_count:
        group += f" · Q = {format_number(q_bins.q_values[index])}"
    return group


def dataset_units_are_unknown(dataset: ReducedDataset) -> bool:
    """Identify unset source units for the workspace and stage controls."""
    return any(
        unit.strip().casefold() == "unknown"
        for spectrum in dataset.spectra
        for unit in (
            spectrum.energy_unit,
            spectrum.intensity_unit,
            spectrum.uncertainty_unit,
        )
    )
