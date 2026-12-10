"""Strict, line-numbered reader for Mantid SaveDaveGrp text."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import NoReturn

from ezqens.domain import DiagnosticSeverity, ImportDiagnostic, ImportValidationError

_COUNT = re.compile(r"# Number of (.+) values")
_AXIS = re.compile(r"# (.+) \(([^()]*)\) values")
_GROUP = re.compile(r"# Group ([0-9]+)")
_UNSIGNED = re.compile(r"[0-9]+")
_WINDOWS_NAN_TOKENS = frozenset({"nan(ind)", "-nan(ind)", "nan(snan)", "-nan(snan)"})


@dataclass(frozen=True, slots=True)
class DaveGrpBlock:
    label: str
    values: tuple[tuple[float, ...], ...]
    row_numbers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DaveGrpData:
    energy: tuple[float, ...]
    energy_header_row: int
    q_values: tuple[float, ...] | None
    blocks: tuple[DaveGrpBlock, ...]
    diagnostics: tuple[ImportDiagnostic, ...]


def has_davegrp_signature(lines: tuple[str, ...]) -> bool:
    """Reserve the count-header preamble, not ordinary DAVE group markers."""
    preamble: list[str] = []
    for line in lines:
        if stripped := line.strip():
            preamble.append(stripped)
            if len(preamble) == 5:
                break
    return bool(
        preamble
        and (
            preamble[0] == "# Number of Energy transfer values"
            or (
                len(preamble) >= 5
                and _COUNT.fullmatch(preamble[0])
                and _COUNT.fullmatch(preamble[2])
                and _AXIS.fullmatch(preamble[4])
            )
        )
    )


def _fail(code: str, message: str, row: int) -> NoReturn:
    raise ImportValidationError(
        (ImportDiagnostic(code, DiagnosticSeverity.ERROR, message, row=row),)
    ) from None


def parse_davegrp(lines: tuple[str, ...]) -> DaveGrpData:
    """Read both axes and every declared group without changing the source order."""
    rows = (
        (index, stripped)
        for index, line in enumerate(lines, start=1)
        if (stripped := line.strip())
    )
    eof = len(lines) + 1

    def take(message: str) -> tuple[int, str]:
        entry = next(rows, None)
        if entry is None:
            _fail("davegrp_structure_invalid", message, eof)
        return entry

    def count(axis: str) -> tuple[str, int]:
        message = f"Expected the SaveDaveGrp {axis} count header and count"
        row, line = take(message)
        heading = _COUNT.fullmatch(line)
        if heading is None:
            _fail("davegrp_structure_invalid", message, row)
        row, line = take(message)
        try:
            value = int(line) if _UNSIGNED.fullmatch(line) else 0
        except ValueError:
            value = 0
        if value <= 0:
            _fail("davegrp_count_invalid", "Axis count must be a positive integer", row)
        return heading[1], value

    def axis_header(caption: str) -> tuple[int, str]:
        message = "Expected an axis header matching its count header"
        row, line = take(message)
        axis = _AXIS.fullmatch(line)
        if axis is None or axis[1] != caption:
            _fail("davegrp_structure_invalid", message, row)
        return row, axis[2]

    def numbers(width: int, kind: str) -> tuple[int, tuple[float, ...]]:
        message = f"Expected another {kind} row for the declared count"
        row, line = take(message)
        if line.startswith("#"):
            _fail("davegrp_structure_invalid", message, row)
        tokens = line.split()
        if len(tokens) != width:
            _fail(
                "davegrp_column_count_invalid",
                f"Expected {width} numeric column(s) in the {kind} row",
                row,
            )
        try:
            return row, tuple(
                math.nan if token.casefold() in _WINDOWS_NAN_TOKENS else float(token)
                for token in tokens
            )
        except ValueError:
            _fail("davegrp_number_invalid", f"Non-numeric value in the {kind} row", row)

    energy_caption, n_energy = count("first-axis")
    second_caption, n_groups = count("second-axis")
    energy_row, energy_unit = axis_header(energy_caption)
    if energy_caption != "Energy transfer" or energy_unit != "meV":
        message = "SaveDaveGrp requires an energy transfer axis in meV"
        if energy_caption == "Energy transfer" and energy_unit == "micro eV":
            message += "; save with ToMicroEV disabled"
        _fail("davegrp_energy_axis_unsupported", message, energy_row)
    energy = tuple(numbers(1, "energy axis")[1][0] for _ in range(n_energy))

    second_row, second_unit = axis_header(second_caption)
    second_axis = tuple(numbers(1, "second axis") for _ in range(n_groups))
    q_values = None
    diagnostics: list[ImportDiagnostic] = []
    if (second_caption, second_unit) == ("q", "1/Angstroms"):
        diagnostics.extend(
            ImportDiagnostic(
                code="davegrp_q_value_invalid",
                severity=DiagnosticSeverity.WARNING,
                message="Q was not assigned: SaveDaveGrp Q values must be finite",
                row=row,
            )
            for row, (value,) in second_axis
            if not math.isfinite(value)
        )
        if not diagnostics:
            q_values = tuple(value for _, (value,) in second_axis)
    else:
        diagnostics.append(
            ImportDiagnostic(
                code="davegrp_q_axis_unsupported",
                severity=DiagnosticSeverity.WARNING,
                message="Q was not assigned: the second axis is not q (1/Angstroms)",
                row=second_row,
            )
        )

    blocks: list[DaveGrpBlock] = []
    labels: set[str] = set()
    for _ in range(n_groups):
        message = "Expected another group marker for the declared group count"
        row, line = take(message)
        marker = _GROUP.fullmatch(line)
        if marker is None:
            _fail("davegrp_structure_invalid", message, row)
        label = marker[1]
        if label in labels:
            _fail("davegrp_structure_invalid", "Duplicate group marker", row)
        labels.add(label)
        group_rows = tuple(numbers(2, "group data") for _ in range(n_energy))
        blocks.append(
            DaveGrpBlock(
                label,
                tuple(values for _, values in group_rows),
                tuple(row for row, _ in group_rows),
            )
        )
    if (extra := next(rows, None)) is not None:
        _fail(
            "davegrp_structure_invalid",
            "Unexpected data after the declared SaveDaveGrp groups",
            extra[0],
        )
    return DaveGrpData(energy, energy_row, q_values, tuple(blocks), tuple(diagnostics))
