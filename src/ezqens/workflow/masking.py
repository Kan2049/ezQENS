"""Committed AutoMask state shared by workflow and GUI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ezqens.preprocessing import (
    BoundarySide,
    EdgePaddingDetectionResult,
    FittingSelection,
)

BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class BoundaryCoordinates:
    """Canonical measured-energy coordinates owned by one Group's Boundary."""

    left_energy: float
    right_energy: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.left_energy) or not np.isfinite(self.right_energy):
            raise ValueError("boundary coordinates must be finite")
        if self.left_energy > self.right_energy:
            raise ValueError("left boundary cannot cross the right boundary")

    def energy(self, side: BoundarySide) -> float:
        """Return the coordinate for one typed Boundary side."""

        return self.left_energy if side is BoundarySide.LEFT else self.right_energy


@dataclass(frozen=True, slots=True)
class AutoMaskState:
    """The core AutoMask proposal and its validated effective selection."""

    padding: EdgePaddingDetectionResult
    selection: FittingSelection | None
    diagnostic: str | None = None
    manual_boundary_groups: frozenset[int] = frozenset()
    boundary_exclusion_masks: tuple[tuple[BoolArray, BoolArray], ...] = ()
    boundary_coordinates: tuple[BoundaryCoordinates, ...] = ()
    auto_baseline_absent: bool = False

    def __post_init__(self) -> None:
        if self.selection is None:
            object.__setattr__(self, "auto_baseline_absent", True)
        masks = self.boundary_exclusion_masks
        if not masks:
            masks = tuple(
                (
                    np.zeros(result.auto_mask.size, dtype=np.bool_),
                    np.zeros(result.auto_mask.size, dtype=np.bool_),
                )
                for result in self.padding.spectra
            )
        if len(masks) != len(self.padding.spectra):
            raise ValueError("boundary masks must match the dataset group count")
        normalized: list[tuple[BoolArray, BoolArray]] = []
        for pair, result in zip(masks, self.padding.spectra, strict=True):
            if len(pair) != 2:
                raise ValueError("boundary masks require left and right entries")
            sides: list[BoolArray] = []
            for value in pair:
                mask = np.array(value, dtype=np.bool_, copy=True)
                if mask.ndim != 1 or mask.size != result.auto_mask.size:
                    raise ValueError("boundary mask must match measured point count")
                mask.setflags(write=False)
                sides.append(mask)
            normalized.append((sides[0], sides[1]))
        object.__setattr__(self, "boundary_exclusion_masks", tuple(normalized))
        coordinates = tuple(self.boundary_coordinates)
        if coordinates and len(coordinates) != len(self.padding.spectra):
            raise ValueError("boundary coordinates must match the dataset group count")
        object.__setattr__(self, "boundary_coordinates", coordinates)
