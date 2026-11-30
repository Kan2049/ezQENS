"""Matplotlib-backed scientific canvas shell."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ezqens.domain import QBins

SCIENTIFIC_BACKGROUND = "#ffffff"
SCIENTIFIC_MEASURED_COLOR = "#292928"
SCIENTIFIC_UNCERTAINTY_COLOR = "#727272"
SCIENTIFIC_TOTAL_FIT_COLOR = "#314b63"
SCIENTIFIC_ELASTIC_COLOR = "#1f77b4"
SCIENTIFIC_LORENTZIAN_COLORS = (
    "#ff7f0e",
    "#2ca02c",
    "#9467bd",
    "#d62728",
    "#17a398",
    "#c75b9b",
)
SCIENTIFIC_BACKGROUND_COLOR = "#8a7564"
SCIENTIFIC_RESIDUAL_COLOR = "#496d91"


def display_q_cell_bounds(
    q_bins: QBins | None, coordinates: np.ndarray, *, narrow_single_q: bool = False
) -> tuple[tuple[float, float], ...]:
    """Use known bin edges or display-only cells in original group order."""
    edges = None if q_bins is None else q_bins.edges
    if edges is None:
        if coordinates.size == 1:
            center = float(coordinates[0])
            half_width = max(abs(center) * 0.001, 0.0001) if narrow_single_q else 0.5
            return ((center - half_width, center + half_width),)
        if not np.all(np.diff(coordinates) > 0.0):
            return tuple(
                _individual_cell_bounds(coordinates, index)
                for index in range(len(coordinates))
            )
        edges = center_cell_edges(coordinates)
    return tuple(
        (float(lower), float(upper))
        for lower, upper in zip(edges[:-1], edges[1:], strict=True)
    )


def _individual_cell_bounds(coordinates: np.ndarray, index: int) -> tuple[float, float]:
    """Return a display-only width for unordered representative Q values."""
    coordinate = float(coordinates[index])
    distances = np.abs(coordinates - coordinate)
    positive_distances = distances[distances > 0.0]
    half_width = (
        float(np.min(positive_distances) / 2.0) if positive_distances.size else 0.5
    )
    return (coordinate - half_width, coordinate + half_width)


def center_cell_edges(centers: np.ndarray) -> np.ndarray:
    """Derive display cell boundaries from ordered center coordinates only."""
    if centers.size == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])
    middle = (centers[:-1] + centers[1:]) / 2.0
    return np.concatenate(
        (
            [centers[0] - (middle[0] - centers[0])],
            middle,
            [centers[-1] + (centers[-1] - middle[-1])],
        )
    )


def log_display_values(values: np.ndarray) -> np.ndarray:
    """Mask nonpositive values only in the Matplotlib Log presentation layer."""

    return np.ma.masked_where(~np.isfinite(values) | (values <= 0.0), values)


def symlog_linthresh(values: np.ndarray) -> float:
    """Choose the shared display-only central linear band for signed plot data."""

    finite = np.abs(values[np.isfinite(values)])
    if not finite.size:
        return 1.0
    return max(float(np.max(finite)) * 0.01, np.finfo(np.float64).tiny)


def zoom_limits(
    limits: tuple[float, float],
    cursor: float,
    scale: float,
) -> tuple[float, float]:
    """Scale display limits around a pointer without changing scientific state."""

    lower, upper = limits
    return (
        cursor - (cursor - lower) * scale,
        cursor + (upper - cursor) * scale,
    )


def clamped_axes_data_point(
    axes: Axes,
    display_point: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Clamp a display-space drag point to *axes* and return data/display pairs."""

    display_x = float(np.clip(display_point[0], axes.bbox.xmin, axes.bbox.xmax))
    display_y = float(np.clip(display_point[1], axes.bbox.ymin, axes.bbox.ymax))
    data_x, data_y = axes.transData.inverted().transform((display_x, display_y))
    return (float(data_x), float(data_y)), (display_x, display_y)


def create_empty_figure() -> Figure:
    """Create an empty scientific figure without placeholder analysis data."""
    return Figure(facecolor=SCIENTIFIC_BACKGROUND, layout="constrained")


class ScientificCanvas(FigureCanvasQTAgg):
    """Real embedded Matplotlib canvas reserved for scientific content."""

    def __init__(self) -> None:
        super().__init__(create_empty_figure())  # type: ignore[no-untyped-call]
        self._pointer_capture_active = False
        self.setObjectName("scientificCanvas")
        self.setMinimumSize(320, 240)
        self.figure.set_facecolor(SCIENTIFIC_BACKGROUND)

    @property
    def pointer_capture_active(self) -> bool:
        """Whether a canvas-owned pointer gesture is currently active."""

        return self._pointer_capture_active

    def begin_pointer_capture(self) -> None:
        """Own pointer delivery until the current scientific gesture ends."""

        self._pointer_capture_active = True
        if self.isVisible() and self.mouseGrabber() is not self:
            self.grabMouse()

    def end_pointer_capture(self) -> None:
        """Release pointer ownership after completion or cancellation."""

        self._pointer_capture_active = False
        if self.mouseGrabber() is self:
            self.releaseMouse()
