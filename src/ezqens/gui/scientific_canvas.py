"""Matplotlib-backed scientific canvas shell."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from math import isclose
from sys import platform
from typing import Literal

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backend_bases import DrawEvent, MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.cbook import CallbackRegistry
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.scale import SymmetricalLogTransform
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QMouseEvent, QShortcut
from PySide6.QtWidgets import QWidget

from ezqens.domain import QBins
from ezqens.fitting import FitResult, ModelEvaluation

SCIENTIFIC_BACKGROUND = "#ffffff"
SCIENTIFIC_MEASURED_COLOR = "#3a3a38"
SCIENTIFIC_MEASURED_ALPHA = 0.5
SCIENTIFIC_MARKER_DIAMETER_PX = 5.0
# Above the grid (1.5), with room for errorbar's marker offset (+0.1)
# below the lowest component curve (2).
SCIENTIFIC_MEASURED_ZORDER = 1.75
SCIENTIFIC_UNCERTAINTY_COLOR = "#727272"
SCIENTIFIC_FOCUS_COLOR = "#1c1c1b"
SCIENTIFIC_TOTAL_FIT_COLOR = "#f5c518"
SCIENTIFIC_FIT_LINEWIDTH_PX = 2.0
SCIENTIFIC_FIT_ZORDER = 7
SCIENTIFIC_COMPONENT_LINEWIDTH_PX = 1.8
SCIENTIFIC_PREVIEW_COLOR = "#b0b0ad"
SCIENTIFIC_COMPONENT_LINESTYLE = "--"
SCIENTIFIC_COMPONENT_ALPHA = 0.82
SCIENTIFIC_UNCERTAINTY_LINEWIDTH = 0.8
SCIENTIFIC_UNCERTAINTY_CAPSIZE = 1.5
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
SCIENTIFIC_RESIDUAL_COLOR = SCIENTIFIC_MEASURED_COLOR
SCIENTIFIC_RESIDUAL_LINEWIDTH_PX = 1.5
SCIENTIFIC_RESIDUAL_GUIDE_LINEWIDTH_PX = 0.9
SCIENTIFIC_RESIDUAL_ZERO_COLOR = "#9c9c9a"
SCIENTIFIC_RESIDUAL_GUIDE_COLOR = "#bdbdba"
SCIENTIFIC_RESIDUAL_GRID_COLOR = "#ededed"


def plot_points(axes: Axes, logical_pixels: float) -> float:
    """Convert logical on-screen pixels to points at the figure's current DPI."""

    figure = axes.figure
    return logical_pixels * 72 * figure.canvas.device_pixel_ratio / figure.dpi


def draw_measured_spectrum(
    axes: Axes,
    energy: np.ndarray,
    intensity: np.ndarray,
    uncertainty: np.ndarray,
    *,
    label: str | None = None,
    zorder: float = SCIENTIFIC_MEASURED_ZORDER,
) -> None:
    """Draw measured samples and their available uncertainties as discrete points."""

    axes.errorbar(
        energy,
        intensity,
        yerr=uncertainty if np.any(np.isfinite(uncertainty)) else None,
        fmt="o",
        markersize=plot_points(axes, SCIENTIFIC_MARKER_DIAMETER_PX),
        linestyle="none",
        alpha=SCIENTIFIC_MEASURED_ALPHA,
        color=SCIENTIFIC_MEASURED_COLOR,
        ecolor=SCIENTIFIC_MEASURED_COLOR,
        elinewidth=SCIENTIFIC_UNCERTAINTY_LINEWIDTH,
        capsize=SCIENTIFIC_UNCERTAINTY_CAPSIZE,
        label=label,
        zorder=zorder,
    )


def draw_standardized_residual(axes: Axes, result: FitResult | None) -> Line2D | None:
    """Draw the fit's residual and its visual reference lines."""

    line = None
    if result is not None:
        (line,) = axes.plot(
            result.evaluation.energy,
            result.standardized_residuals,
            scalex=False,
            color=SCIENTIFIC_RESIDUAL_COLOR,
            alpha=1.0,
            linewidth=plot_points(axes, SCIENTIFIC_RESIDUAL_LINEWIDTH_PX),
            marker="None",
            linestyle="-",
            label="Std. residual",
            zorder=3,
        )
    axes.axhline(
        0.0,
        color=SCIENTIFIC_RESIDUAL_ZERO_COLOR,
        linewidth=0.7,
        linestyle="-",
        label="_residual_zero_reference",
        zorder=2.2,
    )
    with rc_context({"lines.scale_dashes": False}):
        for guide in (-1.0, 1.0):
            axes.axhline(
                guide,
                color=SCIENTIFIC_RESIDUAL_GUIDE_COLOR,
                linewidth=plot_points(axes, SCIENTIFIC_RESIDUAL_GUIDE_LINEWIDTH_PX),
                linestyle=(0, (plot_points(axes, 6), plot_points(axes, 4))),
                label=f"_residual_{guide:+g}_reference",
                zorder=2,
            )
    axes.grid(True, color=SCIENTIFIC_RESIDUAL_GRID_COLOR, linewidth=0.5)
    return line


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


def spectrum_y_limits(
    axes: Axes,
    energy: np.ndarray,
    measured: np.ndarray,
    errors: np.ndarray,
    evaluations: Iterable[ModelEvaluation],
    *,
    x_limits: tuple[float, float],
) -> tuple[float, float] | None:
    """Frame retained measurements and fit curves within their measured support."""
    if not energy.size:
        return None
    measured_left, measured_right = energy.min(), energy.max()
    log_scale = axes.get_yscale() == "log"
    if log_scale:
        positive = measured > 0
        measured, energy, errors = (
            measured[positive],
            energy[positive],
            errors[positive],
        )
    values = [measured, measured - errors, measured + errors]
    for evaluation in evaluations:
        inside = (evaluation.energy >= measured_left) & (
            evaluation.energy <= measured_right
        )
        values.extend(
            curve[inside]
            for curve in (
                evaluation.total,
                evaluation.background,
                *(item.values for item in evaluation.component_curves),
            )
        )
    plotted = np.concatenate(values)
    plotted = plotted[np.isfinite(plotted)]
    floor = None
    if log_scale:
        plotted = plotted[plotted > 0]
        left, right = sorted(x_limits)
        in_view = measured[(energy >= left) & (energy <= right)]
        if in_view.size:
            typical_low = np.percentile(in_view, 10)
            floor = max(float(np.nextafter(0.0, 1.0)), float(typical_low) / 100)
    if not plotted.size:
        return None

    low, high = axes.yaxis.get_major_locator().nonsingular(
        max(float(plotted.min()), floor) if floor is not None else float(plotted.min()),
        float(plotted.max()),
    )
    transform = axes.yaxis.get_transform()
    bottom, top = transform.transform([low, high])
    margins = axes.margins()
    assert margins is not None
    padding = margins[1] * (top - bottom)
    lower, upper = transform.inverted().transform([bottom - padding, top + padding])
    return (
        float(lower)
        if np.isfinite(lower) and (not log_scale or lower > 0)
        else float(low),
        float(upper) if np.isfinite(upper) else float(high),
    )


def current_symlog_linthresh(axes: Axes | None) -> float | None:
    """Read the SymLog threshold from the displayed axis, if any."""
    transform = None if axes is None else axes.yaxis.get_transform()
    return (
        float(transform.linthresh)
        if isinstance(transform, SymmetricalLogTransform)
        else None
    )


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
        self.setObjectName("scientificCanvas")
        self.setMinimumSize(320, 240)
        self.figure.set_facecolor(SCIENTIFIC_BACKGROUND)
        self.gesture = CanvasGesture(self)

    @property
    def callbacks(self) -> CallbackRegistry:
        # Matplotlib stores the registry on the current Figure.
        registry = super().callbacks
        registry.exception_handler = _report_canvas_exception
        return registry

    def display_pixels(self, logical_pixels: float) -> float:
        """Scale a Qt logical distance to Matplotlib event coordinates."""

        return logical_pixels * self.device_pixel_ratio

    @property
    def pointer_capture_active(self) -> bool:
        """Whether a canvas-owned pointer gesture is currently active."""

        return self.gesture.active


def _report_canvas_exception(error: Exception) -> None:
    sys.excepthook(type(error), error, error.__traceback__)


@dataclass(frozen=True)
class _PaintedMapping:
    limits: tuple[tuple[float, float], tuple[float, float]]
    scales: tuple[str, str]
    pixel_bounds: tuple[float, float, float, float]
    canvas_size: tuple[int, int]
    pixel_ratios: tuple[float, float]

    def matches(self, other: _PaintedMapping | None) -> bool:
        return (
            other is not None
            and self.limits == other.limits
            and self.scales == other.scales
            and self.canvas_size == other.canvas_size
            and self.pixel_ratios == other.pixel_ratios
            # Constrained layout can round-trip the same bounds with FP noise.
            and all(
                isclose(old, new, rel_tol=0, abs_tol=1e-9)
                for old, new in zip(self.pixel_bounds, other.pixel_bounds, strict=True)
            )
        )


class CanvasGesture(QObject):
    """One left-button drag, under Qt's implicit grab, for one scientific canvas."""

    active_changed = Signal()

    def __init__(self, canvas: ScientificCanvas) -> None:
        super().__init__(canvas)
        self.canvas = canvas
        self._painted: dict[Axes, _PaintedMapping] = {}
        self._press: tuple[Axes, _PaintedMapping] | None = None
        self._cleanup: Callable[[], None] | None = None
        self._escape_cleanup: Callable[[], None] | None = None
        self._window: QWidget | None = None
        self._ignore_control_release = False
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), canvas)
        self._escape.setContext(Qt.ShortcutContext.WindowShortcut)
        self._escape.setEnabled(False)
        self._escape.activated.connect(self.escape)
        canvas.installEventFilter(self)
        # Register before any draw callback that adjusts layout for the next paint.
        canvas.mpl_connect("draw_event", self._record_paint)

    @property
    def active(self) -> bool:
        return self._cleanup is not None

    def _mapping(self, axes: Axes) -> _PaintedMapping:
        return _PaintedMapping(
            (axes.get_xlim(), axes.get_ylim()),
            (axes.get_xscale(), axes.get_yscale()),
            axes.bbox.bounds,
            (self.canvas.width(), self.canvas.height()),
            (self.canvas.device_pixel_ratio, self.canvas.devicePixelRatioF()),
        )

    def _record_paint(self, event: DrawEvent) -> None:
        if not event.canvas.is_saving():
            self._painted = {
                axes: self._mapping(axes) for axes in self.canvas.figure.axes
            }

    def forget_paint(self) -> None:
        self._painted.clear()

    def is_painted(self, axes: Axes) -> bool:
        painted = self._painted.get(axes)
        return (
            painted is not None
            and axes in self.canvas.figure.axes
            and painted.matches(self._mapping(axes))
        )

    def allows_press(self, event: MouseEvent) -> bool:
        """Ignore other buttons; recover a stale owner before a fresh left press."""

        if event.button is not MouseButton.LEFT:
            return False
        if self.active:
            qt_event = getattr(event, "guiEvent", None)
            if (
                platform == "darwin"
                and isinstance(qt_event, QMouseEvent)
                and qt_event.modifiers() & Qt.KeyboardModifier.MetaModifier
            ):
                self._ignore_control_release = True
                return False
            self.finish()
        return True

    def arm(
        self,
        axes: Axes,
        cleanup: Callable[[], None],
        *,
        policy: Literal["stable", "self-redrawing"] = "stable",
        escape_cleanup: Callable[[], None] | None = None,
    ) -> bool:
        """Start only on painted geometry, after the caller checked the press."""

        if self.active or not self.is_painted(axes):
            return False
        self._press = (axes, self._painted[axes]) if policy == "stable" else None
        self._cleanup = cleanup
        self._escape_cleanup = escape_cleanup
        self._window = self.canvas.window()
        self._window.installEventFilter(self)
        self._escape.setEnabled(True)
        self.active_changed.emit()
        return True

    def _mapping_valid(self) -> bool:
        if self._press is None:
            return True
        axes, pressed = self._press
        if self.is_painted(axes) and pressed.matches(self._painted.get(axes)):
            return True
        self.finish()
        return False

    def motion_ready(self, event: MouseEvent, axes: Axes | None) -> bool:
        """Cancel a lost owner; skip self-redrawing motions until after paint."""

        if not self.active:
            return False
        buttons = getattr(event, "buttons", None)
        if buttons is not None and MouseButton.LEFT not in buttons:
            self.finish()
            return False
        return self._mapping_valid() and axes is not None and self.is_painted(axes)

    def owns_release(self, event: MouseEvent) -> bool:
        if not self.active or event.button is not MouseButton.LEFT:
            return False
        if self._ignore_control_release:
            self._ignore_control_release = False
            return False
        return self._mapping_valid()

    def escape(self) -> None:
        """Cancel the drag with its Escape-specific cleanup when supplied."""

        if self._escape_cleanup is not None:
            self._cleanup = self._escape_cleanup
        self.finish()

    def finish(self) -> None:
        """Release transient ownership before restoring domain-specific feedback."""

        cleanup, self._cleanup = self._cleanup, None
        self._escape_cleanup = None
        if cleanup is None:
            return
        self._press = None
        self._ignore_control_release = False
        if self._window is not None:
            self._window.removeEventFilter(self)
            self._window = None
        self._escape.setEnabled(False)
        try:
            cleanup()
        finally:
            self.active_changed.emit()

    @contextmanager
    def cleanup_on_error(self) -> Iterator[None]:
        try:
            yield
        except Exception:
            with suppress(Exception):
                self.finish()
            raise

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        kind = event.type()
        if watched is self.canvas:
            if kind in {QEvent.Type.Resize, QEvent.Type.DevicePixelRatioChange}:
                self.forget_paint()
            if self.active and kind in {QEvent.Type.ContextMenu, QEvent.Type.Wheel}:
                return True
            if kind in {QEvent.Type.UngrabMouse, QEvent.Type.Hide, QEvent.Type.Close}:
                self.finish()
        elif watched is self._window and kind in {
            QEvent.Type.WindowDeactivate,
            QEvent.Type.WindowBlocked,
        }:
            self.finish()
        return super().eventFilter(watched, event)
