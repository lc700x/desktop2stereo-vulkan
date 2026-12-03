"""Screen crop coordinates shared by the XR handles and settings menu."""

from functools import lru_cache
import math

import numpy as np

from .screen_handles import exterior_handles_rgba

CROP_SIDES = ("left", "top", "right", "bottom")
MAX_CROP = 90.0  # Keep at least 10 percent of each source axis.


def crop_percent(value: object, opposite: float = 0.0) -> float:
    try:
        percent = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(0.0, MAX_CROP - opposite), max(0.0, percent)) if math.isfinite(percent) else 0.0


def crop_margin_steps(width: float, height: float, distance: float) -> tuple[int, int]:
    """Target depth of roughly three degrees, quantized for atlas reuse."""
    target = max(0.022, 2.0 * distance * math.tan(math.radians(1.5)))
    return tuple(max(5, math.ceil(64.0 * target / max(span, 0.001))) for span in (width, height))


def crop_handle_at(u: float, v: float, margins: tuple[int, int] = (8, 8)) -> tuple[int, ...]:
    """Find a handle in the exterior band of a bottom-origin screen hit."""
    pad_x, pad_y = (step / 64.0 for step in margins)
    x_edge = 0 if -pad_x <= u < 0.0 else 2 if 1.0 < u <= 1.0 + pad_x else None
    y_edge = 1 if 1.0 < v <= 1.0 + pad_y else 3 if -pad_y <= v < 0.0 else None
    # The straight arms extend along each side, but never capture rays inside the image.
    if y_edge is not None and x_edge is None:
        x_edge = 0 if 0.0 <= u <= 0.05 else 2 if 0.95 <= u <= 1.0 else None
    elif x_edge is not None and y_edge is None:
        y_edge = 1 if 0.95 <= v <= 1.0 else 3 if 0.0 <= v <= 0.05 else None
    if x_edge is not None and y_edge is not None:
        return x_edge, y_edge
    if x_edge is not None and abs(v - 0.5) <= max(0.17, pad_y * 0.5):
        return (x_edge,)
    if y_edge is not None and abs(u - 0.5) <= max(0.17, pad_x * 0.5):
        return (y_edge,)
    return ()


def drag_crop_edges(edges, sides, origin, current) -> tuple[float, float, float, float]:
    du = (current[0] - origin[0]) * 100.0
    dv = (current[1] - origin[1]) * 100.0
    deltas = (du, -dv, -du, dv)
    updated = list(edges)
    for side in sides:
        updated[side] = crop_percent(edges[side] + deltas[side], edges[(side + 2) % 4])
    return tuple(updated)


@lru_cache(maxsize=40)
def crop_handles_rgba(
    margins: tuple[int, int] = (8, 8), highlighted: tuple[int, ...] = (), grabbed: bool = False, *, aspect_steps: int = 57,
) -> np.ndarray:
    """A single cached transparent overlay avoids eight compositor layers."""
    return exterior_handles_rgba(margins, highlighted, grabbed, aspect_steps=aspect_steps, crop=True)
