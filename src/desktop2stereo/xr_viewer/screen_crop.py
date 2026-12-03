"""Screen crop coordinates shared by the XR handles and settings menu."""

from functools import lru_cache
import math

import numpy as np
from PIL import Image, ImageDraw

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
    margins: tuple[int, int] = (8, 8), highlighted: tuple[int, ...] = (), grabbed: bool = False,
) -> np.ndarray:
    """A single cached transparent overlay avoids eight compositor layers."""
    width, height = 384, 216
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    pad_x, pad_y = (step / 64.0 for step in margins)
    screen_x = width / (1.0 + 2.0 * pad_x)
    screen_y = height / (1.0 + 2.0 * pad_y)
    border_x, border_y = screen_x * pad_x, screen_y * pad_y
    left, right = border_x * 0.5, width - border_x * 0.5
    top, bottom = border_y * 0.5, height - border_y * 0.5
    draw.rectangle((left, top, right, bottom), outline=(214, 232, 255, 234), width=2)

    def handle(sides, x, y, w, h):
        color = (105, 243, 204) if grabbed else (136, 201, 255)
        fill = (*color, 255) if sides == highlighted else (244, 248, 255, 255)
        draw.rounded_rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2),
                               radius=4, fill=fill, outline=(34, 50, 69, 255), width=1)

    for side, x in ((0, left), (2, right)):
        handle((side,), x, height / 2, border_x * 0.7, max(border_y * 0.7, screen_y * 0.24))
    for side, y in ((1, top), (3, bottom)):
        handle((side,), width / 2, y, max(border_x * 0.7, screen_x * 0.24), border_y * 0.7)
    for x_side, x in ((0, left), (2, right)):
        for y_side, y in ((1, top), (3, bottom)):
            handle((x_side, y_side), x, y, border_x * 0.76, border_y * 0.76)
    return np.asarray(image)
