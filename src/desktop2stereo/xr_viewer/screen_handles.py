"""World-space window handles and pose math for OpenXR screens."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import numpy as np
from PIL import Image, ImageDraw

from .screen_crop import crop_handle_at

MOVE_HANDLE = (4,)
HIDE_DELAY_S = 0.23


def window_handle_at(u: float, v: float, margins: tuple[int, int]) -> tuple[int, ...]:
    pad_x, pad_y = (step / 64.0 for step in margins)
    if -2.0 * pad_y <= v < -pad_y and abs(u - 0.5) <= min(0.45, max(0.17, pad_x * 0.5)):
        return MOVE_HANDLE
    return crop_handle_at(u, v, margins)


def near_window_perimeter(u: float, v: float, margins: tuple[int, int]) -> bool:
    pad_x, pad_y = (step / 64.0 for step in margins)
    return (
        -pad_x * 1.35 <= u <= 1.0 + pad_x * 1.35
        and -pad_y * 2.25 <= v <= 1.0 + pad_y * 1.35
        and (min(u, 1.0 - u) <= 0.10 or min(v, 1.0 - v) <= 0.10)
    )


@dataclass(slots=True)
class ScreenHandleGrab:
    hand: int
    control: str
    handle: tuple[int, ...]
    screen: tuple
    origin: np.ndarray
    direction: np.ndarray
    reach: float
    resize_axis: np.ndarray

    def apply(self, origin: np.ndarray, direction: np.ndarray, head: np.ndarray) -> tuple:
        position, width, height, rotation = self.screen
        delta = (origin - self.origin) + (direction - self.direction) * self.reach
        if not np.all(np.isfinite(delta)):
            return self.screen
        if self.handle == MOVE_HANDLE:
            moved = np.asarray(position, dtype=np.float64) + delta
            # Keep the panel in front of the head along its initial depth axis.
            forward = np.asarray(position, dtype=np.float64) - head
            norm = float(np.linalg.norm(forward))
            if norm > 1e-6:
                forward /= norm
                depth = float(np.dot(moved - head, forward))
                moved += forward * max(0.3 - depth, 0.0)
            return tuple(map(float, moved)), width, height, rotation
        axis = self.resize_axis
        span_squared = float(np.dot(axis, axis))
        if span_squared <= 1e-9:
            return self.screen
        scale = 1.0 + float(np.dot(delta, axis)) / span_squared
        scale = min(max(scale, min(1.0, 0.3 / width)), max(4.0, 100.0 / width))
        return (position, width * scale, height * scale, rotation) if isfinite(scale) else self.screen


@lru_cache(maxsize=40)
def window_handles_rgba(margins: tuple[int, int], active: tuple[int, ...] = (), grabbed: bool = False):
    """Draw four corners and four edges plus a separate lower control bar."""
    width, height = 384, 216
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    pad_x, pad_y = (step / 64.0 for step in margins)
    w, h = width / (1.0 + 2.0 * pad_x), height / (1.0 + 3.0 * pad_y)
    px, py = pad_x * w, pad_y * h
    left, right = px * 0.5, width - px * 0.5
    top, bottom = py * 0.5, py * 1.5 + h
    cx, cy = width * 0.5, py + h * 0.5
    draw.rectangle((left, top, right, bottom), outline=(217, 232, 251, 175), width=2)

    def color_for(key):
        if key != active:
            return (246, 248, 255, 255)
        return (114, 241, 205, 255) if grabbed else (135, 199, 255, 255)

    def draw_handle(key, x, y, span_x, span_y):
        draw.rounded_rectangle(
            (x - span_x / 2, y - span_y / 2, x + span_x / 2, y + span_y / 2),
            radius=4, fill=color_for(key), outline=(35, 54, 77, 255), width=1,
        )

    for side, x in ((0, left), (2, right)):
        draw_handle((side,), x, cy, px * 0.52, max(h * 0.21, py * 0.7))
    for side, y in ((1, top), (3, bottom)):
        draw_handle((side,), cx, y, max(w * 0.21, px * 0.7), py * 0.52)
    for x_side, x in ((0, left), (2, right)):
        for y_side, y in ((1, top), (3, bottom)):
            dx = px * (0.36 if x_side == 0 else -0.36)
            dy = py * (0.36 if y_side == 1 else -0.36)
            stroke = max(3, round(min(px, py) * 0.22))
            points = [(x + dx, y), (x, y), (x, y + dy)]
            draw.line(points, fill=(35, 54, 77, 255), width=stroke + 2, joint="curve")
            draw.line(points, fill=color_for((x_side, y_side)), width=stroke, joint="curve")
    draw_handle(MOVE_HANDLE, cx, h + 2.5 * py, min(w * 0.9, max(w * 0.34, px)), py * 0.62)
    return np.asarray(image)
