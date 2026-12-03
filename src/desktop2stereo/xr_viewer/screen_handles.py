"""World-space window handles and pose math for OpenXR screens."""

from dataclasses import dataclass
from functools import lru_cache
from math import asin, atan2, cos, degrees, isfinite, radians, sin

import numpy as np
from PIL import Image, ImageDraw

MOVE_HANDLE = (4,)
HIDE_DELAY_S = 0.23
_BAR_DROP = 0.13
_BAR_WIDTH = 0.16


def _window_corner_metrics(margins: tuple[int, int], aspect: float) -> tuple[float, float]:
    pad_x, pad_y = (step / 64.0 for step in margins)
    size = min(1.0, pad_x * aspect / 0.09, pad_y / 0.09)
    return 0.035 * size, size


def window_move_handle_at(u: float, v: float, margins: tuple[int, int]) -> bool:
    pad_x, pad_y = (step / 64.0 for step in margins)
    return (
        -2.0 * pad_y <= v < -0.032
        and abs(v + _BAR_DROP) <= max(0.05, pad_y * 0.5)
        and abs(u - 0.5) <= min(0.45, max(_BAR_WIDTH * 0.75, pad_x * 0.5))
    )


def window_handle_at(u: float, v: float, margins: tuple[int, int], *, aspect_steps: int = 57) -> tuple[int, ...]:
    if window_move_handle_at(u, v, margins):
        return MOVE_HANDLE
    pad_x, pad_y = (step / 64.0 for step in margins)
    aspect = max(1, aspect_steps) / 32.0
    gap, _ = _window_corner_metrics(margins, aspect)
    min_x, min_y = gap / (2.0 * aspect), gap * 0.5
    x = 0 if -pad_x <= u <= -min_x else 2 if 1.0 + min_x <= u <= 1.0 + pad_x else None
    y = 1 if 1.0 + min_y <= v <= 1.0 + pad_y else 3 if -pad_y <= v <= -min_y else None
    return (x, y) if x is not None and y is not None else ()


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
    keyboard: bool = False
    resize_normal: np.ndarray | None = None

    def apply(self, origin: np.ndarray, direction: np.ndarray, head: np.ndarray | None) -> tuple:
        position, width, height, rotation = self.screen
        anchor = self.origin + self.direction * self.reach
        reach = self.reach
        if self.handle != MOVE_HANDLE and self.resize_normal is not None:
            denominator = float(np.dot(self.resize_normal, direction))
            if abs(denominator) < 1e-5:
                return self.screen
            reach = float(np.dot(self.resize_normal, anchor - origin)) / denominator
            if not isfinite(reach) or reach < 0.03:
                return self.screen
        delta = origin + direction * reach - anchor
        if not np.all(np.isfinite(delta)):
            return self.screen
        if self.handle == MOVE_HANDLE:
            moved = np.asarray(position, dtype=np.float64) + delta
            if not self.keyboard and head is not None:
                radius = float(np.linalg.norm(np.asarray(position) - head))
                radial = moved - head
                length = float(np.linalg.norm(radial))
                if radius <= 1e-6 or length <= 1e-6 or float(np.dot(delta, delta)) < 1e-12:
                    return self.screen
                unit = radial / length
                moved = head + unit * radius
                if float(np.linalg.norm(moved - position)) < 1e-6:
                    return self.screen
                x, y, z = unit
                rotation = (degrees(atan2(-x, -z)), degrees(asin(max(-1.0, min(1.0, y)))), rotation[2])
                return tuple(map(float, moved)), width, height, rotation
            # Keep the panel in front of the head along its initial depth axis.
            head = np.zeros(3) if head is None else head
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
def window_handles_rgba(
    margins: tuple[int, int], active: tuple[int, ...] = (), grabbed: bool = False, *, aspect_steps: int = 57,
    move_only: bool = False,
) -> np.ndarray:
    """Render the Meta Windows resize arcs and display bar."""
    return exterior_handles_rgba(margins, active, grabbed, aspect_steps=aspect_steps, crop=False, move_only=move_only)


def exterior_handles_rgba(
    margins: tuple[int, int], active: tuple[int, ...], grabbed: bool, *, aspect_steps: int, crop: bool,
    move_only: bool = False,
) -> np.ndarray:
    """Share the window-handle styling without showing move and crop controls together."""
    # Supersample thin white marks before the atlas is mapped to world space.
    width, height = 1152, 648
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    pad_x, pad_y = (step / 64.0 for step in margins)
    w, h = width / (1.0 + 2.0 * pad_x), height / (1.0 + (2.0 if crop else 3.0) * pad_y)
    px, py = pad_x * w, pad_y * h
    # Express the glyphs in panel-height units so strokes stay round even
    # when the panel aspect and the fixed atlas aspect differ.
    aspect = max(1, aspect_steps) / 32.0
    unit_x, unit_y = w / aspect, h
    size = min(1.0, pad_x * aspect / 0.055, pad_y / 0.055)
    corner_gap, corner_size = _window_corner_metrics(margins, aspect)
    stroke_x, stroke_y = 0.006 * unit_x * size, 0.006 * unit_y * size

    def color_for(key):
        if key != active:
            return (255, 255, 255, 112)
        return (255, 255, 255, 255) if grabbed else (247, 250, 255, 232)

    def emphasis_for(key):
        return (1.55 if grabbed else 1.25) if key == active else 1.0

    def pill(key, x, y, rx, ry, straight_x, straight_y):
        color = color_for(key)
        if straight_y:
            draw.rectangle((x - rx, y - straight_y, x + rx, y + straight_y), fill=color)
        else:
            draw.rectangle((x - straight_x, y - ry, x + straight_x, y + ry), fill=color)
        for sign in (-1, 1):
            xx, yy = x + sign * straight_x, y + sign * straight_y
            draw.ellipse((xx - rx, yy - ry, xx + rx, yy + ry), fill=color)

    corner_sides = () if move_only else ((0, px, -1), (2, width - px, 1))
    for x_side, x, sx in corner_sides:
        for y_side, y, sy in ((1, py, -1), (3, py + h, 1)):
            key = (x_side, y_side)
            center = 0.020 * size if crop else corner_gap
            center_x = x + sx * unit_x * center
            center_y = y + sy * unit_y * center
            radius = 0.020 * size if crop else corner_gap
            emphasis = emphasis_for(key)
            s = size if crop else corner_size
            rx, ry = 0.006 * unit_x * s * emphasis, 0.006 * unit_y * s * emphasis
            if crop:
                # Straight arms and a rounded 90-degree bend distinguish crop from resize.
                arm_x, arm_y = 0.022 * size * unit_x, 0.022 * size * unit_y
                pill(key, center_x - sx * arm_x, center_y + sy * radius * unit_y, rx, ry, arm_x, 0.0)
                pill(key, center_x + sx * radius * unit_x, center_y - sy * arm_y, rx, ry, 0.0, arm_y)
            for degree in (range(91) if crop else range(17, 74)):
                angle = radians(degree)
                xx = center_x + sx * unit_x * radius * cos(angle)
                yy = center_y + sy * unit_y * radius * sin(angle)
                draw.ellipse((xx - rx, yy - ry, xx + rx, yy + ry), fill=color_for(key))

    if crop:
        # Mutually independent edge controls; keep each pill wholly in its hit band.
        gap = 0.027 * size
        for side, x in ((0, px - unit_x * gap), (2, width - px + unit_x * gap)):
            key = (side,)
            rx, ry = stroke_x * emphasis_for(key), stroke_y * emphasis_for(key)
            pill(key, x, height * 0.5, rx, ry, 0.0, 0.08 * unit_y - ry)
        for side, y in ((1, py - unit_y * gap), (3, height - py + unit_y * gap)):
            key = (side,)
            rx, ry = stroke_x * emphasis_for(key), stroke_y * emphasis_for(key)
            pill(key, width * 0.5, y, rx, ry, min(0.08 * unit_x, 0.16 * w) - rx, 0.0)
    else:
        active_radius = 0.0095 if grabbed else 0.008
        ry = h * (active_radius if active == MOVE_HANDLE else 0.007)
        rx = unit_x * ry / unit_y
        pill(MOVE_HANDLE, width * 0.5, py + h * (1.0 + _BAR_DROP), rx, ry, w * _BAR_WIDTH * 0.5 - rx, 0.0)
    return np.asarray(image.resize((384, 216), Image.Resampling.LANCZOS))
