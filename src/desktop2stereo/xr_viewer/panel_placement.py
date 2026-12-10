"""Placement for recalling spatial panels; never run while the user merely turns their head."""

from math import isfinite, tan

import numpy as np

Rect = tuple[float, float, float, float]


def view_rect(fovs) -> Rect | None:
    """Get a common stereo view rectangle in tangent space."""
    try:
        bounds = [
            tuple(tan(float(getattr(fov, f"angle_{edge}"))) for edge in ("left", "down", "right", "up"))
            for fov in fovs
        ]
    except (AttributeError, TypeError, ValueError):
        return None
    if not bounds or not all(isfinite(value) for rect in bounds for value in rect):
        return None
    left, bottom, right, top = zip(*bounds, strict=True)
    result = max(left), max(bottom), min(right), min(top)
    return result if result[0] < result[2] and result[1] < result[3] else None


def panel_view_rect(head: np.ndarray, pose: np.ndarray, size: tuple[float, float]) -> Rect | None:
    """Project the world-space panel bounds onto the head's view plane."""
    width, height = size
    corners = pose[:3, 3] + (
        np.array(((-width, -height), (-width, height), (width, -height), (width, height))) * 0.5
    ) @ pose[:3, :2].T
    local = (corners - head[:3, 3]) @ head[:3, :3]
    depth = -local[:, 2]
    if not np.isfinite(local).all() or max(depth) <= 0.05:
        return None
    slopes = local[:, :2] / np.maximum(depth[:, None], 0.05)
    return (*slopes.min(axis=0), *slopes.max(axis=0))


def _overlap(a: Rect | None, b: Rect | None) -> float:
    if a is None or b is None:
        return 0.0
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def recall_panel(
    head: np.ndarray, view: Rect, pose: np.ndarray, size: tuple[float, float], *,
    occluder: Rect | None = None, prefer_below: bool | None = None, keep_visible: bool = True,
    min_visible_fraction: float = 0.0,
) -> np.ndarray:
    """Keep visible panels fixed. Recall hidden ones at their existing radius."""
    rect = panel_view_rect(head, pose, size)
    visible = _overlap(rect, view)
    if keep_visible and visible > 0.0 and visible / max(_overlap(rect, rect), 1e-9) >= min_visible_fraction:
        return pose
    origin = head[:3, 3]
    radius = float(np.linalg.norm(pose[:3, 3] - origin))
    if not isfinite(radius) or radius < 0.25:
        radius = 1.1
    left, bottom, right, top = view
    # Sample a bounded grid inside the real FOV. Prefer a fully visible panel,
    # then minimize overlap with the main screen rather than changing its size.
    best = None
    best_score = None
    for x_fraction in (0.5, 0.72, 0.28, 0.80, 0.20, 0.86, 0.14):
        for y_fraction in (0.5, 0.28, 0.12, 0.72, 0.88):
            direction = head[:3, :3] @ (
                left + x_fraction * (right - left), bottom + y_fraction * (top - bottom), -1.0,
            )
            direction /= np.linalg.norm(direction)
            normal = -direction
            right_axis = np.cross(head[:3, 1], normal)
            right_axis /= np.linalg.norm(right_axis)
            candidate = np.eye(4)
            candidate[:3, :3] = np.column_stack((right_axis, np.cross(normal, right_axis), normal))
            candidate[:3, 3] = origin + direction * radius
            rect = panel_view_rect(head, candidate, size)
            area = max(_overlap(rect, rect), 1e-9)
            visible = _overlap(rect, view)
            overlap = _overlap(rect, occluder)
            if prefer_below is True:
                preference = (x_fraction - 0.5) ** 2 + (y_fraction - 0.25) ** 2
                if rect is not None and occluder is not None:
                    preference += float(rect[3] > occluder[1])
                elif y_fraction >= 0.5:
                    preference += 1.0
            elif prefer_below is False:
                # Either side is preferable to covering the center of the screen.
                preference = (abs(x_fraction - 0.5) - 0.3) ** 2 + (y_fraction - 0.5) ** 2
                if rect is not None and occluder is not None:
                    preference += float(rect[0] < occluder[2] and rect[2] > occluder[0])
                elif abs(x_fraction - 0.5) < 0.2:
                    preference += 1.0
            else:
                preference = (x_fraction - 0.5) ** 2 + (y_fraction - 0.5) ** 2
            score = 2.0 * (1.0 - visible / area) + 3.0 * overlap / area + 0.1 * preference
            if best_score is None or score < best_score:
                best, best_score = candidate, score
    return best if best is not None else pose
