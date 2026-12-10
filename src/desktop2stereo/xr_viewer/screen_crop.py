"""Screen crop coordinates shared by the XR handles and settings menu."""

import math
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from theme_tokens import MOONLIGHT_BLUE_COLORS

from .screen_handles import HANDLE_CACHE_ENTRIES, exterior_handles_rgba

CROP_SIDES = ("left", "top", "right", "bottom")
MAX_CROP = 90.0  # Keep at least 10 percent of each source axis.
CROP_ACTIONS = ("Reset", "Auto", "Confirm", "Cancel")
CROP_TOOLTIP_BAND_FACTOR = 0.65


def crop_action_at(u: float, v: float, margins: tuple[int, int]) -> str | None:
    pad = margins[1] / 64.0
    if -1.90 * pad <= v <= -1.10 * pad:
        for index, action in enumerate(CROP_ACTIONS):
            if abs(u - (0.23 + index * 0.18)) <= 0.08:
                return action
    return None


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


@lru_cache(maxsize=HANDLE_CACHE_ENTRIES)
def crop_handles_rgba(
    margins: tuple[int, int] = (8, 8), highlighted: tuple[int, ...] = (), grabbed: bool = False, *,
    aspect_steps: int = 57,
    toolbar: bool = False, hovered_action: str | None = None, lang: str = "EN",
) -> np.ndarray:
    """A single cached transparent overlay avoids eight compositor layers."""
    rgba = exterior_handles_rgba(margins, highlighted, grabbed, aspect_steps=aspect_steps, crop=True)
    if not toolbar:
        return rgba
    image = Image.fromarray(rgba)
    width, height = image.size
    px, py = (step / 64.0 for step in margins)
    panel_width = width / (1 + 2 * px)
    panel_height = height / (1 + 2 * py)
    band = max(1, ceil(panel_height * py))
    # Supersample the action row so the supplied artwork stays crisp.
    scale = 2
    tooltip_band = ceil(band * CROP_TOOLTIP_BAND_FACTOR)
    output = Image.new("RGBA", (width * scale, (height + band + tooltip_band) * scale))
    output.paste(image.resize((width * scale, height * scale), Image.Resampling.NEAREST))
    draw = ImageDraw.Draw(output)
    text_color = tuple(bytes.fromhex(MOONLIGHT_BLUE_COLORS["text_primary"][1:]))
    outline_color = tuple(bytes.fromhex(MOONLIGHT_BLUE_COLORS["primary_hover"][1:]))
    icon_color = tuple(bytes.fromhex(MOONLIGHT_BLUE_COLORS["primary_container"][1:]))
    with Image.open(Path(__file__).parent / "assets" / "crop_reset.png") as source:
        reset_mask = source.convert("RGBA").getchannel("A")
    for index, label in enumerate(CROP_ACTIONS):
        cx = (px + 0.23 + index * 0.18) * panel_width * scale
        cy = (height + band * 0.5) * scale
        half = 0.08 * panel_width * scale
        b = band * scale
        pill_w, pill_h = 2.0 * half, b * 0.8
        opacity = 104 if label != hovered_action else 192
        bounds = (cx-half, cy-b*.4, cx+half, cy+b*.4)
        draw.rounded_rectangle(bounds, radius=b*.35, fill=(*text_color, opacity))
        if label == hovered_action:
            draw.rounded_rectangle(bounds, radius=b*.35, outline=(*outline_color, 235), width=max(2, round(b*.06)))
        size = max(1, round(min(pill_w, pill_h) * 0.62))
        if label in {"Reset", "Auto"}:
            mask = reset_mask.resize((size, size), Image.Resampling.LANCZOS)
            output.paste((*icon_color, 255), (round(cx-size/2), round(cy-size/2)), mask)
            if label == "Auto":
                from .overlay_textures import load_overlay_font_for_text

                font = load_overlay_font_for_text(max(10, round(size * 0.45)), "A", bold=True)
                draw.text((cx, cy), "A", font=font, anchor="mm", fill=(*icon_color, 255))
        else:
            stroke = max(2, round(size * 0.12))
            extent = size * 0.34
            if label == "Confirm":
                points = ((cx-extent, cy), (cx-extent*.27, cy+extent*.65), (cx+extent, cy-extent*.65))
                draw.line(points, fill=(*icon_color, 255), width=stroke, joint="curve")
            else:
                points = ((cx-extent*.72, cy-extent*.72), (cx+extent*.72, cy+extent*.72))
                draw.line(points, fill=(*icon_color, 255), width=stroke)
                draw.line(((cx+extent*.72, cy-extent*.72), (cx-extent*.72, cy+extent*.72)),
                          fill=(*icon_color, 255), width=stroke)

    if hovered_action in CROP_ACTIONS:
        from .overlay_textures import load_overlay_font_for_text

        translations = {
            "Reset": ("重置", "Reset"), "Auto": ("自动", "Auto"),
            "Confirm": ("确认", "Confirm"), "Cancel": ("取消", "Cancel"),
        }
        label = translations[hovered_action][0 if str(lang).upper().startswith("CN") else 1]
        index = CROP_ACTIONS.index(hovered_action)
        cx = (px + 0.23 + index * 0.18) * panel_width * scale
        cy = (height + band + tooltip_band * 0.48) * scale
        font = load_overlay_font_for_text(max(14, round(tooltip_band * scale * 0.52)), label)
        bbox = draw.textbbox((cx, cy), label, font=font, anchor="mm")
        padding = max(3, round(tooltip_band * scale * 0.12))
        draw.rounded_rectangle((bbox[0]-padding, bbox[1]-padding, bbox[2]+padding, bbox[3]+padding),
                               radius=padding, fill=(9, 26, 50, 235))
        draw.text((cx, cy), label, anchor="mm", font=font, fill=(245, 250, 255, 255))
    return np.asarray(output.resize((width, height), Image.Resampling.BOX))
