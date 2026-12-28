"""World-space window handles and pose math for OpenXR screens."""

from dataclasses import dataclass
from functools import lru_cache
from math import asin, atan2, ceil, cos, degrees, floor, isfinite, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from theme_tokens import MOONLIGHT_BLUE_COLORS

MOVE_HANDLE = (4,)
CROP_BUTTON = (5,)
KEYBOARD_BUTTON = (6,)
SOFT_EDGE_BUTTON = (7,)
GLOW_BUTTON = (8,)
PASSTHROUGH_BUTTON = (9,)
CURVED_SCREEN_BUTTON = (10,)
SETTINGS_BUTTON = (11,)
DEPTH_BUTTON = (12,)
SEAT_BUTTON = (13,)
HIDE_DELAY_S = 0.23
_BAR_DROP = 0.13
_SCREEN_BUTTON_DROP = 0.24
_BAR_WIDTH = 0.16
_CROP_BUTTON_RADIUS = 0.038
_SCREEN_BUTTONS = (
    KEYBOARD_BUTTON,
    DEPTH_BUTTON,
    GLOW_BUTTON,
    SOFT_EDGE_BUTTON,
    CURVED_SCREEN_BUTTON,
    CROP_BUTTON,
    SEAT_BUTTON,
    PASSTHROUGH_BUTTON,
    SETTINGS_BUTTON,
)

# Virtual Desktop-style navigation stays in the wearer's lower field of view,
# independently of the virtual screen. The closed state is a small discoverable
# hotspot; the open state is a wider circular rail with 64 px touch targets.
NAVIGATION_TEXTURE_SIZE = (1152, 256)
NAVIGATION_HOTSPOT_TEXTURE_SIZE = (192, 192)
NAVIGATION_WORLD_SIZE = (0.92, 0.2044)
NAVIGATION_HOTSPOT_WORLD_SIZE = (0.12, 0.12)
NAVIGATION_ICON_SIZE = 72
NAVIGATION_HIT_RADIUS = 58
_NAVIGATION_RAIL_LEFT = 122
_NAVIGATION_RAIL_RIGHT = 1030
_NAVIGATION_RAIL_CENTER_Y = 145
_NAVIGATION_RAIL_END_LIFT = 0
# Slider mode of the same rail: icon, minus, track, plus, value, done.
_NAVIGATION_SLIDER_ICON_X = 112
_NAVIGATION_SLIDER_MINUS_X = 224
_NAVIGATION_SLIDER_TRACK_X = (306, 822)
_NAVIGATION_SLIDER_PLUS_X = 896
_NAVIGATION_SLIDER_VALUE_X = 978
_NAVIGATION_SLIDER_DONE_X = 1064
NAVIGATION_SLIDER_TRACK = tuple(x / NAVIGATION_TEXTURE_SIZE[0] for x in _NAVIGATION_SLIDER_TRACK_X)


def _navigation_button_pixels() -> tuple[tuple[tuple[int, ...], float, float], ...]:
    count = len(_SCREEN_BUTTONS)
    middle = (count - 1) * 0.5
    result = []
    for index, key in enumerate(_SCREEN_BUTTONS):
        fraction = index / max(1, count - 1)
        x = _NAVIGATION_RAIL_LEFT + fraction * (_NAVIGATION_RAIL_RIGHT - _NAVIGATION_RAIL_LEFT)
        normalized = (index - middle) / max(1.0, middle)
        y = _NAVIGATION_RAIL_CENTER_Y - _NAVIGATION_RAIL_END_LIFT * normalized * normalized
        result.append((key, x, y))
    return tuple(result)


def navigation_bar_button_centers() -> tuple[tuple[tuple[int, ...], float, float], ...]:
    """Return fixed rail centres as bottom-origin panel UV coordinates."""
    width, height = NAVIGATION_TEXTURE_SIZE
    return tuple(
        (key, x / width, 1.0 - y / height)
        for key, x, y in _navigation_button_pixels()
    )


def navigation_button_at(u: float, v: float) -> tuple[int, ...]:
    """Hit-test the open circular navigation rail."""
    width, height = NAVIGATION_TEXTURE_SIZE
    px, py = float(u) * width, (1.0 - float(v)) * height
    return next((
        key for key, center_u, center_v in navigation_bar_button_centers()
        if (px - center_u * width) ** 2 + (py - (1.0 - center_v) * height) ** 2
        <= NAVIGATION_HIT_RADIUS ** 2
    ), ())


def navigation_hotspot_at(u: float, v: float) -> bool:
    """Return whether a ray landed on the closed-state reveal cursor."""
    return (float(u) - 0.5) ** 2 + (float(v) - 0.5) ** 2 <= 0.22 ** 2


def _screen_button_centers(aspect_steps: int) -> tuple[tuple[tuple[int, ...], float], ...]:
    aspect = max(1, aspect_steps) / 32.0
    radius = min(_CROP_BUTTON_RADIUS, 0.04 * aspect)
    spacing = 2.0 * radius / aspect
    middle = (len(_SCREEN_BUTTONS) - 1) * 0.5
    return tuple(
        (key, 0.5 + (index - middle) * spacing)
        for index, key in enumerate(_SCREEN_BUTTONS)
    )



def screen_button_at(u: float, v: float, aspect_steps: int) -> tuple[int, ...]:
    aspect = max(1, aspect_steps) / 32.0
    radius = min(_CROP_BUTTON_RADIUS, 0.04 * aspect)
    return next((
        key for key, center in _screen_button_centers(aspect_steps)
        if ((u - center) * aspect) ** 2 + (v + _SCREEN_BUTTON_DROP) ** 2 <= radius ** 2
    ), ())
# Dragging the display bar pushes the panel along the head ray, so the drag has
# to respect the same viewing range as grip + stick up/down: the panel never
# crosses the near clamp and never runs past the settings slider's far end.
MIN_SCREEN_DISTANCE = 0.3
MAX_SCREEN_DISTANCE = 20.0
# Position-based depth acceleration: precise near the grab origin, bounded
# gain for longer pulls. Integrating the gain keeps motion continuous and
# independent of frame rate; a stationary hand never causes further travel.
RADIAL_GAIN_START = 1.0
RADIAL_GAIN_MAX = 6.0
RADIAL_RAMP_DISTANCE = 0.30


def radial_drag_gain(travel: float) -> float:
    """Return depth gain, ramping from 1x to 6x over 30 cm."""
    fraction = min(abs(float(travel)) / RADIAL_RAMP_DISTANCE, 1.0)
    return RADIAL_GAIN_START + (RADIAL_GAIN_MAX - RADIAL_GAIN_START) * fraction


def accelerated_drag_distance(travel: float) -> float:
    """Integrate depth gain so pushing and returning are reversible."""
    travel = float(travel)
    distance = abs(travel)
    ramp = min(distance, RADIAL_RAMP_DISTANCE)
    result = RADIAL_GAIN_START * ramp
    result += (RADIAL_GAIN_MAX - RADIAL_GAIN_START) * ramp * ramp / (2 * RADIAL_RAMP_DISTANCE)
    result += RADIAL_GAIN_MAX * max(0.0, distance - RADIAL_RAMP_DISTANCE)
    return -result if travel < 0.0 else result


def accelerated_radial_step(previous_travel: float, step: float) -> float:
    """Return the frame-independent difference along the depth curve."""
    return accelerated_drag_distance(previous_travel + step) - accelerated_drag_distance(previous_travel)


# A stroke is 0.55% of the panel width, so the original 384x216 atlas held one
# handle line in about one texel: the compositor could only ever render a soft
# grey smear. Bake the same geometry on a 4x grid, where the default 2.4 m
# screen viewed from 2 m maps about one texel to one eye pixel.
HANDLE_ATLAS_SCALE = 4
_HANDLE_ATLAS = (384 * HANDLE_ATLAS_SCALE, 216 * HANDLE_ATLAS_SCALE)
# Each mark is rasterized on its own tile instead of on the whole atlas. A full
# supersampled canvas costs milliseconds per redraw, while the marks cover only
# a few percent of the atlas.
_HANDLE_SUPERSAMPLE = 4
# One cached atlas is ~5 MB and the interactive working set is only a handful
# of hover, grab and margin states.
HANDLE_CACHE_ENTRIES = 8


def handle_atlas_size() -> tuple[int, int]:
    """Return the (width, height) shared by every handle texture."""
    return _HANDLE_ATLAS


def _window_corner_metrics(margins: tuple[int, int], aspect: float) -> tuple[float, float, float]:
    pad_x, pad_y = (step / 64.0 for step in margins)
    room = min(pad_x * aspect, pad_y)
    size = min(1.0, room / 0.09)
    gap = 0.035 * size
    return gap, min(0.064 * size, room - gap - 0.011 * size), size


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
    gap, radius, _ = _window_corner_metrics(margins, aspect)
    min_x, min_y = gap * 0.75 / aspect, gap * 0.75
    x = 0 if -pad_x <= u <= -min_x else 2 if 1.0 + min_x <= u <= 1.0 + pad_x else None
    y = 1 if 1.0 + min_y <= v <= 1.0 + pad_y else 3 if -pad_y <= v <= -min_y else None
    if x is None or y is None:
        return ()
    # Don't highlight the resize arc until the ray leaves the visual gap.
    dx = max(0.0, max(-u, u - 1.0) * aspect - gap)
    dy = max(0.0, max(-v, v - 1.0) - gap)
    return (x, y) if dx * dx + dy * dy >= (radius * 0.5) ** 2 else ()


def near_window_perimeter(u: float, v: float, margins: tuple[int, int]) -> bool:
    pad_x, pad_y = (step / 64.0 for step in margins)
    return (
        -pad_x * 1.35 <= u <= 1.0 + pad_x * 1.35
        and -pad_y * 2.25 <= v <= 1.0 + pad_y * 1.35
        and (min(u, 1.0 - u) <= 0.10 or min(v, 1.0 - v) <= 0.10)
    )


def window_corner_near(u: float, v: float, margins: tuple[int, int]) -> tuple[int, ...]:
    """Reveal only the corner nearest the ray, without enlarging its grab target."""
    pad_x, pad_y = (step / 64.0 for step in margins)
    x = 0 if -1.35 * pad_x <= u <= 0.055 else 2 if 0.945 <= u <= 1.0 + 1.35 * pad_x else None
    y = 1 if 0.945 <= v <= 1.0 + 1.35 * pad_y else 3 if -1.35 * pad_y <= v <= 0.055 else None
    return (x, y) if x is not None and y is not None else ()


def window_edge_gap_at(
    u: float, v: float, margins: tuple[int, int], *, aspect_steps: int = 57,
) -> bool:
    """Allow a cursor in the narrow exterior gap, without making it a drag target."""
    aspect = max(1, aspect_steps) / 32.0
    pad_x, pad_y = (step / 64.0 for step in margins)
    gap_x, gap_y = min(0.067 / aspect, pad_x), min(0.067, pad_y)
    return (
        (0.0 < max(-u, u - 1.0) <= gap_x and -gap_y <= v <= 1.0 + gap_y)
        or (0.0 < max(-v, v - 1.0) <= gap_y and -gap_x <= u <= 1.0 + gap_x)
        or (-2.0 * pad_y <= v < 0.0 and abs(u - 0.5) <= _BAR_WIDTH * 0.75)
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
    base_position: np.ndarray | None = None
    base_radius: float | None = None
    grab_axis: np.ndarray | None = None
    # The settings panel follows the physical grip pose while its bottom bar
    # is held. Store the matching grip origin here so the screen and keyboard
    # bars use the same constrained, one-to-one translation path.
    grip_start_position: np.ndarray | None = None
    grip_start_rotation: np.ndarray | None = None
    # How depth is read (hand-to-head radius or travel along the view), chosen
    # once per grab: the two disagree, so switching mid-drag jumps the panel.
    radial_hand: bool | None = None

    def apply(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        head: np.ndarray | None,
        *,
        grip_position: np.ndarray | None = None,
        grip_rotation: np.ndarray | None = None,
    ) -> tuple:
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
            # Angular movement and radial movement have separate references.
            # Rotating a distant panel about the controller traces an arc; its
            # chord must never be interpreted as an accelerated depth gesture.
            position_vec = np.asarray(position, dtype=np.float64)
            if self.base_position is None:
                self.base_position = position_vec.copy()
            base = self.base_position
            translation = np.asarray(origin, dtype=np.float64) - self.origin
            motion_delta = delta
            rotation_delta = None
            if grip_position is not None and self.grip_start_position is not None:
                translation = np.asarray(grip_position, dtype=np.float64) - self.grip_start_position
                motion_delta = translation.copy()
                if grip_rotation is not None and self.grip_start_rotation is not None:
                    relative = base - self.grip_start_position
                    rotation_delta = np.asarray(grip_rotation) @ self.grip_start_rotation.T
                    motion_delta += rotation_delta @ relative - relative
            if not np.all(np.isfinite(motion_delta)):
                return self.screen
            if head is not None:
                head_vec = np.asarray(head, dtype=np.float64)
                radial = base - head_vec
                base_length = float(np.linalg.norm(radial))
                if base_length <= 1e-6:
                    return self.screen
                if self.base_radius is None:
                    self.base_radius = base_length
                if self.grab_axis is None:
                    self.grab_axis = radial / base_length
                if self.radial_hand is None and grip_position is not None and self.grip_start_position is not None:
                    self.radial_hand = float(np.dot(self.grip_start_position - head_vec, self.grab_axis)) > 1e-6
                if self.radial_hand and grip_position is not None:
                    # Polar hand radius is unchanged by a sweep around the head.
                    travel = float(np.linalg.norm(np.asarray(grip_position) - head_vec)) - float(
                        np.linalg.norm(self.grip_start_position - head_vec)
                    )
                else:
                    # Aim-only fallback: wrist rotation changes angles, whereas
                    # translation along the initial viewing axis changes depth.
                    travel = float(np.dot(translation, self.grab_axis))
                # A panel already past the far limit (a keyboard under a 20 m
                # screen) may not go further, but grabbing it must not pull it in.
                radius = min(
                    max(MAX_SCREEN_DISTANCE, self.base_radius),
                    max(MIN_SCREEN_DISTANCE, self.base_radius + accelerated_drag_distance(travel)),
                )
                if rotation_delta is not None:
                    rotated_radial = rotation_delta @ radial
                    rotated_axis = rotated_radial / base_length
                    hand_radial = self.grip_start_position - head_vec
                    residual = translation - (rotation_delta @ hand_radial - hand_radial)
                    angular = rotated_radial + residual - rotated_axis * float(np.dot(residual, rotated_axis))
                else:
                    angular = radial + motion_delta - self.grab_axis * float(np.dot(translation, self.grab_axis))
                angular_length = float(np.linalg.norm(angular))
                unit = angular / angular_length if angular_length > 1e-6 else self.grab_axis
                moved = head_vec + unit * radius
                if not self.keyboard:
                    x, y, z = unit
                    rotation = (degrees(atan2(-x, -z)), degrees(asin(max(-1.0, min(1.0, y)))), rotation[2])
            else:
                # Until head tracking is available, retain Cartesian dragging.
                normal = self.resize_normal
                if normal is None or float(np.linalg.norm(normal)) <= 1e-6:
                    moved = base + motion_delta
                else:
                    normal = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
                    travel = float(np.dot(translation, normal))
                    moved = base + motion_delta + normal * (accelerated_drag_distance(travel) - travel)
            return tuple(map(float, moved)), width, height, rotation
        axis = self.resize_axis
        span_squared = float(np.dot(axis, axis))
        if span_squared <= 1e-9:
            return self.screen
        scale = 1.0 + float(np.dot(delta, axis)) / span_squared
        scale = min(max(scale, min(1.0, 0.3 / width)), max(4.0, 100.0 / width))
        return (position, width * scale, height * scale, rotation) if isfinite(scale) else self.screen


@lru_cache(maxsize=HANDLE_CACHE_ENTRIES)
def window_handles_rgba(
    margins: tuple[int, int], active: tuple[int, ...] = (), grabbed: bool = False, *, aspect_steps: int = 57,
    visible_corners: tuple[tuple[int, ...], ...] = (), stroke_scale: float = 1.0,
    crop_button: bool = False,
    show_bar: bool = True,
    enabled_buttons: tuple[tuple[int, ...], ...] = (),
    tooltip: str = "",
) -> np.ndarray:
    """Render the Meta Windows resize arcs and display bar."""
    return exterior_handles_rgba(
        margins, active, grabbed, aspect_steps=aspect_steps, crop=False,
        visible_corners=visible_corners, stroke_scale=stroke_scale, crop_button=crop_button, show_bar=show_bar,
        enabled_buttons=enabled_buttons, tooltip=tooltip,
    )


def _atlas_tile(bounds: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """Clip one canvas-space mark box to whole supersampled tiles."""
    x0, y0, x1, y1 = bounds
    left = max(0, floor(x0 / _HANDLE_SUPERSAMPLE) * _HANDLE_SUPERSAMPLE)
    top = max(0, floor(y0 / _HANDLE_SUPERSAMPLE) * _HANDLE_SUPERSAMPLE)
    right = min(width, ceil(x1 / _HANDLE_SUPERSAMPLE) * _HANDLE_SUPERSAMPLE)
    bottom = min(height, ceil(y1 / _HANDLE_SUPERSAMPLE) * _HANDLE_SUPERSAMPLE)
    return left, top, max(left, right), max(top, bottom)


def _pill(
    painter: ImageDraw.ImageDraw, ox: float, oy: float, x: float, y: float, rx: float, ry: float,
    straight_x: float, straight_y: float, opacity: int,
) -> None:
    """Draw a rounded stroke whose straight run is centered on (x, y)."""
    x, y = x - ox, y - oy
    if straight_y:
        painter.rectangle((x - rx, y - straight_y, x + rx, y + straight_y), fill=opacity)
    else:
        painter.rectangle((x - straight_x, y - ry, x + straight_x, y + ry), fill=opacity)
    for sign in (-1, 1):
        xx, yy = x + sign * straight_x, y + sign * straight_y
        painter.ellipse((xx - rx, yy - ry, xx + rx, yy + ry), fill=opacity)


@lru_cache(maxsize=16)
def _navigation_icon_mask(key: tuple[int, ...]) -> Image.Image:
    """Author on Meta's 192 px grid; holes reveal the actual button surface."""
    mask = Image.new("L", (192, 192))
    draw = ImageDraw.Draw(mask)

    def points(coords):
        return [(8 * x, 8 * y) for x, y in coords]

    def stroke(coords, weight=2.0):
        path = points(coords)
        draw.line(path, fill=255, width=round(weight * 8), joint="curve")
        radius = weight * 4
        for x, y in path:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    def rect(bounds, radius, fill=255):
        draw.rounded_rectangle(tuple(8 * n for n in bounds), radius=8 * radius, fill=fill)

    if key == KEYBOARD_BUTTON:
        rect((2, 5, 22, 19), 2)
        for y in (8, 11):
            for x in (5, 8.5, 12, 15.5, 19):
                rect((x - 0.8, y - 0.7, x + 0.8, y + 0.7), 0.25, 0)
        rect((6, 14, 18, 16), 0.6, 0)
    elif key == PASSTHROUGH_BUTTON:
        with Image.open(Path(__file__).parent / "assets" / "passthrough.png") as source:
            mask = source.convert("RGBA").getchannel("A").resize((192, 192), Image.Resampling.LANCZOS)
    elif key == CROP_BUTTON:
        # Standard crossing crop arms, rather than four corners and an X.
        stroke(((6, 2.5), (6, 16), (7, 18), (21.5, 18)), 2.2)
        stroke(((2.5, 6), (17, 6), (18, 7), (18, 21.5)), 2.2)
    elif key == SOFT_EDGE_BUTTON:
        # The supplied centre-heavy dot field, with clear space between dots.
        for y in range(-2, 3):
            for x in range(-2, 3):
                distance = x * x + y * y
                if distance > 5:
                    continue
                radius = 2.0 if distance <= 1 else (1.45 if distance <= 2 else 0.7)
                cx, cy = 12 + x * 4.3, 12 + y * 4.3
                draw.ellipse(tuple(8 * n for n in (cx-radius, cy-radius, cx+radius, cy+radius)), fill=255)
    elif key == GLOW_BUTTON:
        star = []
        for index in range(65):
            angle = 2 * np.pi * index / 64
            # Concave sides form a smooth four-point sparkle.
            star.append((12 + 7 * cos(angle) ** 3, 12 + 7 * sin(angle) ** 3))
        draw.polygon(points(star), fill=255)
        for coords in (((12, 2), (12, 3)), ((12, 21), (12, 22)),
                       ((2, 12), (3, 12)), ((21, 12), (22, 12)),
                       ((4.5, 4.5), (5.2, 5.2)), ((18.8, 18.8), (19.5, 19.5)),
                       ((4.5, 19.5), (5.2, 18.8)), ((18.8, 5.2), (19.5, 4.5))):
            stroke(coords, 1.5)
    elif key == CURVED_SCREEN_BUTTON:
        upper = [(3 + i * 18 / 64, 5 + 2.3 * (1 - (2*i/64-1)**2)) for i in range(65)]
        lower = [(3 + i * 18 / 64, 19 - 2.3 * (1 - (2*i/64-1)**2)) for i in range(65)]
        stroke(upper + list(reversed(lower)) + [upper[0]], 1.9)
    elif key == SEAT_BUTTON:
        # User-supplied sofa reference, converted to a transparent alpha mask.
        with Image.open(Path(__file__).parent / "assets" / "sofa.png") as source:
            alpha = source.convert("RGBA").getchannel("A")
            target = 176
            scale = min(target / alpha.width, target / alpha.height)
            size = (max(1, round(alpha.width * scale)), max(1, round(alpha.height * scale)))
            alpha = alpha.resize(size, Image.Resampling.LANCZOS)
            mask = Image.new("L", (192, 192))
            mask.paste(alpha, ((192 - size[0]) // 2, (192 - size[1]) // 2))
    elif key == DEPTH_BUTTON:
        stroke(((12, 2), (21, 7), (21, 17), (12, 22), (3, 17), (3, 7), (12, 2)), 1.6)
        stroke(((3, 7), (12, 12), (21, 7)), 1.5)
        stroke(((12, 12), (12, 22)), 1.5)
    elif key == SETTINGS_BUTTON:
        gear = []
        for index in range(64):
            angle = 2 * np.pi * index / 64 - np.pi / 2
            radius = 9.5 if index % 8 in (1, 2, 3, 4) else 7.5
            gear.append((12 + radius * cos(angle), 12 + radius * sin(angle)))
        draw.polygon(points(gear), fill=255)
        draw.ellipse((8*8.6, 8*8.6, 8*15.4, 8*15.4), fill=0)
    return mask


def _theme_rgba(name: str, alpha: int = 255) -> tuple[int, int, int, int]:
    value = MOONLIGHT_BLUE_COLORS[name].lstrip("#")
    return tuple(bytes.fromhex(value)) + (int(alpha),)


def _navigation_shell(scale: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Start a rail canvas with the translucent Moonlight Blue glass housing."""
    width, height = NAVIGATION_TEXTURE_SIZE
    image = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    shell = (24 * scale, 48 * scale, (width - 24) * scale, (height - 14) * scale)
    draw.rounded_rectangle(
        (shell[0] + 3 * scale, shell[1] + 5 * scale, shell[2] + 3 * scale, shell[3] + 5 * scale),
        radius=88 * scale,
        fill=(0, 0, 0, 72),
    )
    draw.rounded_rectangle(
        shell,
        radius=88 * scale,
        fill=_theme_rgba("surface", 238),
        outline=_theme_rgba("primary_hover", 224),
        width=3 * scale,
    )
    return image, draw


def _navigation_label(draw: ImageDraw.ImageDraw, text: str, scale: int) -> None:
    """Draw the floating pill above the rail."""
    from .overlay_textures import load_overlay_font_for_text

    font = load_overlay_font_for_text(24 * scale, text)
    center_x = NAVIGATION_TEXTURE_SIZE[0] * scale * 0.5
    center_y = 25 * scale
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, anchor="mm")
    draw.rounded_rectangle(
        (center_x + left - 13 * scale, center_y + top - 6 * scale,
         center_x + right + 13 * scale, center_y + bottom + 6 * scale),
        radius=12 * scale,
        fill=_theme_rgba("surface_header", 246),
        outline=_theme_rgba("outline", 92),
        width=1 * scale,
    )
    draw.text((center_x, center_y), text, anchor="mm", font=font, fill=_theme_rgba("text_primary"))


def navigation_slider_at(u: float, v: float) -> str:
    """Hit-test the rail in slider mode: icon, minus, track, plus, done or nothing."""
    width, height = NAVIGATION_TEXTURE_SIZE
    px, py = float(u) * width, (1.0 - float(v)) * height
    dy = py - _NAVIGATION_RAIL_CENTER_Y
    for part, center in (
        ("icon", _NAVIGATION_SLIDER_ICON_X),
        ("minus", _NAVIGATION_SLIDER_MINUS_X),
        ("plus", _NAVIGATION_SLIDER_PLUS_X),
        ("done", _NAVIGATION_SLIDER_DONE_X),
    ):
        if (px - center) ** 2 + dy * dy <= NAVIGATION_HIT_RADIUS ** 2:
            return part
    left, right = _NAVIGATION_SLIDER_TRACK_X
    # A little overshoot so both end values are easy to reach.
    return "track" if left - 20 <= px <= right + 20 and abs(dy) <= NAVIGATION_HIT_RADIUS else ""


@lru_cache(maxsize=8)
def navigation_slider_rgba(
    icon: tuple[int, ...],
    fraction: float,
    value_text: str,
    label: str,
    hovered: str = "",
    switch_on: bool | None = None,
) -> np.ndarray:
    """Render the rail as one horizontal slider for the long-pressed icon.

    With ``switch_on`` set, the icon is a switch: it sits on a button and turns
    90 degrees while on.
    """
    from .overlay_textures import load_overlay_font_for_text

    width, height = NAVIGATION_TEXTURE_SIZE
    scale = 2
    image, draw = _navigation_shell(scale)
    center_y = _NAVIGATION_RAIL_CENTER_Y * scale

    def circle(x: float, radius: float, fill, outline=None) -> None:
        draw.ellipse(
            ((x - radius) * scale, center_y - radius * scale, (x + radius) * scale, center_y + radius * scale),
            fill=fill, outline=outline, width=3 * scale if outline else 0,
        )

    def bar(x0: float, x1: float, half: float, fill) -> None:
        draw.rounded_rectangle(
            (x0 * scale, center_y - half * scale, x1 * scale, center_y + half * scale),
            radius=half * scale, fill=fill,
        )

    text_color = _theme_rgba("text_primary")
    size = NAVIGATION_ICON_SIZE * scale
    mask = _navigation_icon_mask(icon)
    color = _theme_rgba("primary_hover")
    if switch_on is not None:
        circle(
            _NAVIGATION_SLIDER_ICON_X, 42,
            _theme_rgba("primary" if switch_on else "surface_container_high"),
            _theme_rgba("primary_hover") if hovered == "icon" else None,
        )
        size = round(size * 0.78)
        color = text_color
        if switch_on:
            mask = mask.rotate(90)
    image.paste(
        color,
        (round(_NAVIGATION_SLIDER_ICON_X * scale - size / 2), round(center_y - size / 2)),
        mask.resize((size, size), Image.Resampling.LANCZOS),
    )

    for part, x in (("minus", _NAVIGATION_SLIDER_MINUS_X), ("plus", _NAVIGATION_SLIDER_PLUS_X)):
        circle(x, 36, _theme_rgba("primary" if hovered == part else "surface_container_high"))
        bar(x - 15, x + 15, 3, text_color)
        if part == "plus":
            draw.rounded_rectangle(
                ((x - 3) * scale, center_y - 15 * scale, (x + 3) * scale, center_y + 15 * scale),
                radius=3 * scale, fill=text_color,
            )

    left, right = _NAVIGATION_SLIDER_TRACK_X
    thumb = left + (right - left) * min(1.0, max(0.0, float(fraction)))
    bar(left, right, 8, _theme_rgba("surface_container_high"))
    bar(left, max(left + 16, thumb), 8, _theme_rgba("primary_hover"))
    circle(thumb, 30 if hovered == "track" else 25, text_color, _theme_rgba("primary_hover"))

    font = load_overlay_font_for_text(28 * scale, value_text)
    draw.text((_NAVIGATION_SLIDER_VALUE_X * scale, center_y), value_text, anchor="mm", font=font, fill=text_color)

    x = _NAVIGATION_SLIDER_DONE_X
    circle(x, 36, _theme_rgba("primary_hover" if hovered == "done" else "primary"))
    draw.line(
        [((x - 16) * scale, center_y), ((x - 4) * scale, center_y + 13 * scale),
         ((x + 17) * scale, center_y - 12 * scale)],
        fill=text_color, width=6 * scale, joint="curve",
    )
    _navigation_label(draw, label, scale)
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


@lru_cache(maxsize=24)
def navigation_bar_rgba(
    hovered: tuple[int, ...] = (),
    enabled_buttons: tuple[tuple[int, ...], ...] = (),
    tooltip: str = "",
    vertical_curve: bool = False,
) -> np.ndarray:
    """Render the larger head-relative navigation rail and its circular arc."""
    width, height = NAVIGATION_TEXTURE_SIZE
    scale = 2
    image, draw = _navigation_shell(scale)
    icon_source = {key: _navigation_icon_mask(key) for key in _SCREEN_BUTTONS}
    if vertical_curve:
        icon_source[CURVED_SCREEN_BUTTON] = icon_source[CURVED_SCREEN_BUTTON].rotate(90)
    active = set(enabled_buttons)
    for key, x_norm, v in navigation_bar_button_centers():
        x = x_norm * width * scale
        y = (1.0 - v) * height * scale
        is_hovered = key == hovered
        is_selected = key in active
        icon_size = NAVIGATION_ICON_SIZE * scale
        icon = icon_source[key].resize((icon_size, icon_size), Image.Resampling.LANCZOS)
        if is_hovered or is_selected:
            color = _theme_rgba("primary_hover", 255)
        else:
            color = _theme_rgba("text_primary", 250)
        image.paste(color, (round(x - icon_size / 2), round(y - icon_size / 2)), icon)

    if tooltip:
        _navigation_label(draw, tooltip, scale)

    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


@lru_cache(maxsize=12)
def navigation_hotspot_rgba(hovered: bool = False) -> np.ndarray:
    """Render the closed navigation cursor in the lower spherical field of view."""
    width, height = NAVIGATION_HOTSPOT_TEXTURE_SIZE
    scale = 3
    image = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    inset = 8 * scale
    ring = _theme_rgba("primary_hover" if hovered else "outline", 230 if hovered else 176)
    fill = _theme_rgba("surface_container_high" if hovered else "surface", 242)
    draw.ellipse((inset + 3 * scale, inset + 5 * scale, width * scale - inset + 3 * scale,
                  height * scale - inset + 5 * scale), fill=(0, 0, 0, 80))
    draw.ellipse(
        (inset, inset, width * scale - inset, height * scale - inset),
        fill=fill,
        outline=ring,
        width=3 * scale,
    )
    color = _theme_rgba("text_primary", 248)
    for index, length in enumerate((54, 72, 54)):
        y = (height * 0.5 + (index - 1) * 17) * scale
        half = length * scale * 0.5
        draw.rounded_rectangle(
            (width * scale * 0.5 - half, y - 4 * scale, width * scale * 0.5 + half, y + 4 * scale),
            radius=4 * scale,
            fill=color,
        )
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)


def _draw_screen_navigation_bar(
    rgba: np.ndarray,
    *,
    panel_width: float,
    panel_height: float,
    px: float,
    py: float,
    width: float,
    height: float,
    aspect_steps: int,
    button_y: float,
    enabled_buttons: tuple[tuple[int, ...], ...],
    hovered: tuple[int, ...],
) -> np.ndarray:
    """Supersample only the bar tile, retaining fine contours at low cost."""
    aspect = max(1, int(aspect_steps)) / 32.0
    radius = min(_CROP_BUTTON_RADIUS, 0.04 * aspect)
    rx, ry = panel_width / aspect * radius, panel_height * radius
    center_x = px + panel_width * 0.5
    half_width = rx * (len(_SCREEN_BUTTONS) + 26.0 / 48.0)
    left, top = floor(center_x - half_width - 2), floor(button_y - ry - 2)
    right, bottom = ceil(center_x + half_width + 2), ceil(button_y + ry + 2)
    scale = _HANDLE_SUPERSAMPLE
    layer = Image.new("RGBA", ((right-left)*scale, (bottom-top)*scale))
    draw = ImageDraw.Draw(layer)
    cy = (button_y - top) * scale
    cx = (center_x - left) * scale
    draw.rounded_rectangle(
        (cx-half_width*scale, cy-ry*scale, cx+half_width*scale, cy+ry*scale),
        radius=ry*scale,
        fill=(255, 255, 255, 144),
    )
    for key, u in _screen_button_centers(aspect_steps):
        x = (px + panel_width * u - left) * scale
        selected = key in enabled_buttons
        if key == hovered:
            fill = tuple(bytes.fromhex(MOONLIGHT_BLUE_COLORS["primary_hover"][1:])) + (255,)
            draw.ellipse((x-rx*scale*0.88, cy-ry*scale*0.88,
                          x+rx*scale*0.88, cy+ry*scale*0.88), fill=fill)
        # 24 dp artwork centred within each 48 dp circular hit target.
        iw, ih = max(1, round(rx*scale)), max(1, round(ry*scale))
        mask = _navigation_icon_mask(key).resize((iw, ih), Image.Resampling.BOX)
        if key == hovered:
            color = (255, 255, 255, 255)
        elif selected:
            color = tuple(bytes.fromhex(MOONLIGHT_BLUE_COLORS["primary"][1:])) + (255,)
        else:
            color = (32, 40, 50, 255)
        layer.paste(color, (round(x-iw/2), round(cy-ih/2)), mask)
    tile = layer.resize((right-left, bottom-top), Image.Resampling.BOX)
    result = Image.fromarray(rgba, "RGBA")
    result.alpha_composite(tile, (left, top))
    return np.asarray(result, dtype=np.uint8)


def exterior_handles_rgba(
    margins: tuple[int, int], active: tuple[int, ...], grabbed: bool, *, aspect_steps: int, crop: bool,
    visible_corners: tuple[tuple[int, ...], ...] = (), stroke_scale: float = 1.0,
    crop_button: bool = False,
    show_bar: bool = True,
    enabled_buttons: tuple[tuple[int, ...], ...] = (),
    tooltip: str = "",
) -> np.ndarray:
    """Share the window-handle styling without showing move and crop controls together.

    ``stroke_scale`` is the panel's uniform mark scale: every arc, pill and stroke
    is drawn at that multiple of its authored size. The presenter derives it from
    the panel's angular height, so a panel keeps the same *visual* mark size when
    it is resized and a small keyboard reads as heavy as a wall-sized screen.
    """
    mark = max(0.25, min(12.0, float(stroke_scale)))
    atlas_width, atlas_height = _HANDLE_ATLAS
    # Rasterize on a supersampled canvas and reduce with area averaging. Lanczos
    # on a narrow translucent stroke produced bright/dark ringing, and area
    # reduction keeps a single clean contour.
    width, height = atlas_width * _HANDLE_SUPERSAMPLE, atlas_height * _HANDLE_SUPERSAMPLE
    pad_x, pad_y = (step / 64.0 for step in margins)
    bottom_pad = pad_y if crop else 2.0 * pad_y
    if crop_button:
        bottom_pad = max(bottom_pad, 0.40)
    w, h = width / (1.0 + 2.0 * pad_x), height / (1.0 + pad_y + bottom_pad)
    px, py = pad_x * w, pad_y * h
    # Express the glyphs in panel-height units so strokes stay round even
    # when the panel aspect and the fixed atlas aspect differ.
    aspect = max(1, aspect_steps) / 32.0
    unit_x, unit_y = w / aspect, h
    size = min(1.0, pad_x * aspect / 0.055, pad_y / 0.055)
    corner_gap, corner_radius, corner_size = _window_corner_metrics(margins, aspect)
    stroke_x, stroke_y = 0.0055 * unit_x * size, 0.0055 * unit_y * size
    alpha = np.zeros((atlas_height, atlas_width), dtype=np.uint8)

    def opacity_for(key):
        if key != active:
            return 144
        return 255 if grabbed else 232

    def emphasis_for(key):
        return (1.30 if grabbed else 1.14) if key == active else 1.0

    def paint(bounds, emit):
        x0, y0, x1, y1 = _atlas_tile(bounds, width, height)
        if x1 <= x0 or y1 <= y0:
            return
        tile = Image.new("L", (x1 - x0, y1 - y0))
        emit(ImageDraw.Draw(tile), x0, y0)
        reduced = np.asarray(
            tile.resize(
                ((x1 - x0) // _HANDLE_SUPERSAMPLE, (y1 - y0) // _HANDLE_SUPERSAMPLE),
                Image.Resampling.BOX,
            )
        )
        # Marks never overlap, so the per-tile coverage can merge by maximum.
        ox, oy = x0 // _HANDLE_SUPERSAMPLE, y0 // _HANDLE_SUPERSAMPLE
        window = alpha[oy:oy + reduced.shape[0], ox:ox + reduced.shape[1]]
        np.maximum(window, reduced, out=window)

    def corner_mark(
        key, center_x, center_y, sx, sy, arc_x, arc_y, rx, ry, arm_x, arm_y,
    ):
        opacity = opacity_for(key)
        arm = bool(arm_x or arm_y)

        def emit(painter, ox, oy):
            if arm:
                # Straight arms and a rounded 90-degree bend distinguish crop from resize.
                _pill(painter, ox, oy, center_x - sx * arm_x, center_y + sy * arc_y, rx, ry, arm_x, 0.0, opacity)
                _pill(painter, ox, oy, center_x + sx * arc_x, center_y - sy * arm_y, rx, ry, 0.0, arm_y, opacity)
            for degree in (range(91) if arm else range(4, 87)):
                angle = radians(degree)
                xx = center_x + sx * arc_x * cos(angle) - ox
                yy = center_y + sy * arc_y * sin(angle) - oy
                painter.ellipse((xx - rx, yy - ry, xx + rx, yy + ry), fill=opacity)

        paint(
            (center_x - max(arc_x, 2.0 * arm_x) - rx, center_y - max(arc_y, 2.0 * arm_y) - ry,
             center_x + max(arc_x, 2.0 * arm_x) + rx, center_y + max(arc_y, 2.0 * arm_y) + ry),
            emit,
        )

    for x_side, x, sx in ((0, px, -1), (2, width - px, 1)):
        for y_side, y, sy in ((1, py, -1), (3, py + h, 1)):
            key = (x_side, y_side)
            if not crop and key != active and key not in visible_corners:
                continue
            if crop:
                center, radius, s = 0.020 * size, 0.020 * size, size
            else:
                # The mark is anchored where its hit region is, so it never
                # drifts off the edge: only its radius and weight scale, and
                # only as far as the angular band allows.
                band_x, band_y = px, py
                center = corner_gap
                radius = min(corner_radius * mark, 0.55 * max(band_x, band_y))
                s = min(corner_size * mark, 2.6 * size)
            emphasis = emphasis_for(key)
            arm_x, arm_y = (0.022 * size * unit_x, 0.022 * size * unit_y) if crop else (0.0, 0.0)
            rx = min(0.0055 * unit_x * s * emphasis, band_x * 0.45) if not crop else 0.0055 * unit_x * s * emphasis
            ry = min(0.0055 * unit_y * s * emphasis, band_y * 0.45) if not crop else 0.0055 * unit_y * s * emphasis
            corner_mark(
                key,
                x + sx * unit_x * center, y + sy * unit_y * center, sx, sy,
                unit_x * radius, unit_y * radius, rx, ry, arm_x, arm_y,
            )

    if crop:
        # Mutually independent edge controls; keep each pill wholly in its hit band.
        gap = 0.027 * size
        for side, x in ((0, px - unit_x * gap), (2, width - px + unit_x * gap)):
            key = (side,)
            rx, ry, half = stroke_x * emphasis_for(key), stroke_y * emphasis_for(key), 0.08 * unit_y
            paint(
                (x - rx, height * 0.5 - half, x + rx, height * 0.5 + half),
                lambda painter, ox, oy, x=x, rx=rx, ry=ry, half=half, key=key: _pill(
                    painter, ox, oy, x, height * 0.5, rx, ry, 0.0, half - ry, opacity_for(key),
                ),
            )
        for side, y in ((1, py - unit_y * gap), (3, height - py + unit_y * gap)):
            key = (side,)
            rx, ry, half = stroke_x * emphasis_for(key), stroke_y * emphasis_for(key), min(0.08 * unit_x, 0.16 * w)
            paint(
                (width * 0.5 - half, y - ry, width * 0.5 + half, y + ry),
                lambda painter, ox, oy, y=y, rx=rx, ry=ry, half=half, key=key: _pill(
                    painter, ox, oy, width * 0.5, y, rx, ry, half - rx, 0.0, opacity_for(key),
                ),
            )
    else:
        ry = min(h * 0.006 * emphasis_for(MOVE_HANDLE) * mark, py * 0.45)
        rx = unit_x * ry / unit_y
        # Keep the move bar's length tied to the panel width. ``mark`` only
        # scales its thickness; applying it to length made a small keyboard's
        # bar stretch across most of the panel and no longer match its hit area.
        half = min(w * _BAR_WIDTH * 0.5, w * 0.48)
        # The bar stays at its authored drop: the hit region is defined around
        # that offset, so scaling its position would make it unclickable.
        bar_y = py + h * (1.0 + _BAR_DROP)
        if show_bar:
            paint(
                (width * 0.5 - half - rx, bar_y - ry, width * 0.5 + half + rx, bar_y + ry),
                lambda painter, ox, oy: _pill(
                    painter, ox, oy, width * 0.5, bar_y, rx, ry, half - rx, 0.0, opacity_for(MOVE_HANDLE),
                ),
            )
        button_y = py + h * (1.0 + _SCREEN_BUTTON_DROP)
    rgba = np.full((atlas_height, atlas_width, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = alpha
    if crop_button:
        rgba = _draw_screen_navigation_bar(
            rgba,
            panel_width=w / _HANDLE_SUPERSAMPLE,
            panel_height=h / _HANDLE_SUPERSAMPLE,
            px=px / _HANDLE_SUPERSAMPLE,
            py=py / _HANDLE_SUPERSAMPLE,
            width=width / _HANDLE_SUPERSAMPLE,
            height=height / _HANDLE_SUPERSAMPLE,
            aspect_steps=aspect_steps,
            button_y=button_y / _HANDLE_SUPERSAMPLE,
            enabled_buttons=enabled_buttons,
            hovered=active,
        )
    if tooltip:
        from .overlay_textures import load_overlay_font_for_text

        image = Image.fromarray(rgba)
        draw = ImageDraw.Draw(image)
        font = load_overlay_font_for_text(max(14, round(h / _HANDLE_SUPERSAMPLE * 0.055)), tooltip)
        center = next((u for key, u in _screen_button_centers(aspect_steps) if key == active), 0.5)
        x = (px + w * center) / _HANDLE_SUPERSAMPLE
        y = (button_y + h * 0.10) / _HANDLE_SUPERSAMPLE
        left, top, right, bottom = draw.textbbox((0, 0), tooltip, font=font, anchor="mm")
        x = min(atlas_width - right - 8, max(8 - left, x))
        draw.rounded_rectangle((x+left-7, y+top-4, x+right+7, y+bottom+4),
                               radius=7, fill=(20, 32, 50, 245))
        draw.text((x, y), tooltip, anchor="mm", font=font, fill="white")
        return np.asarray(image)
    return rgba
