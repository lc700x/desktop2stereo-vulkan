from __future__ import annotations

import ctypes
import ctypes.util
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
import importlib
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from viewer.vulkan_context import (
    MIN_VULKAN_API_VERSION,
    ImageState,
    VulkanContext,
    VulkanCapabilityError,
    is_vulkan_timeout_error,
    _cffi_handle_address,
    _require_timeline_semaphore_features,
    physical_device_supports_sampler_anisotropy,
    find_graphics_queue_family,
    make_vulkan_version,
)
from viewer.vulkan_resources import (
    VulkanDepthAttachment,
    VulkanExportableImage,
    VulkanExportableSemaphore,
    VulkanHostImage,
    VulkanHostReadbackBuffer,
    VulkanImageResource,
    VulkanTransientImage,
)
from viewer.vulkan_msdf_quad import VulkanMsdfQuadRenderer, VulkanMsdfQuadRequest
from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
from viewer.vulkan_multiview_diagnostic import VulkanMultiviewEyeDiagnosticPass
from app_runtime.output_contract import VulkanStereoOutputFrame
from utils.queue_utils import (
    _release_item,
    media_result_has_complete_depth,
)
from media_ui import (
    MEDIA_BAR_HOVER_REDRAW_INTERVAL_S,
    MEDIA_BAR_LAYOUT_SIZE,
    MEDIA_BAR_TEXTURE_SIZE,
    MEDIA_BROWSER_TEXTURE_ASPECT,
    MEDIA_BROWSER_LAYOUT_SIZE,
    MEDIA_BROWSER_TEXTURE_SIZE,
    MEDIA_BROWSER_XR_MAX_HEIGHT_FRACTION,
    MEDIA_BROWSER_XR_MAX_WIDTH_FRACTION,
    MediaHoverAnimation,
    MediaBrowserThumbnailCache,
    build_media_bar_rgba,
    build_media_browser_rgba,
    media_bar_hit,
    media_browser_hit,
    media_browser_font_scale_for_eye,
    media_browser_scroll_metrics,
    media_browser_scrollbar_offset,
    media_control_enabled,
    media_hover_visual_key,
)


_OUTPUT_FRAME_UNSET = object()
_MEDIA_BAR_TEXTURE_ASPECT = (
    float(MEDIA_BAR_LAYOUT_SIZE[0]) / float(MEDIA_BAR_LAYOUT_SIZE[1])
)
# Screen geometry is evaluated from the live headset pose, so its diagnostic
# values can change every frame while the user is looking around. Keep the
# diagnostics useful without allowing pose-driven changes to flood the child
# log.
_SCREEN_DIAGNOSTIC_LOG_INTERVAL_SECONDS = 2.0
_SCREEN_INTERVAL_TRACE = os.environ.get(
    "D2S_OPENXR_SCREEN_INTERVAL_TRACE", ""
).strip().lower() not in {"", "0", "false", "off", "no"}

from .core_controller_actions import CoreControllerActionsMixin
from .core_input_helpers import CoreInputHelpersMixin
from .core_controller_input import CoreControllerInputMixin
from .core_controller_guide_input import CoreControllerGuideInputMixin
from .core_controller_shortcuts import CoreControllerShortcutsMixin
from .core_controller_pose import CoreControllerPoseMixin
from .core_controller_ray import CoreControllerRayMixin
from .controller_models import (
    controller_button_local_position,
    discover_controller_brands,
    select_controller_brand,
)
from viewer.controller_help import get_controller_help_rows
from .filters import OneEuroFilter3D
from .xr_math import (
    _fov_to_proj_mat4_d3d,
    _mat3_to_quat_xyzw,
    _pose_to_view_mat4,
    _xr_quat_to_mat4,
    euler_to_mat4,
    mat4_to_xr_posef,
)
from .panel_placement import panel_view_rect, recall_panel, view_rect
from .screen_handles import (
    HIDE_DELAY_S, MOVE_HANDLE, ScreenHandleGrab, near_window_perimeter, window_handle_at, window_handles_rgba,
    window_corner_near, window_edge_gap_at, window_move_handle_at,
)
from .screen_crop import (
    CROP_SIDES, crop_handle_at, crop_handles_rgba, crop_margin_steps, crop_percent, drag_crop_edges,
)
from .overlay_textures import (
    build_controller_callout_rgba,
    build_cursor_rgba,
    build_fps_overlay_rgba,
    build_help_rgba,
    build_keyboard_rgba,
    build_laser_rgba,
    build_screen_adjust_osd_rgba,
    build_screen_preset_osd_rgba,
    build_settings_menu_rgba,
    build_short_osd_rgba,
)
from .settings_menu import (
    OpenXrSettingsMenu,
    OPENXR_RENDER_SCALE_MAX,
    OPENXR_RENDER_SCALE_MIN,
    PICTURE_DEFAULTS,
    SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD,
    SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD,
    SETTINGS_MENU_WORLD_SIZE,
)
from .keyboard_layout import _KB_TEX_H, _KB_TEX_W
from .msdf_font_atlas import MsdfFontAtlas
from .windows_input import (
    _MOUSEEVENTF_LEFTDOWN,
    _MOUSEEVENTF_LEFTUP,
    _MOUSEEVENTF_RIGHTDOWN,
    _MOUSEEVENTF_RIGHTUP,
    _send_mouse_flags,
    _send_key,
    _set_cursor_pos,
    _start_physical_input_monitor,
    _physical_input_generation,
    _physical_mouse_active,
    _physical_keyboard_active,
    _physical_key_down,
    _set_alt_long_press_callback,
    _clear_alt_long_press_callback,
)
from .input import (
    _TOUCH_AVAILABLE,
    _TOUCH_CONTACT_ID_LEFT,
    _TOUCH_CONTACT_ID_RIGHT,
    _TOUCH_PINCH_SPREAD_GAIN,
    _touch_injector,
)
from utils import LANG
from gui.localization import gettext_for, normalize_locale
from gui.config import (
    discover_environment_keys,
    environment_display_label,
    load_environment_display_names,
)
from utils.xr_headset_presets import (
    controller_model_for_xr_headset,
    detect_xr_headset_preset,
    resolve_xr_headset_preset,
)
from utils.screen_resolution_policy import (
    ScreenSamplingPlan,
    ScreenSamplingPlanStabilizer,
    build_projection_screen_sampling_plan,
    build_screen_sampling_plan,
)


_OPENXR_SLIDER_UPDATE_INTERVAL_SECONDS = 1.0 / 60.0
_MENU_HANDLE_MARGINS = (8, 8)
_CROP_BLANK_HOLD_SECONDS = 0.8
_WINDOW_CURSOR_QUAD_KEYS = ("laser_cursor_0", "laser_cursor_1")
# A reserved entry in the existing OpenXR screen-state persistence channel.
_PANEL_LAYOUT_STATE_KEY = "__panel_layout__"
_OPENXR_SETTINGS_SAVE_DEBOUNCE_SECONDS = 0.25
_OPENXR_MEDIA_STATE_POLL_INTERVAL_SECONDS = 0.1
_OPENXR_MEDIA_VOLUME_UPDATE_INTERVAL_SECONDS = 0.1


def _coalesce_desktop_settings_actions(
    actions: list[tuple[str, float | None, bool]],
) -> list[tuple[str, float | None, bool]]:
    """Keep the latest transient slider value and every final action."""
    coalesced: list[tuple[str, float | None, bool] | None] = []
    transient_indices: dict[str, int] = {}
    for key, value, persist in actions:
        if persist:
            transient_index = transient_indices.pop(key, None)
            if transient_index is not None:
                coalesced[transient_index] = None
            coalesced.append((key, value, True))
            continue
        transient_index = transient_indices.get(key)
        if transient_index is None:
            transient_indices[key] = len(coalesced)
            coalesced.append((key, value, False))
        else:
            coalesced[transient_index] = (key, value, False)
    return [action for action in coalesced if action is not None]


_DEFAULT_XR_HEADSET_PRESET = resolve_xr_headset_preset(None)

_MSDF_OSD_SCALE = 0.84
_MSDF_OSD_RUN_GAP = 8.0
_MSDF_OSD_PADDING_X = 20.0
_MSDF_OSD_PADDING_Y = 14.0
_MSDF_OSD_REFERENCE_HEIGHT = 78.0
_TOOL_OVERLAY_UPDATE_INTERVAL = 1.0
# VDXR/AMD is sensitive to very large fallback equirect allocations. Keep the
# decoded panorama detailed enough for the headset while bounding both the
# transient source image and its upload staging allocation.
_VULKAN_PANORAMA_MAX_SIDE = 2048

# The production OpenXR path submits the stereo screen through two
# `eyeVisibility=LEFT/RIGHT` composition layers, each backed by its own
# array_size=1 swapchain. Curved screens use CylinderKHR and flat screens use
# Quad. Runtime failures silently fall back to the validated Projection path.
_SCREEN_QUAD_REPROJECTION_SUPPORTED = True


def _env_flag(name: str, default: bool = False) -> bool:
    return str(os.environ.get(name, "1" if default else "0")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


_XR_SLOW_TRACE = _env_flag("D2S_XR_SLOW_TRACE", default=False)
_XR_SLOW_THRESHOLD_S = 0.15


def _env_number(name: str, default: float, *, minimum: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = float(default)
    if not math.isfinite(value):
        value = float(default)
    return max(float(minimum), value)


def _sbs_capture_options() -> dict[str, Any] | None:
    output_dir = str(os.environ.get("D2S_SBS_CAPTURE_DIR", "")).strip()
    if not output_dir:
        return None
    return {
        "output_dir": Path(output_dir),
        "delay_seconds": _env_number(
            "D2S_SBS_CAPTURE_DELAY_SECONDS", 15.0, minimum=0.0
        ),
        "sample_count": int(
            _env_number("D2S_SBS_CAPTURE_SAMPLE_COUNT", 300, minimum=1.0)
        ),
        "image_count": int(
            _env_number("D2S_SBS_CAPTURE_IMAGE_COUNT", 6, minimum=1.0)
        ),
        "eye_width": int(
            _env_number("D2S_SBS_CAPTURE_EYE_WIDTH", 640, minimum=64.0)
        ),
    }


def _vulkan_rgba_to_rgb(
    pixels: np.ndarray,
    *,
    format_value: int,
    vk: Any,
    image_origin: str,
) -> np.ndarray:
    rgba = pixels
    if int(format_value) in {
        int(vk.VK_FORMAT_B8G8R8A8_UNORM),
        int(vk.VK_FORMAT_B8G8R8A8_SRGB),
    }:
        rgba = rgba[..., [2, 1, 0, 3]]
    rgb = np.ascontiguousarray(rgba[..., :3])
    if str(image_origin).strip().lower() == "bottom_left":
        rgb = np.ascontiguousarray(rgb[::-1])
    return rgb


def _sixteen_by_nine_source_rect(
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Return the centered 16:9 crop of one rendered eye image."""
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("preview source dimensions must be positive")
    aspect = 16.0 / 9.0
    if width / height > aspect:
        crop_height = height
        crop_width = max(1, int(round(height * aspect)))
    else:
        crop_width = width
        crop_height = max(1, int(round(width / aspect)))
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    return left, top, left + crop_width, top + crop_height


def _quat_xyzw_to_mat4(quaternion: tuple[float, ...]) -> np.ndarray:
    """Return a column-vector rotation matrix for an xyzw quaternion."""
    if len(quaternion) != 4:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = (float(value) for value in quaternion)
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(length) or length <= 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = x / length, y / length, z / length, w / length
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )
    return matrix


def _quad_perspective_coefficients(
    source_size: tuple[int, int],
    destination_corners: tuple[tuple[float, float], ...],
) -> tuple[float, ...] | None:
    """Return PIL inverse-homography coefficients for a screen quad."""
    if len(destination_corners) != 4:
        return None
    source_width, source_height = (float(value) for value in source_size)
    source = (
        (0.0, 0.0),
        (source_width, 0.0),
        (source_width, source_height),
        (0.0, source_height),
    )
    matrix = []
    target = []
    for (sx, sy), (dx, dy) in zip(source, destination_corners, strict=True):
        matrix.append((sx, sy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dx * sy))
        target.append(dx)
        matrix.append((0.0, 0.0, 0.0, sx, sy, 1.0, -dy * sx, -dy * sy))
        target.append(dy)
    try:
        coefficients = np.linalg.solve(
            np.asarray(matrix, dtype=np.float64),
            np.asarray(target, dtype=np.float64),
        )
        homography = np.asarray(
            (
                (coefficients[0], coefficients[1], coefficients[2]),
                (coefficients[3], coefficients[4], coefficients[5]),
                (coefficients[6], coefficients[7], 1.0),
            ),
            dtype=np.float64,
        )
        inverse = np.linalg.inv(homography)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(inverse)):
        return None
    return tuple(float(value) for value in inverse.reshape(-1)[:8])


def _write_sbs_capture_png(
    output_path: Path,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
) -> None:
    from PIL import Image

    sbs = np.concatenate((left_rgb, right_rgb), axis=1)
    Image.fromarray(sbs, mode="RGB").save(output_path, compress_level=1)


def _active_rgb_mean(rgb: np.ndarray, *, threshold: int = 16) -> tuple[int, tuple[float, float, float]]:
    """Return non-background pixel count and RGB mean for visual diagnostics."""
    active = np.max(rgb, axis=2) > int(threshold)
    count = int(np.count_nonzero(active))
    if count == 0:
        return 0, (0.0, 0.0, 0.0)
    mean = np.mean(rgb[active], axis=0)
    return count, tuple(float(value) for value in mean)


def _layout_msdf_osd_runs(
    atlas: MsdfFontAtlas,
    runs: tuple[tuple[str, tuple[int, int, int, int]], ...]
    | tuple[dict[str, Any], ...],
) -> tuple[int, int, tuple[dict[str, Any], ...]]:
    """Fit one-line MSDF runs to a padded Quad canvas."""
    normalized: list[tuple[str, tuple[int, int, int, int]]] = []
    for run in runs:
        if isinstance(run, dict):
            text = str(run.get("text", ""))
            color = tuple(run.get("color", (255, 255, 255, 255)))
        else:
            text, color = run
            text = str(text)
            color = tuple(color)
        if len(color) != 4:
            raise ValueError("MSDF OSD colors must contain four components")
        normalized.append((text, color))

    widths = [
        float(atlas.text_advance(text, scale=_MSDF_OSD_SCALE))
        for text, _color in normalized
    ]
    content_width = sum(widths) + _MSDF_OSD_RUN_GAP * max(0, len(widths) - 1)
    canvas_width = max(
        64,
        int(math.ceil(content_width + 2.0 * _MSDF_OSD_PADDING_X)),
    )
    canvas_height = max(
        48,
        int(
            math.ceil(
                float(atlas.line_height) * _MSDF_OSD_SCALE
                + 2.0 * _MSDF_OSD_PADDING_Y
            )
        ),
    )
    cursor = max(
        _MSDF_OSD_PADDING_X,
        (float(canvas_width) - content_width) * 0.5,
    )
    laid_out: list[dict[str, Any]] = []
    for (text, color), run_width in zip(normalized, widths):
        laid_out.append(
            {
                "text": text,
                "x": cursor,
                "y": _MSDF_OSD_PADDING_Y,
                "scale": _MSDF_OSD_SCALE,
                "color": color,
            }
        )
        cursor += run_width + _MSDF_OSD_RUN_GAP
    return canvas_width, canvas_height, tuple(laid_out)


def _build_msdf_panel_request(
    atlas: MsdfFontAtlas,
    runs: tuple[dict[str, Any], ...],
    *,
    width: int,
    height: int,
    background: tuple[int, int, int, int],
    radius: float = 14.0,
) -> VulkanMsdfQuadRequest:
    """Create a GPU MSDF panel request with explicit canvas geometry."""
    return VulkanMsdfQuadRequest(
        width=int(width),
        height=int(height),
        runs=tuple(runs),
        background=background,
        radius=float(radius),
    )


def _build_msdf_depth_osd_request(
    atlas: MsdfFontAtlas, depth_strength: float, message: str | None = None
) -> VulkanMsdfQuadRequest:
    """Build the legacy depth or stereo-mode prompt as a Quad MSDF panel."""
    if message:
        runs = ((str(message), (0, 210, 230, 255)),)
    else:
        runs = (
            ("Depth Strength", (150, 158, 185, 255)),
            (f"{max(0.0, float(depth_strength)):.2f}", (0, 210, 230, 255)),
        )
    width, height, laid_out = _layout_msdf_osd_runs(atlas, runs)
    return _build_msdf_panel_request(
        atlas,
        laid_out,
        width=width,
        height=height,
        background=(32, 32, 36, 210),
    )


def _build_msdf_fps_panel(
    atlas: MsdfFontAtlas,
    *,
    actual_fps: float,
    sbs_fps: float,
    capture_fps: float,
    latency_ms: float,
    screen_width: float,
    screen_height: float,
    screen_distance: float,
    depth_strength: float,
    vr_res: tuple[int, int],
    sbs_res: tuple[int, int],
    controller_brand: str,
    environment_visible: bool,
) -> VulkanMsdfQuadRequest:
    """Build the FPS panel as MSDF runs instead of a rasterized text bitmap."""
    scale = 28.0 / max(float(atlas.line_height), 1.0)
    label_color = (150, 158, 185, 255)
    value_colors = (
        (0, 230, 90, 255),
        (0, 210, 230, 255),
        (255, 190, 40, 255),
        (0, 210, 230, 255),
        (0, 210, 230, 255),
    )
    labels = (
        "[Performance]",
        "[3D Display]",
        "[Resolution]",
        "[Controller]",
        "[Environment]",
    )
    latency_text = f"{float(latency_ms):.0f}ms" if float(latency_ms or 0.0) > 0 else "N/A"
    values = (
        f"XR {float(actual_fps):.0f} FPS   SBS {float(sbs_fps):.0f} FPS   "
        f"Capture {float(capture_fps):.0f} FPS   Latency {latency_text}",
        (
            f"{float(screen_width):.2f} x {float(screen_height):.2f} m"
            f"  @  {float(screen_distance):.2f} m"
            f"   Depth Strength {float(depth_strength):.2f}"
        ),
        f"XR {int(vr_res[0])}x{int(vr_res[1])}/eye   Screen {int(sbs_res[0])}x{int(sbs_res[1])}",
        f"Model: {controller_brand}" if controller_brand else "",
        "ON" if environment_visible else "OFF",
    )
    pad_x = 14.0
    pad_y = 14.0
    row_gap = 34.0
    label_width = max(
        atlas.text_advance(label, scale=scale) for label in labels
    )
    value_x = pad_x + label_width + 10.0
    value_width = max(
        atlas.text_advance(value, scale=scale) for value in values
    )
    canvas_width = int(math.ceil(value_x + value_width + pad_x))
    canvas_height = int(math.ceil(pad_y * 2.0 + row_gap * len(labels)))
    runs: list[dict[str, Any]] = []
    for index, (label, value) in enumerate(zip(labels, values)):
        y = pad_y + index * row_gap
        runs.append(
            {
                "text": label,
                "x": pad_x,
                "y": y,
                "scale": scale,
                "color": label_color,
            }
        )
        if value:
            runs.append(
                {
                    "text": value,
                    "x": value_x,
                    "y": y,
                    "scale": scale,
                    "color": value_colors[index],
                }
            )
    return _build_msdf_panel_request(
        atlas,
        tuple(runs),
        width=canvas_width,
        height=canvas_height,
        background=(32, 32, 36, 210),
    )


def _build_msdf_help_panel(
    atlas: MsdfFontAtlas,
    rows: list[tuple[str, str, str, bool]],
    *,
    two_columns: bool,
    size_scale: float = 1.0,
    canvas_scale: float | None = None,
) -> VulkanMsdfQuadRequest:
    """Build the controller guide panel from its shared row definition."""
    size_scale = max(0.1, min(4.0, float(size_scale)))
    normal_px = (16.0 if two_columns else 21.0) * size_scale
    title_px = (18.0 if two_columns else 21.0) * size_scale
    normal_scale = normal_px / max(float(atlas.line_height), 1.0)
    title_scale = title_px / max(float(atlas.line_height), 1.0)
    column_widths = [0.0, 0.0, 0.0]
    for row in rows:
        is_title = bool(row[3])
        scale = title_scale if is_title else normal_scale
        for column in range(3):
            column_widths[column] = max(
                column_widths[column],
                atlas.text_advance(row[column], scale=scale),
            )

    gap = 20.0 * size_scale
    middle_gap = 50.0 * size_scale
    padding_x = 30.0 * size_scale
    padding_y = 20.0 * size_scale
    line_height = (16.0 + 6.0 if two_columns else 21.0 + 6.0) * size_scale
    inner_width = sum(column_widths) + gap * 2.0
    if two_columns:
        title_indices = [index for index, row in enumerate(rows) if bool(row[3])]
        middle_index = title_indices[4] if len(title_indices) > 4 else len(rows)
        left_rows = rows[:middle_index]
        right_rows = rows[middle_index:]
    else:
        # The screen-side vertical guide is one complete column. Do not apply
        # the controller-attached two-column split to this layout.
        left_rows = rows
        right_rows = []
    content_width = (
        inner_width * 2.0 + middle_gap + padding_x * 2.0
        if two_columns
        else inner_width + padding_x * 2.0
    )
    content_height = max(len(left_rows), len(right_rows)) * line_height + padding_y * 2.0
    canvas_width = content_width
    canvas_height = content_height
    content_offset_x = 0.0
    content_offset_y = 0.0
    if canvas_scale is not None:
        canvas_scale = max(1.0, float(canvas_scale))
        base_normal_px = (16.0 if two_columns else 21.0) * canvas_scale
        base_title_px = (18.0 if two_columns else 21.0) * canvas_scale
        base_column_widths = [0.0, 0.0, 0.0]
        for row in rows:
            is_title = bool(row[3])
            base_row_scale = (
                base_title_px if is_title else base_normal_px
            ) / max(float(atlas.line_height), 1.0)
            for column in range(3):
                base_column_widths[column] = max(
                    base_column_widths[column],
                    atlas.text_advance(row[column], scale=base_row_scale),
                )
        base_gap = 20.0 * canvas_scale
        base_middle_gap = 50.0 * canvas_scale
        base_padding_x = 30.0 * canvas_scale
        base_padding_y = 20.0 * canvas_scale
        base_inner_width = sum(base_column_widths) + base_gap * 2.0
        base_line_height = (
            16.0 + 6.0 if two_columns else 21.0 + 6.0
        ) * canvas_scale
        canvas_width = (
            base_inner_width * 2.0 + base_middle_gap + base_padding_x * 2.0
            if two_columns
            else base_inner_width + base_padding_x * 2.0
        )
        canvas_height = (
            max(len(left_rows), len(right_rows)) * base_line_height
            + base_padding_y * 2.0
        )
        content_offset_x = (canvas_width - content_width) * 0.5
        content_offset_y = (canvas_height - content_height) * 0.5
    runs: list[dict[str, Any]] = []

    def add_rows(group_rows, origin_x: float) -> None:
        for row_index, row in enumerate(group_rows):
            is_title = bool(row[3])
            scale = title_scale if is_title else normal_scale
            color = (90, 190, 255, 255) if is_title else (200, 210, 235, 255)
            y = content_offset_y + padding_y + row_index * line_height
            x = origin_x
            for column in range(3):
                text = str(row[column])
                if text:
                    runs.append(
                        {
                            "text": text,
                            "x": content_offset_x + x,
                            "y": y,
                            "scale": scale,
                            "color": color,
                        }
                    )
                x += column_widths[column] + gap

    add_rows(left_rows, padding_x)
    if two_columns:
        add_rows(right_rows, padding_x + inner_width + middle_gap)
    return _build_msdf_panel_request(
        atlas,
        tuple(runs),
        width=int(math.ceil(canvas_width)),
        height=int(math.ceil(canvas_height)),
        background=(18, 18, 28, 210),
    )


class OpenXrVulkanUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class OpenXrVulkanConfig:
    application_name: str = "Desktop2Stereo Vulkan"
    render_scale: float = 1.0
    render_scale_auto: bool = False
    screen_oversample: float = 1.5
    clear_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    requested_vulkan_version: int = make_vulkan_version(1, 4, 0)
    # Keep the validated OpenXR projection target as sRGB. The Filament bridge
    # is configured for linear Rec709 output so the target performs one OETF.
    swapchain_color_mode: str = "srgb"
    controller_model: str = "PICO"
    headset_model: str = _DEFAULT_XR_HEADSET_PRESET.key
    # MSS 1-based monitor whose desktop is captured and shown in VR. Used to
    # map the laser screen UV to the correct virtual-desktop cursor position.
    monitor_index: int = 1
    # auto / 60 / 90. Auto maps desktop source refresh to the closest safe
    # display mode; explicit values are requested only when the runtime lists
    # that mode and never silently fall back to another tier.
    display_refresh_mode: str = "auto"
    # A Quest controller is commonly 0.5-0.8 m from the headset while the
    # user is holding it naturally.  0.4 m clipped the B callout in normal
    # use; retain a finite guard for stale/outlier poses.
    controller_guide_max_distance: float = 1.0
    filament_bridge_path: str | None = None
    filament_glb_path: str | None = None
    filament_profile_path: str | None = None
    filament_panorama_path: str | None = None
    filament_scene_exposure_ev: float = 0.0
    filament_skybox_brightness: float = 1.0
    # Reuse the legacy headset preset for profiles without a screen. The
    # presenter only consumes these resolved values; it does not define a
    # second headset-geometry table.
    filament_screen_width: float = _DEFAULT_XR_HEADSET_PRESET.width_m
    filament_screen_distance: float = _DEFAULT_XR_HEADSET_PRESET.distance_m
    filament_screen_states: dict[str, Any] = field(default_factory=dict)
    filament_room_states: dict[str, Any] = field(default_factory=dict)
    filament_glow_modes: dict[str, str] = field(default_factory=dict)
    screen_edge_softening: bool = False
    filament_glow_transparencies: dict[str, float] = field(default_factory=dict)
    filament_ambient_light_color: tuple[float, float, float] = (0.14, 0.13, 0.15)
    filament_ambient_light_intensity_lux: float = 30000.0
    filament_controller_ambient_light_intensity_lux: float = 8000.0
    filament_controller_hdr_ambient_light_intensity_lux: float = 8000.0
    filament_controller_light_intensity_candela: float = 2000.0
    filament_fill_light_color: tuple[float, float, float] = (0.55, 0.55, 0.58)
    filament_fill_light_intensity: float = 1.0
    filament_fill_light_direction: tuple[float, float, float] = (-0.35, -1.0, -0.55)
    filament_controller_head_light_weight: float = 0.85
    filament_controller_top_light_weight: float = 0.60
    filament_controller_top_light_color: tuple[float, float, float] = (0.95, 0.97, 1.0)
    filament_controller_head_light_offset: tuple[float, float, float] = (0.0, 0.05, 0.0)
    filament_controller_top_light_offset: tuple[float, float, float] = (0.0, 0.45, -0.18)
    filament_controller_head_light_falloff: float = 2.0
    filament_controller_top_light_falloff: float = 2.0
    filament_controller_head_light_cast_shadows: bool = False
    filament_controller_top_light_cast_shadows: bool = False
    filament_controller_screen_light_enabled: bool = True
    filament_controller_screen_light_intensity_lux: float = 500.0
    filament_controller_screen_light_saturation: float = 0.65
    filament_controller_screen_light_max_luminance: float = 0.40
    filament_controller_screen_light_smoothing_seconds: float = 0.18
    filament_controller_screen_light_sample_hz: float = 12.0
    filament_controller_screen_light_cast_shadows: bool = False
    filament_environment_screen_light_enabled: bool = True
    filament_environment_screen_light_intensity_candela: float = 120.0
    filament_environment_screen_light_saturation: float = 0.70
    filament_environment_screen_light_max_luminance: float = 0.40
    filament_environment_screen_light_smoothing_seconds: float = 0.18
    filament_environment_screen_light_sample_hz: float = 12.0
    filament_environment_screen_light_falloff: float = 4.0
    filament_environment_screen_light_offset: float = 0.08
    filament_environment_screen_light_cast_shadows: bool = False
    filament_glow_sample_hz: float = 30.0
    filament_glow_smoothing_seconds: float = 0.10
    openxr_no_headset_retry_interval: float = 3.0
    openxr_standby_retry_interval: float = 3.0
    openxr_standby_retry_max_interval: float = 30.0
    headset_wait_inference_timeout: float = 60.0


@dataclass(slots=True)
class _EyeSwapchain:
    handle: Any
    images: list[Any]
    width: int
    height: int
    resources: list[VulkanImageResource] = field(default_factory=list)
    array_size: int = 1
    # A single array_size=1 image holding two side-by-side eye rectangles.
    sbs_split: bool = False


class OpenXrCompositionBuilder:
    """Builds projection layers without owning OpenXR frame lifecycle."""

    def __init__(self, xr: Any, reference_space: Any) -> None:
        self.xr = xr
        self.reference_space = reference_space

    def projection_layer(
        self, views: list[Any], swapchains: list[_EyeSwapchain], *,
        layer_flags: Any = 0,
    ) -> Any:
        layered = len(swapchains) == 1 and swapchains[0].array_size >= 2
        sbs_split = bool(
            len(swapchains) == 1
            and swapchains[0].array_size == 1
            and swapchains[0].sbs_split
        )
        eye_swapchains = (
            [(swapchains[0], 0, (0, 0, swapchains[0].width // 2, swapchains[0].height)),
             (swapchains[0], 0, (swapchains[0].width // 2, 0, swapchains[0].width // 2, swapchains[0].height))]
            if sbs_split
            else (
                [(swapchains[0], 0, (0, 0, swapchains[0].width, swapchains[0].height)),
                 (swapchains[0], 1, (0, 0, swapchains[0].width, swapchains[0].height))]
                if layered
                else [(eye, 0, (0, 0, eye.width, eye.height)) for eye in swapchains]
            )
        )
        if sbs_split and int(swapchains[0].width) % 2:
            raise ValueError("single SBS projection swapchain width must be even")
        if len(views) < len(eye_swapchains):
            raise ValueError("projection layer requires one view per eye swapchain")
        projection_views = []
        for eye_index, (eye, array_index, rect) in enumerate(eye_swapchains):
            rect_x, rect_y, rect_width, rect_height = rect
            projection_views.append(
                self.xr.CompositionLayerProjectionView(
                    pose=views[eye_index].pose,
                    fov=views[eye_index].fov,
                    sub_image=self.xr.SwapchainSubImage(
                        swapchain=eye.handle,
                        image_rect=self.xr.Rect2Di(
                            offset=self.xr.Offset2Di(x=rect_x, y=rect_y),
                            extent=self.xr.Extent2Di(width=rect_width, height=rect_height),
                        ),
                        image_array_index=array_index,
                    ),
                )
            )
        return self.xr.CompositionLayerProjection(
            layer_flags=layer_flags,
            space=self.reference_space,
            views=projection_views,
        )

    def quad_layer(
        self, swapchain: _EyeSwapchain, position: tuple[float, float, float],
        width: float, height: float, rotation: tuple[float, float, float],
        eye_index: int, *, layer_flags: Any | None = None,
        sub_image_rect: tuple[int, int, int, int] | None = None,
    ) -> Any:
        qx, qy, qz, qw = _euler_degrees_to_quaternion(rotation)
        layer_kwargs = (
            {"layer_flags": layer_flags} if layer_flags is not None else {}
        )
        x, y, span_x, span_y = sub_image_rect or (0, 0, swapchain.width, swapchain.height)
        return self.xr.CompositionLayerQuad(
            **layer_kwargs,
            space=self.reference_space,
            eye_visibility=(self.xr.EyeVisibility.LEFT if eye_index == 0
                            else self.xr.EyeVisibility.RIGHT),
            sub_image=self.xr.SwapchainSubImage(
                swapchain=swapchain.handle,
                image_rect=self.xr.Rect2Di(
                    offset=self.xr.Offset2Di(x=x, y=y),
                    extent=self.xr.Extent2Di(width=span_x, height=span_y),
                ),
                image_array_index=eye_index if swapchain.array_size >= 2 else 0,
            ),
            pose=self.xr.Posef(
                orientation=self.xr.Quaternionf(x=qx, y=qy, z=qz, w=qw),
                position=self.xr.Vector3f(
                    x=float(position[0]), y=float(position[1]), z=float(position[2])
                ),
            ),
            size=self.xr.Extent2Df(width=float(width), height=float(height)),
        )


class OpenXrVulkanPresenter(
    CoreControllerActionsMixin,
    CoreControllerPoseMixin,
    CoreControllerRayMixin,
    CoreControllerInputMixin,
    CoreControllerGuideInputMixin,
    CoreControllerShortcutsMixin,
    CoreInputHelpersMixin,
):
    """OpenXR Vulkan projection-layer presenter with Filament controllers."""

    _VULKAN_EXTENSION = "XR_KHR_vulkan_enable2"
    _DEFAULT_SCREEN_CURVE_HALF_ANGLE = 0.72

    def __init__(
        self,
        config: OpenXrVulkanConfig | None = None,
        *,
        on_headset_state: Callable[[str], None] | None = None,
        on_controller_shortcut: Callable[..., bool | None] | None = None,
        on_breakdown_inc: Callable[[str, int | float], None] | None = None,
        on_breakdown_add_time: Callable[[str, float], None] | None = None,
        on_breakdown_set_latest: Callable[[str, Any], None] | None = None,
        on_runtime_fps: Callable[[], float] | None = None,
        on_capture_fps: Callable[[], float] | None = None,
        on_sbs_fps: Callable[[float], int] | None = None,
        source_refresh_hz_provider: Callable[[], float] | None = None,
        preview_queue: queue.Queue | None = None,
    ) -> None:
        self.config = config or OpenXrVulkanConfig()
        self._headset_preset = resolve_xr_headset_preset(self.config.headset_model)
        self._on_headset_state = on_headset_state
        self._on_controller_shortcut = on_controller_shortcut
        self._on_breakdown_inc = on_breakdown_inc
        self._on_breakdown_add_time = on_breakdown_add_time
        self._on_breakdown_set_latest = on_breakdown_set_latest
        self._on_runtime_fps = on_runtime_fps
        self._on_capture_fps = on_capture_fps
        self._on_sbs_fps = on_sbs_fps
        self._source_refresh_hz_provider = source_refresh_hz_provider
        self._preview_queue = preview_queue
        self._preview_last_submit = 0.0
        self._preview_error_logged = False
        try:
            preview_fps = float(os.environ.get("D2S_OPENXR_PREVIEW_FPS", "5"))
        except (TypeError, ValueError):
            preview_fps = 5.0
        self._preview_interval_s = (
            1.0 / min(30.0, preview_fps) if math.isfinite(preview_fps) and preview_fps > 0 else 0.0
        )
        try:
            preview_max_side = int(os.environ.get("D2S_OPENXR_PREVIEW_MAX_SIDE", "960"))
        except (TypeError, ValueError):
            preview_max_side = 960
        self._preview_max_side = max(320, preview_max_side)
        # Keep one exportable image per in-flight preview slot. Reusing a
        # single Vulkan image while CUDA is still copying an older slot can
        # tear the preview on a different queue, even though the host never
        # blocks.
        self._gpu_preview_images: list[VulkanExportableImage] = []
        # Full-FOV scene targets used before the final 16:9 crop. Rendering
        # overlays directly into a cropped target would shift their world-space
        # projection relative to the already-composited background.
        self._gpu_preview_scene_images: list[VulkanTransientImage] = []
        self._gpu_preview_scene_size: tuple[int, int] | None = None
        self._gpu_preview_semaphores: list[VulkanExportableSemaphore] = []
        self._gpu_preview_importer: Any | None = None
        self._gpu_preview_tensors: list[Any] = []
        self._gpu_preview_ready_events: list[Any] = []
        self._gpu_preview_release_events: list[Any] = []
        self._gpu_preview_slot_used: list[bool] = []
        self._gpu_preview_slot = 0
        self._gpu_preview_timeline_values: list[int] = []
        self._gpu_preview_slot_count = 3
        self._gpu_preview_size: tuple[int, int] | None = None
        self._gpu_preview_format: int | None = None
        self._gpu_preview_unavailable_logged = False
        self._gpu_preview_created_views: list[tuple[VulkanImageResource, Any]] = []
        self._gpu_preview_view_resources: dict[int, VulkanImageResource] = {}
        self._adaptive_capture_target_fps = 0
        # The projection presenter does not submit an asynchronous effect
        # source. Mark that validation branch inactive instead of reporting a
        # missing effect path for every otherwise-valid projection frame.
        if self._on_breakdown_set_latest is not None:
            self._on_breakdown_set_latest("openxr_async_effects_enabled", False)
        if self.config.render_scale <= 0:
            raise ValueError("render_scale must be greater than zero")
        if len(self.config.clear_color) != 4:
            raise ValueError("clear_color must contain four components")
        if self.config.controller_guide_max_distance <= 0:
            raise ValueError("controller_guide_max_distance must be greater than zero")

        self.xr: Any = None
        self.instance: Any = None
        self.system_id: Any = None
        self.session: Any = None
        self.reference_space: Any = None
        self._reference_space_type: Any = None
        self.vulkan: VulkanContext | None = None
        self.swapchain_format: int | None = None
        self.swapchains: list[_EyeSwapchain] = []
        self._controller_composition_swapchain: _EyeSwapchain | None = None
        self._controller_composition_layer_logged = False
        self._controller_depth_composition_logged = False
        self._vulkan_controller_proxy_swapchains: list[_EyeSwapchain] = []
        self._vulkan_controller_proxy_layer_logged = False
        self._panorama_swapchain: _EyeSwapchain | None = None
        self._panorama_staging: VulkanHostImage | None = None
        self._panorama_size: tuple[int, int] | None = None
        self._panorama_layer: Any = None
        self._openxr_equirect_supported = False
        self._openxr_cylinder_supported = False
        self._display_refresh_rate_supported = False
        self._display_refresh_rate_requested = 0.0
        self._display_refresh_rate_actual = 0.0
        self._display_refresh_rate_error = ""
        self._display_refresh_rates: tuple[float, ...] = ()
        self._display_refresh_rates_at = 0.0
        self._display_refresh_unsupported_logged: set[tuple[str, float]] = set()
        self._display_refresh_rate_last_probe: tuple[float, tuple[float, ...]] | None = None
        self._media_cadence_target_logged = 0.0
        self._performance_counter_time_supported = False
        self._qpc_frequency = 0
        self._qpc_to_perf_offset = 0.0
        self._panorama_skip_logged = False
        self._panorama_failed = False
        self._vulkan_panorama_image = None
        self._vulkan_panorama_staging = None
        self._multiview_active = False
        self._filament_multiview_hdr_images: list[VulkanTransientImage] = []
        self._filament_multiview_ready_semaphores: list[Any] = []
        self._filament_multiview_slot_timelines: list[int] = []
        self._filament_multiview_slot = 0
        self._filament_multiview_current: VulkanTransientImage | None = None
        self._filament_multiview_current_slot: int | None = None
        self._filament_multiview_finished_consumed = False
        self._projection_array_eye_diagnostic = _env_flag(
            "D2S_OPENXR_PROJECTION_ARRAY_EYE_DIAGNOSTIC", default=False
        )
        self._vulkan_multiview_eye_diagnostic = _env_flag(
            "D2S_OPENXR_VULKAN_MULTIVIEW_EYE_DIAGNOSTIC", default=False
        )
        self._filament_multiview_projection_diagnostic = _env_flag(
            "D2S_FILAMENT_MULTIVIEW_PROJECTION_DIAGNOSTIC", default=False
        )
        self._filament_multiview_layer_readback_requested = _env_flag(
            "D2S_FILAMENT_MULTIVIEW_LAYER_READBACK", default=False
        )
        self._filament_multiview_layer_readback_done = False
        self._filament_multiview_layer_readback_frame = 0
        self._filament_multiview_layer_readback_delay_frames = 30
        self._vulkan_projection_composer_requested = _env_flag(
            "D2S_VULKAN_PROJECTION_COMPOSER", default=True
        )
        # The layered Filament producer is separate from the Vulkan screen
        # composer.  Keep screen composition enabled, but require an explicit
        # opt-in for multiview until its NVIDIA/VDXR device-loss path is
        # validated across runtimes.  The default remains fully GPU-rendered
        # per-eye Filament plus the GPU Vulkan screen pass.
        self._filament_multiview_requested = _env_flag(
            "D2S_FILAMENT_MULTIVIEW", default=False
        )
        self._rocm_backend = self._is_rocm_backend()
        # VDXR/AMD has a validated isolation mode for A/B diagnosis. Keep it
        # opt-in: the normal session must retain the selected GPU Filament
        # controller model and GPU tool-quad menu.
        self._rocm_openxr_stable_path = bool(
            self._rocm_backend
            and _env_flag("D2S_ROCM_DISABLE_OPENXR_OVERLAYS", default=False)
            and not _env_flag("D2S_ROCM_ENABLE_OPENXR_OVERLAYS", default=False)
        )
        self._rocm_openxr_runtime_active = False
        self._rocm_deferred_filament_logged = False
        # The quality/mip chain is fully GPU-rendered, but its transient
        # image/template reuse is not reliable on the NVIDIA + VDXR path:
        # RTX 20-series can lose the OpenXR session after a few frames even
        # though the direct projection draw is stable. Keep the direct GPU
        # sampler as the CUDA default and retain an explicit opt-in for
        # diagnostics/newer runtimes. ROCm already has its own direct-sampling
        # default below and is intentionally not changed by this switch.
        self._vulkan_projection_quality_chain_requested = _env_flag(
            "D2S_VULKAN_PROJECTION_QUALITY_CHAIN", default=False
        )
        self._rocm_projection_quality_chain_enabled = bool(
            not self._rocm_backend
            or "D2S_VULKAN_PROJECTION_QUALITY_CHAIN" in os.environ
            or _env_flag("D2S_ROCM_OPENXR_QUALITY_CHAIN", default=False)
        )
        if self._rocm_backend and self._vulkan_projection_quality_chain_requested:
            print(
                "[OpenXRViewer] ROCm uses direct Vulkan screen sampling; "
                "projection quality allocation is disabled unless explicitly enabled",
                flush=True,
            )
        self._filament_projection_only = _env_flag(
            "D2S_FILAMENT_PROJECTION_ONLY", default=False
        )
        self._filament_controller_overlay_after_composer = _env_flag(
            "D2S_FILAMENT_CONTROLLER_OVERLAY_AFTER_COMPOSER", default=True
        )
        self._filament_background_frame_count = 0
        self._vulkan_projection_composer_active = False
        self._vulkan_projection_composer_frame_id: int | None = None
        self._last_vulkan_projection_composer_status: tuple[Any, ...] | None = None
        self._last_vulkan_projection_composer_fallback: tuple[str, str] | None = None
        self._last_vulkan_projection_glow_error: tuple[str, str] | None = None
        self._last_vulkan_glow_source: Any | None = None
        self._openxr_runtime_name = ""
        self._vdvr_glow_safe_logged = False
        self._last_vulkan_projection_laser_error: tuple[str, str] | None = None
        # The current Filament producer exposes color completion only.  Do not
        # draw a Vulkan laser without the producer depth attachment: that
        # would change the legacy root-occlusion behavior.
        self._vulkan_projection_laser_depth_available = False
        self._last_vulkan_projection_laser_depth_status: str | None = None
        self._last_vulkan_projection_laser_prepare_status: str | None = None
        self._single_sbs_projection_requested = _env_flag(
            "D2S_OPENXR_PROJECTION_SBS_SINGLE_SWAPCHAIN", default=False
        )
        self._single_sbs_projection_active = False
        self._single_sbs_projection_fallback_reason: str | None = None
        self._single_sbs_eye_extents: tuple[tuple[int, int], tuple[int, int]] | None = None
        screen_quad_reprojection_requested = _env_flag(
            "D2S_OPENXR_SCREEN_QUAD_REPROJECTION", default=True
        )
        screen_quad_full_source = _env_flag(
            "D2S_OPENXR_SCREEN_QUAD_FULL_SOURCE", default=False
        )
        self._screen_quad_reprojection_requested = bool(
            screen_quad_reprojection_requested
            and _SCREEN_QUAD_REPROJECTION_SUPPORTED
        )
        self._screen_quad_full_source_requested = bool(screen_quad_full_source)
        self._screen_quad_sampled_texture_requested = bool(
            _env_flag("D2S_OPENXR_SCREEN_QUAD_SAMPLED_TEXTURE", default=True)
            and not screen_quad_full_source
        )
        self._screen_quad_glow_requested = _env_flag(
            "D2S_OPENXR_QUAD_GLOW", default=False
        )
        self._screen_quad_reprojection_unavailable = False
        self._screen_quad_reprojection_active = False
        self._screen_quad_reprojection_frame_id: int | None = None
        self._screen_quad_texture_extent: tuple[int, int] | None = None
        self._screen_quad_max_extent: tuple[int, int] | None = None
        self._screen_quad_sampling_mode = "full_source"
        self._screen_quad_edge_alpha = False
        self._screen_quad_soft_edges = bool(self.config.screen_edge_softening)
        self._screen_quad_edge_crop: tuple[float, float, float, float] | None = None
        self._screen_edge_softening = bool(self.config.screen_edge_softening)
        self._last_screen_quad_reprojection_status: tuple[Any, ...] | None = None
        if self._on_breakdown_set_latest is not None:
            self._on_breakdown_set_latest(
                "openxr_vulkan_projection_composer_requested",
                self._vulkan_projection_composer_requested,
            )
            self._on_breakdown_set_latest(
                "openxr_vulkan_projection_composer_active", False
            )
            self._on_breakdown_set_latest(
                "openxr_vulkan_projection_composer_frame_id", -1
            )
            self._on_breakdown_set_latest(
                "openxr_vulkan_projection_laser_depth_available",
                self._vulkan_projection_laser_depth_available,
            )
            self._on_breakdown_set_latest(
                "openxr_screen_quad_reprojection_requested",
                self._screen_quad_reprojection_requested,
            )
            self._on_breakdown_set_latest(
                "openxr_screen_quad_reprojection_active", False
            )
            self._on_breakdown_set_latest(
                "openxr_projection_layout",
                "single_sbs" if self._single_sbs_projection_requested else "per_eye",
            )
            self._on_breakdown_set_latest(
                "openxr_projection_swapchain_count", 0
            )
            self._on_breakdown_set_latest(
                "openxr_projection_array_size", 1
            )
        self._quad_swapchains: list[_EyeSwapchain] = []
        self._glow_quad_swapchains: list[_EyeSwapchain] = []
        self._quad_swapchain_format: int | None = None
        self._glow_quad_swapchain_format: int | None = None
        self._tool_quad_swapchain_format: int | None = None
        self._tool_quads_dead = False
        self._quad_swapchain_extent: tuple[int, int] | None = None
        self._glow_quad_swapchain_extent: tuple[int, int] | None = None
        self._quad_glow_active = False
        self._quad_glow_error_logged = False
        self.filament_bridge: Any | None = None
        self._filament_depth_attachments: list[VulkanDepthAttachment] = []
        self._filament_depth_attachments_bound = False
        self.session_state: Any = None
        self.session_running = False
        self.exit_requested = False
        self.frame_count = 0
        self._view_configuration_type: Any = None
        self._environment_blend_mode: Any = None
        self._vulkan_loader: Any = None
        self._vk_get_instance_proc_addr: Any = None
        self._graphics_binding: Any = None
        self._provisional_vk_instance: Any = None
        self._provisional_vk_device: Any = None
        self._profile_head_transform: np.ndarray | None = None
        self._profile_initial_head: np.ndarray | None = None
        self._profile_space_applied = False
        self._profile_space_calibration_pass = 0
        self._profile_space_pose_in_reference = np.eye(4, dtype=np.float32)
        self._profile_reference_head_anchor: np.ndarray | None = None
        self._profile_space_preserve_anchor = False
        self._profile_view_name: str | None = None
        self._filament_profile_data: dict[str, Any] = {}
        self._filament_view_poses: tuple[dict[str, Any], ...] = ()
        self._filament_view_pose_index = 0
        self._room_seat_height_offset = 0.0
        self._profile_auto_center_on_screen = False
        self._profile_reference_space_change_ignored_logged = False
        self._profile_alignment_logged = False
        self._head_position_w: np.ndarray | None = None
        self._head_forward_w: np.ndarray | None = None
        self._head_model_matrix: np.ndarray | None = None
        self._head_fovs: tuple = ()
        self._initial_head_y = 0.0
        self._profile_near_plane = 0.05
        self._profile_far_plane = 1000.0
        self._filament_scene_exposure = self.config.filament_scene_exposure_ev
        self._filament_skybox_brightness = self.config.filament_skybox_brightness
        self._filament_ambient_light_color = self.config.filament_ambient_light_color
        self._controller_ambient_light_color_override = None
        self._controller_hdr_ambient_light_color_override = None
        self._filament_ambient_light_intensity_lux = (
            self.config.filament_ambient_light_intensity_lux
        )
        self._controller_ambient_light_intensity_lux = (
            self.config.filament_controller_ambient_light_intensity_lux
        )
        self._controller_hdr_ambient_light_intensity_lux = (
            self.config.filament_controller_hdr_ambient_light_intensity_lux
        )
        self._controller_light_intensity_candela = (
            self.config.filament_controller_light_intensity_candela
        )
        self._last_screen_resolution_status = None
        self._pending_screen_resolution_log = False
        self._last_screen_resolution_log_t = 0.0
        self._last_screen_sampling_status = None
        self._pending_screen_sampling_plan: ScreenSamplingPlan | None = None
        self._last_screen_sampling_log_t = 0.0
        self._active_screen_sampling_plan: ScreenSamplingPlan | None = None
        self._screen_sampling_stabilizer = ScreenSamplingPlanStabilizer()
        self._last_runtime_output_conversion_error: str | None = None
        self._controller_hdr_lighting = False
        self._filament_fill_light_color = self.config.filament_fill_light_color
        self._filament_fill_light_intensity = self.config.filament_fill_light_intensity
        self._filament_fill_light_direction = self.config.filament_fill_light_direction
        self._controller_head_light_weight = self.config.filament_controller_head_light_weight
        self._controller_top_light_weight = self.config.filament_controller_top_light_weight
        self._controller_top_light_color = self.config.filament_controller_top_light_color
        self._controller_head_light_offset = self.config.filament_controller_head_light_offset
        self._controller_top_light_offset = self.config.filament_controller_top_light_offset
        self._controller_head_light_falloff = self.config.filament_controller_head_light_falloff
        self._controller_top_light_falloff = self.config.filament_controller_top_light_falloff
        self._controller_head_light_cast_shadows = (
            self.config.filament_controller_head_light_cast_shadows
        )
        self._controller_top_light_cast_shadows = (
            self.config.filament_controller_top_light_cast_shadows
        )
        self._controller_screen_light_enabled = (
            self.config.filament_controller_screen_light_enabled
        )
        self._controller_screen_light_intensity_lux = (
            self.config.filament_controller_screen_light_intensity_lux
        )
        self._controller_screen_light_saturation = (
            self.config.filament_controller_screen_light_saturation
        )
        self._controller_screen_light_max_luminance = (
            self.config.filament_controller_screen_light_max_luminance
        )
        self._controller_screen_light_smoothing_seconds = (
            self.config.filament_controller_screen_light_smoothing_seconds
        )
        self._controller_screen_light_sample_hz = (
            self.config.filament_controller_screen_light_sample_hz
        )
        self._controller_screen_light_cast_shadows = (
            self.config.filament_controller_screen_light_cast_shadows
        )
        self._filament_glow_sample_hz = self.config.filament_glow_sample_hz
        self._filament_glow_smoothing_seconds = (
            self.config.filament_glow_smoothing_seconds
        )
        self._controller_screen_light_smoothed_color = np.zeros(3, dtype=np.float64)
        self._controller_screen_light_smoothed_intensity = 0.0
        self._controller_screen_light_status = None
        self._controller_screen_light_applied = False
        self._environment_screen_light_enabled = (
            self.config.filament_environment_screen_light_enabled
        )
        self._environment_screen_light_intensity_candela = (
            self.config.filament_environment_screen_light_intensity_candela
        )
        self._environment_screen_area_light_intensity = 6.0
        self._environment_screen_light_saturation = (
            self.config.filament_environment_screen_light_saturation
        )
        self._environment_screen_light_max_luminance = (
            self.config.filament_environment_screen_light_max_luminance
        )
        self._environment_screen_light_smoothing_seconds = (
            self.config.filament_environment_screen_light_smoothing_seconds
        )
        self._environment_screen_light_sample_hz = (
            self.config.filament_environment_screen_light_sample_hz
        )
        self._environment_screen_light_falloff = (
            self.config.filament_environment_screen_light_falloff
        )
        self._environment_screen_light_offset = (
            self.config.filament_environment_screen_light_offset
        )
        self._environment_screen_light_cast_shadows = (
            self.config.filament_environment_screen_light_cast_shadows
        )
        self._environment_screen_light_applied = False
        self._environment_screen_light_status = None
        self._filament_lighting_presets: tuple[dict[str, Any], ...] = ()
        self._filament_lighting_preset_index = 0
        self._filament_glow_mode = "off"
        # Glow belongs to the blank Default environment only. GLB rooms have
        # authored lighting and geometry that must not receive this overlay.
        self._filament_glow_environment_enabled = not bool(
            self.config.filament_glb_path
        )
        # Keep the v2.5 effect constants intact. Glow samples its own small
        # Vulkan compute output, leaving the zero-copy screen image untouched.
        self._filament_glow_intensity = 0.175
        self._filament_glow_width = 0.75
        self._filament_glow_default_multiplier = 1.5
        self._filament_glow_intensity_multiplier = 0.0
        self._filament_glow_shell_default_multiplier = 1.85
        self._filament_glow_shell_intensity_multiplier = 0.0
        self._filament_glow_shell_radius = 20.0
        self._filament_glow_shell_height = 9.5
        self._veil_intensity = 1.5
        self._veil_alpha = 1.0
        self._last_filament_glow_source_serial = -1
        self._last_filament_glow_source_key: tuple[str, int] | None = None
        self._last_filament_glow_status: tuple[Any, ...] | None = None
        self._filament_screen: tuple[
            tuple[float, float, float], float, float, tuple[float, float, float]
        ] | None = None
        self._filament_screen_initial = None
        self._filament_screen_profile_authored = False
        self._filament_screen_head_initialized = False
        self._filament_screen_state_environment = "Default"
        self._filament_screen_persisted_state: dict[str, Any] | None = None
        self._filament_screen_last_persisted_signature = None
        self._filament_screen_persist_blocked_signature = None
        self._filament_screen_last_persist_time = 0.0
        self._screen_crop_width_percent = 0.0
        self._screen_crop_height_percent = 0.0
        self._screen_crop_edges: tuple[float, float, float, float] | None = None
        self._window_handles_until = 0.0
        self._window_handle_hover: tuple[int, ...] = ()
        self._window_near_corners: tuple[tuple[int, ...], ...] = ()
        self._window_cursor_hits: tuple[tuple[float, float] | None, ...] = (None, None)
        self._window_handle_grab: ScreenHandleGrab | None = None
        self._window_handle_buttons = ((False, False), (False, False))
        self._window_handles_wait_for_release = False
        self._screen_crop_editing = False
        self._blank_crop_pressed = False
        self._blank_crop_captured = False
        self._blank_crop_started_at: float | None = None
        self._crop_wait_for_release = False
        self._crop_hover: tuple[int, ...] = ()
        self._crop_drag: tuple[int, tuple[int, ...], tuple[float, ...], tuple[float, float]] | None = None
        self._screen_dynamic_crop = False
        self._screen_auto_crop_pending = False
        self._screen_crop_detector_inflight = False
        self._screen_crop_detector_next = 0.0
        self._screen_crop_last_detector_serial = -1
        self._screen_crop_hysteresis_candidate: tuple[float, float] | None = None
        self._screen_crop_hysteresis_hits = 0
        self._screen_curved = False
        self._screen_curve_half_angle = 0.0
        self._screen_initial_curve_half_angle = 0.0
        self._passthrough_backdrop = False
        self._controllers_root = Path(__file__).resolve().parent / "controllers"
        self._controller_brands = discover_controller_brands(self._controllers_root)
        requested_controller_model = (
            self.config.controller_model
            or os.environ.get("D2S_CONTROLLER_MODEL", "PICO")
        )
        self._vulkan_controller_proxy_enabled = (
            str(requested_controller_model).strip().lower() == "none"
        )
        self._controller_brand = select_controller_brand(
            self._controller_brands,
            requested_controller_model,
        )
        self._controller_calibration_mode = False
        self._controller_calibration_offset = np.asarray(
            self._controller_brand.offset
            if self._controller_brand
            else (0.0, 0.0, 0.0),
            dtype=np.float64,
        )
        self._controller_calibration_rotation_deg = float(
            self._controller_brand.rotation_deg
            if self._controller_brand
            else 0.0
        )
        self._controller_b_button_local: np.ndarray | None = None
        self._controller_b_button_resolved = False
        self._controller_inputs = ({}, {})
        self._last_controller_input_error: str | None = None
        self._aim_space_l = None
        self._aim_space_r = None
        self._grip_space_l = None
        self._grip_space_r = None
        self._aim_mat_l = None
        self._aim_mat_r = None
        self._grip_mat_l = None
        self._grip_mat_r = None
        self._frame_now = 0.0
        self._filament_animation_origin: float | None = None
        # Physical mouse/keyboard get priority over the controller beam and the
        # virtual keyboard: the low-level hooks (started once here) track only
        # non-injected input, so moving the real mouse or typing on the hardware
        # keyboard suppresses the beam's cursor emulation.
        _start_physical_input_monitor()
        self._last_physical_input_generation = _physical_input_generation()
        self._physical_input_override = False
        self._physical_priority_trigger_down = (False, False)
        self._physical_priority_wait_for_release = False
        self._pointer_control_hand = 1
        self._pointer_resume_hand: int | None = None
        # Keep the controller lifecycle aligned with the legacy renderer:
        # movement refreshes a per-hand activity timestamp and both the model
        # and laser are hidden after the idle timeout.
        controller_now = time.perf_counter()
        self._laser_last_move_l = controller_now
        self._laser_last_move_r = controller_now
        self._laser_prev_mat_l = None
        self._laser_prev_mat_r = None
        self._LASER_HIDE_AFTER = 5.0
        self._LASER_MOVE_THRESH = 0.015
        self._smooth_ray_origin_l = None
        self._smooth_ray_origin_r = None
        self._smooth_ray_quat_l = None
        self._smooth_ray_quat_r = None
        self._smooth_ray_fwd_l = None
        self._smooth_ray_fwd_r = None
        self._rot_smooth = 0.10
        self._ray_deadzone_rad = 0.0052
        # Match the legacy laser edge-release cone: once the ray is within
        # six degrees of the nearest screen edge, keep the cursor attached.
        self._ray_edge_deadzone_rad = math.radians(3.0)
        self._ray_filter_l = OneEuroFilter3D(8.0, 8.0, 8.0)
        self._ray_filter_r = OneEuroFilter3D(8.0, 8.0, 8.0)
        self._last_frame_dt = 1.0 / 90.0
        self._display_period_s = 0.0
        self._initialized = False
        self._presenter_thread_id: int | None = None
        # A lost VkDevice cannot be recovered by recreating only the OpenXR
        # session.  The runtime must tear down this child and let the parent
        # relaunch it with a fresh Vulkan/OpenXR instance.
        self.fatal_device_loss = False
        self._runtime_stop_requested = False
        self._shutdown_event: Any | None = None
        self._presenter_commands: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
        self._output_adapter: Any | None = None
        self._output_adapter_error: str | None = None
        self._next_output_frame_id = 0
        self._pending_output: VulkanStereoOutputFrame | None = None
        self._displayed_output: VulkanStereoOutputFrame | None = None
        self._rendering_output: VulkanStereoOutputFrame | None = None
        self._last_output_source_identity: tuple[int, int, float] | None = None
        self._last_output_source_order_log_t = 0.0
        # Keep enough exact output frames buffered to absorb the 2/3 source
        # steps of a 60 -> 24 FPS selection. Two frames cannot bridge a
        # source cadence transition and repeatedly turns one late arrival into
        # a 2/4-tick presentation pattern.
        self._media_output_queue = deque(maxlen=4)
        self._media_output_queue_arrivals = deque(maxlen=4)
        self._media_output_generation: int | None = None
        self._media_source_period_s = 0.0
        self._media_playback_period_s = 0.0
        self._media_next_present_at = 0.0
        self._media_scheduled_playback_period_s = 0.0
        self._media_present_time_s: float | None = None
        self._media_predicted_perf_time: float | None = None
        self._media_present_generation: int | None = None
        self._projection_busy = threading.Event()
        self._output_lock = threading.Lock()
        self._headset_wait_started = 0.0
        self._headset_hard_idle_notified = False
        self._headset_active_notified = False
        self._headset_wait_logged = False
        self._accept_output = False
        self._source_frame_wait_logged = False
        self._has_presented_frame = False
        self._last_quad_layers: list[Any] = []
        self._foreground_quad_count = 0
        self._last_screen_quad_layers: list[Any] = []
        self._last_screen_quad_geometry: tuple[Any, ...] | None = None
        self._last_screen_layer_mode: tuple[tuple[str, ...], int, int] | None = None
        self._xr_invalid_rect_recovery_logged = False
        # One-shot first-frame visual diagnostics. The readback is deliberately
        # delayed until the normal render has completed, so it observes the
        # production Vulkan image and the final OpenXR projection target.
        self._visual_regression_capture_eyes: set[int] = set()
        self._visual_regression_capture_failed = False
        self._visual_regression_source_host_images: dict[int, VulkanHostImage] = {}
        self._visual_regression_projection_host_images: dict[int, VulkanHostImage] = {}
        self._sbs_capture_options = _sbs_capture_options()
        self._sbs_capture_origin: float | None = None
        self._sbs_capture_slots: list[dict[str, Any]] = []
        self._sbs_capture_write_futures: list[tuple[Future, dict[str, Any]]] = []
        self._sbs_capture_records: list[dict[str, Any]] = []
        self._sbs_capture_seen_frame_id: int | None = None
        self._sbs_capture_observed = 0
        self._sbs_capture_scheduled = 0
        self._sbs_capture_skipped = 0
        self._sbs_capture_finished = False
        self._sbs_capture_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="d2s-sbs-capture")
            if self._sbs_capture_options is not None
            else None
        )
        self._overlay_quad_entries: dict[str, dict[str, Any]] = {}
        self._settings_menu = OpenXrSettingsMenu()
        self._desktop_settings_window = None
        self._desktop_settings_last_publish = 0.0
        self._desktop_settings_last_action = 0.0
        self._settings_menu_pose: tuple[tuple[float, ...], tuple[float, ...]] | None = None
        self._settings_menu_cursor_uv: tuple[float, float] | None = None
        self._settings_menu_cursor_hits: tuple[
            tuple[float, float] | None, tuple[float, float] | None
        ] = (None, None)
        self._settings_menu_values: dict[str, float | bool] = {}
        self._settings_menu_last_redraw = 0.0
        self._settings_menu_last_adjust = 0.0
        self._pending_openxr_setting_persistence: dict[tuple[str, str], Any] = {}
        self._pending_openxr_settings_persist_at = 0.0
        self._settings_menu_last_media_poll = 0.0
        self._settings_menu_last_media_volume_dispatch = 0.0
        self._environment_menu_cache_enabled = _env_flag(
            "D2S_ENV_MENU_CACHE", default=True
        )
        self._environment_menu_cache: tuple[float, str, tuple[tuple[str, str], ...]] | None = None
        self._openxr_controls_async = _env_flag(
            "D2S_OPENXR_CONTROLS_ASYNC", default=True
        )
        self._openxr_controls_commands: deque[tuple[int, bool]] = deque(maxlen=32)
        self._openxr_controls_lock = threading.Lock()
        self._openxr_controls_stop = threading.Event()
        self._openxr_controls_thread = None
        self._openxr_controls_request_revision = 0
        self._openxr_controls_pending: tuple[int, bool, float, int] | None = None
        self._openxr_controls_request_poll_at = 0.0
        self._media_state_async = _env_flag("D2S_MEDIA_STATE_ASYNC", default=True)
        self._media_state_stop = threading.Event()
        self._media_state_wakeup = threading.Event()
        self._media_state_thread = None
        self._media_state_lock = threading.Lock()
        self._media_state_source: tuple[str, str] = ("", "")
        self._media_state_cached: tuple[tuple[str, str], dict[str, Any]] = (
            ("", ""),
            {},
        )
        self._settings_menu_reset_defaults: dict[str, Any] = {}
        self._media_overlay_state: dict[str, Any] = {}
        self._media_overlay_last_poll = 0.0
        self._media_overlay_last_activity = 0.0
        self._media_overlay_hover: str | None = None
        self._media_overlay_hover_animation = MediaHoverAnimation()
        self._media_overlay_scroll = 0
        self._media_overlay_scroll_next_at = 0.0
        self._media_overlay_scroll_drag_hand: int | None = None
        self._media_overlay_view_mode = "grid"
        self._media_browser_thumbnail_cache = MediaBrowserThumbnailCache()
        self._media_overlay_trigger_down = [False, False]
        self._media_overlay_pending_selection: tuple[int, str, Any] | None = None
        self._media_overlay_pose: tuple[tuple[float, ...], tuple[float, ...]] | None = None
        self._media_overlay_size = (0.92, 0.14)
        self._media_overlay_texture_key: tuple[Any, ...] | None = None
        self._media_overlay_texture_base_key: tuple[Any, ...] | None = None
        self._media_overlay_bar_redraw_at = 0.0
        self._media_overlay_browser_key: tuple[Any, ...] | None = None
        self._settings_menu_trigger_down = [False, False]
        self._settings_menu_allow_curve = True
        self._settings_menu_grab_hand: int | None = None
        self._settings_menu_grab_relative: np.ndarray | None = None
        self._settings_menu_grab_filtered_pose: np.ndarray | None = None
        self._settings_menu_grab_local_uv: tuple[float, float] | None = None
        self._settings_menu_grab_anchor_w: np.ndarray | None = None
        self._settings_menu_grip_down = [False, False]
        self._settings_menu_grab_with_trigger = False
        self._settings_menu_handle_until = 0.0
        self._openxr_render_scale_auto = bool(self.config.render_scale_auto)
        self._openxr_render_scale = max(
            OPENXR_RENDER_SCALE_MIN,
            min(OPENXR_RENDER_SCALE_MAX, float(self.config.render_scale)),
        )
        if self._openxr_render_scale_auto:
            automatic_scale = self._recommended_openxr_render_scale()
            if self._openxr_render_scale > automatic_scale:
                print(
                    "[OpenXRViewer] Automatic render scale capped: "
                    f"configured={self._openxr_render_scale:.2f}x "
                    f"effective={automatic_scale:.2f}x",
                    flush=True,
                )
                self._openxr_render_scale = automatic_scale
        self._openxr_runtime_capped = False
        self._pending_openxr_render_scale: float | None = None
        self._view_configuration_views: tuple[Any, ...] = ()
        # Keep rasterized tool textures and their released swapchain image
        # alive. Static Quad layers must not perform a host upload every XR
        # frame; only the layer pose is rebuilt per frame.
        self._tool_quad_texture_cache: dict[str, np.ndarray] = {}
        self._tool_quad_texture_keys: dict[str, tuple[Any, ...]] = {}
        self._last_tool_quad_preview_specs: list[tuple[Any, ...]] = []
        self._tool_overlay_xr_fps = 0.0
        self._tool_overlay_pending_xr_fps = 0.0
        self._tool_overlay_sbs_fps = 0.0
        self._tool_overlay_capture_fps = 0.0
        self._tool_overlay_latency_ms = 0.0
        self._tool_overlay_depth_strength = 0.0
        self._tool_overlay_depth_strength_pending: float | None = None
        self._tool_overlay_vr_res = (0, 0)
        self._tool_overlay_sbs_res = (0, 0)
        self._tool_overlay_pending_latency_ms = 0.0
        self._tool_overlay_xr_window_started = 0.0
        self._tool_overlay_xr_window_frames = 0
        self._tool_overlay_xr_frame_ts = deque(maxlen=60)
        self._tool_overlay_sbs_window_started = 0.0
        self._tool_overlay_sbs_window_frames = 0
        self._tool_overlay_last_output_id: int | None = None
        self._tool_overlay_screen_frame_ts = deque(maxlen=120)
        self._right_grip_screen_pointer_applied = False
        self._controller_callout_rgba: np.ndarray | None = None
        self._controller_guide_texture_locale: str | None = None
        self._controller_guide_quad_fallback = False
        self._controller_guide_diagnostics: dict[str, str] = {}
        self._msdf_font_atlas: MsdfFontAtlas | None = None
        self._vulkan_msdf_quad_renderer: VulkanMsdfQuadRenderer | None = None
        self._vulkan_projection_screen_pass: VulkanProjectionScreenPass | None = None
        self._vulkan_multiview_diagnostic_pass: (
            VulkanMultiviewEyeDiagnosticPass | None
        ) = None
        # Legacy screen OSD state. These are rendered as Quad layers above
        # the virtual screen, never inside the projection scene.
        self._preset_name_overlay: str | None = None
        self._preset_osd_show_t = -999.0
        self._screen_osd_show_t = -999.0
        self._depth_osd_show_t = -999.0
        self._depth_osd_message: str | None = None
        # Legacy OpenXR shortcut state is kept in the presenter so both the
        # Vulkan projection path and future Quad Layer overlays read one state.
        self._keyboard_visible = False
        self._fps_overlay_visible = False
        self._operation_guide_visible = False
        self._screen_operation_guide_visible = False
        self._hand_fps_visible = False
        self._hand_operation_guide_visible = False
        self._fps_curve_mode_logged = False
        self._aperture_visible = False
        self._init_controller_shortcuts()
        self._init_controller_guide_input()
        self._keyboard_width = 1.6
        self._keyboard_height = 0.33
        self._keyboard_keys = []
        self._kb_show_shifted = False
        self._mod_state = {
            "shift": [False, False, 0.0],
            "ctrl": [False, False, 0.0],
            "alt": [False, False, 0.0],
            "win": [False, False, 0.0],
        }
        self._caps_lock = False
        self._kb_trig_prev_l = 0.0
        self._kb_trig_prev_r = 0.0
        self._kb_hover_l = None
        self._kb_hover_r = None
        self._kb_held_key_l = None
        self._kb_held_key_r = None
        self._kb_held_mods_l = None
        self._kb_held_mods_r = None
        self._kb_rpt_t_l = 0.0   # last auto-repeat emit time (left)
        self._kb_rpt_t_r = 0.0
        self._kb_rpt_n_l = 0     # repeats emitted; 0 = still in initial delay
        self._kb_rpt_n_r = 0
        self._haptic_last_l = 0.0
        self._haptic_last_r = 0.0
        self._grip_l_now = False
        self._grip_r_now = False
        self._pointer_state = {"left": "idle", "right": "idle"}
        self._pointer_press_time = {"left": 0.0, "right": 0.0}
        # Windows multi-touch contacts (preferred over mouse clicks).
        self._touch_state = {"left": "idle", "right": "idle"}
        self._touch_px = {"left": (0, 0), "right": (0, 0)}
        self._touch_valid = {"left": False, "right": False}
        self._touch_trig_prev = {"left": 0.0, "right": 0.0}
        self._left_grab_anchor = None
        self._right_grab_anchor = None
        self._screen_hit_grab_anchor_l = None
        self._screen_hit_grab_anchor_r = None
        self._keyboard_world_position: np.ndarray | None = None
        self._keyboard_rotation_offset = np.zeros(2, dtype=np.float64)
        self._load_panel_layout()
        self._keyboard_grab_anchor = None
        self._kb_grab_local_l = None
        self._kb_grab_local_r = None
        self._screen_resize_anchor = None
        self._grip_target_l = None
        self._grip_target_r = None
        self._grip_rotation_anchor_l = None
        self._grip_rotation_anchor_r = None
        self._screen_rotation_anchor_l = None
        self._screen_rotation_anchor_r = None
        self._grip_screen_rotation_snapped_l = False
        self._both_grip_anchor = None
        self._scroll_accum_x = 0.0
        self._scroll_accum_y = 0.0
        for direction in ("left", "right", "up", "down"):
            setattr(self, f"_arrow_{direction}_held", False)
        self._status_panel_cycle = 0
        self._hand_panel_cycle = 0
        self._unsupported_shortcut_actions: set[str] = set()
        default_screen_width = max(0.25, float(self.config.filament_screen_width))
        default_screen_distance = max(0.25, float(self.config.filament_screen_distance))
        self._shortcut_screen_presets = (
            ('10" Tablet', 0.30, 0.4),
            ('27" Monitor', 0.60, 0.6),
            ('65" TV', 1.44, 2.0),
            ('100" Projector 1', 2.40, 2.0),
            ('100" Projector 2', 2.21, 2.5),
            ('Headset Recommended', default_screen_width, default_screen_distance),
            ('1000" IMAX', 22.0, 20.0),
        )
        self._shortcut_screen_preset_index = 5
        self._shortcut_saved_skybox_brightness = self._filament_skybox_brightness
        self._shortcut_light_levels = (0.0, 0.5, 1.0)
        # Right-grip screen controls use a Quest-like circular deadzone and a
        # response curve. The deadzone and quadratic response provide
        # precision near center while preserving fast full-stick adjustment.
        self._screen_control_deadzone = 0.20
        self._screen_control_min_speed = 0.10
        self._screen_control_max_speed = 10.0
        self._screen_control_acceleration = (
            self._screen_control_max_speed - self._screen_control_min_speed
        ) / 5.0
        self._screen_control_max_hold_seconds = 5.0
        self._screen_control_axis: str | None = None
        self._screen_distance_hold_seconds = 0.0
        self._screen_distance_hold_direction = 0
        self._screen_size_hold_seconds = 0.0
        self._screen_size_hold_direction = 0

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def output_ready(self) -> bool:
        """Report readiness only while OpenXR can accept runtime output."""
        return self._initialized and self.session_running and self._accept_output

    def inference_backpressure_active(self) -> bool:
        """Whether an extra inference would compete with queued XR presentation."""
        if not self._initialized or not self.session_running:
            return False
        if self._projection_busy.is_set() or not self._presenter_commands.empty():
            return True
        with self._output_lock:
            return (
                self._pending_output is not None
                or self._rendering_output is not None
                or len(self._media_output_queue) > 2
            )

    @property
    def source_ready_semaphore_available(self) -> bool:
        """Whether Projection Composer can consume exported source semaphores."""
        return bool(self._vulkan_projection_composer_requested and self.vulkan is not None)

    def _controller_ambient_light_color(self) -> tuple[float, float, float]:
        """Return the room ambient color without controller compensation."""
        if self._controller_ambient_light_color_override is not None:
            return tuple(self._controller_ambient_light_color_override)
        return tuple(float(component) for component in self._filament_ambient_light_color)

    def _controller_hdr_ambient_light_color(self) -> tuple[float, float, float]:
        """Return controller ambient light isolated from the room Scene."""
        multiplier = max(
            0.0,
            float(getattr(self._controller_brand, "ambient_light_multiplier", 1.0)),
        )
        base_color = (
            self._controller_hdr_ambient_light_color_override
            if self._controller_hdr_ambient_light_color_override is not None
            else self._filament_ambient_light_color
        )
        return tuple(
            float(component) * multiplier
            for component in base_color
        )

    def _apply_filament_bridge_lighting(self, bridge=None) -> None:
        bridge = bridge or self.filament_bridge
        if bridge is None:
            return
        controller_ambient_intensity = (
            self._controller_hdr_ambient_light_intensity_lux
            if self._controller_hdr_lighting
            else self._controller_ambient_light_intensity_lux
        )
        if hasattr(bridge, "set_lighting_config") and bridge.set_lighting_config(
            environment_ambient_color=self._controller_ambient_light_color(),
            environment_ambient_intensity_lux=self._filament_ambient_light_intensity_lux,
            controller_ambient_color=self._controller_hdr_ambient_light_color(),
            controller_ambient_intensity_lux=controller_ambient_intensity,
            controller_ambient_enabled=True,
            head_light_color=self._filament_fill_light_color,
            head_light_intensity_candela=(
                self._controller_light_intensity_candela
                * self._filament_fill_light_intensity
                * self._controller_head_light_weight
            ),
            head_light_offset=self._controller_head_light_offset,
            head_light_falloff=self._controller_head_light_falloff,
            head_light_cast_shadows=self._controller_head_light_cast_shadows,
            top_light_color=self._controller_top_light_color,
            top_light_intensity_candela=(
                self._controller_light_intensity_candela
                * self._filament_fill_light_intensity
                * self._controller_top_light_weight
            ),
            top_light_offset=self._controller_top_light_offset,
            top_light_falloff=self._controller_top_light_falloff,
            top_light_cast_shadows=self._controller_top_light_cast_shadows,
        ):
            return
        if hasattr(bridge, "set_ambient_light"):
            bridge.set_ambient_light(self._controller_ambient_light_color())
        if hasattr(bridge, "set_controller_ambient_light"):
            bridge.set_controller_ambient_light(
                self._controller_hdr_ambient_light_color(), True
            )
        if hasattr(bridge, "set_fill_light"):
            bridge.set_fill_light(
                self._filament_fill_light_color,
                self._filament_fill_light_intensity,
                self._filament_fill_light_direction,
            )

    def _apply_controller_material_profile(self, bridge=None, brand=None) -> None:
        bridge = bridge or self.filament_bridge
        brand = brand or self._controller_brand
        setter = getattr(bridge, "set_controller_material_override", None)
        if bridge is None or brand is None or not callable(setter):
            return
        roughness = getattr(brand, "material_roughness_factor", None)
        metallic = getattr(brand, "material_metallic_factor", None)
        specular = getattr(brand, "material_specular_color_factor", None)
        if roughness is None and metallic is None and specular is None:
            return
        if setter(
            roughness_factor=roughness,
            metallic_factor=metallic,
            specular_color_factor=specular,
        ):
            print(
                "[OpenXRViewer] Controller material override: "
                f"brand={brand.name} roughness={roughness} "
                f"metallic={metallic} specular={specular}",
                flush=True,
            )

    def _update_controller_screen_light(
        self, frame: VulkanStereoOutputFrame | None, bridge: Any
    ) -> None:
        setter = getattr(bridge, "set_controller_screen_light", None)
        metadata = dict(getattr(frame, "metadata", None) or {})
        sample = metadata.get("screen_light_linear_rgb")
        active = bool(
            callable(setter)
            and self._controller_screen_light_enabled
            and self._filament_screen is not None
            and isinstance(sample, (list, tuple))
            and len(sample) >= 3
        )
        if not callable(setter):
            return
        if not active:
            if self._controller_screen_light_applied:
                setter(
                    (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 1.0),
                    False, False,
                )
            self._controller_screen_light_applied = False
            self._controller_screen_light_smoothed_color.fill(0.0)
            self._controller_screen_light_smoothed_intensity = 0.0
            return

        rgb = np.maximum(0.0, np.asarray(sample[:3], dtype=np.float64))
        luminance = float(np.dot(rgb, np.asarray((0.2126, 0.7152, 0.0722))))
        max_luminance = max(0.0, float(self._controller_screen_light_max_luminance))
        target_luminance = min(luminance, max_luminance)
        maximum = float(np.max(rgb))
        if maximum > 1e-6 and target_luminance > 0.0:
            chroma = rgb / maximum
            saturation = max(0.0, min(1.0, float(
                self._controller_screen_light_saturation
            )))
            target_color = (1.0 - saturation) + saturation * chroma
        else:
            target_color = np.zeros(3, dtype=np.float64)
        screen_pose = self._filament_screen_pose_mat4().astype(np.float64)
        screen_position = screen_pose[:3, 3]
        controller_positions = [
            np.asarray(matrix[:3, 3], dtype=np.float64)
            for matrix in (self._grip_mat_l, self._grip_mat_r)
            if matrix is not None
        ]
        if controller_positions:
            light_target = np.mean(controller_positions, axis=0)
        elif self._head_position_w is not None:
            light_target = np.asarray(self._head_position_w, dtype=np.float64)
        else:
            light_target = screen_position + screen_pose[:3, 2]
        light_direction = light_target - screen_position
        direction_length = float(np.linalg.norm(light_direction))
        if direction_length > 1e-6:
            light_direction /= direction_length
        else:
            light_direction = screen_pose[:3, 2]
        target_intensity = (
            max(0.0, float(self._controller_screen_light_intensity_lux))
            * target_luminance
        )
        smoothing_seconds = max(
            0.0, float(self._controller_screen_light_smoothing_seconds)
        )
        dt = max(0.0, min(0.25, float(self._last_frame_dt)))
        alpha = 1.0 if smoothing_seconds <= 0.0 else (
            1.0 - math.exp(-dt / smoothing_seconds)
        )
        self._controller_screen_light_smoothed_color += alpha * (
            target_color - self._controller_screen_light_smoothed_color
        )
        self._controller_screen_light_smoothed_intensity += alpha * (
            target_intensity - self._controller_screen_light_smoothed_intensity
        )
        applied = setter(
            tuple(float(value) for value in self._controller_screen_light_smoothed_color),
            float(self._controller_screen_light_smoothed_intensity),
            tuple(float(value) for value in light_direction),
            bool(self._controller_screen_light_cast_shadows),
            True,
        )
        if not applied:
            return
        self._controller_screen_light_applied = True
        status = str(metadata.get("screen_light_sample_path", "unknown"))
        if status != self._controller_screen_light_status:
            self._controller_screen_light_status = status
            print(
                "Filament controller screen light active: "
                f"sample={status} foreground_only=True",
                flush=True,
            )

    def _update_environment_screen_lights(
        self, frame: VulkanStereoOutputFrame | None, bridge: Any
    ) -> None:
        setter = getattr(bridge, "set_environment_screen_area_light", None)
        metadata = dict(getattr(frame, "metadata", None) or {})
        samples = metadata.get("screen_edge_light_linear_rgb")
        active = bool(
            callable(setter)
            and self._environment_screen_light_enabled
            and self.config.filament_glb_path
            and self._filament_screen is not None
            and isinstance(samples, (list, tuple))
            and len(samples) == 24
        )
        if not callable(setter):
            return
        if not active:
            if self._environment_screen_light_applied:
                setter(
                    (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
                    half_width=1.0, half_height=1.0, intensity=0.0,
                    enabled=False,
                )
            self._environment_screen_light_applied = False
            return

        effective_screen = self._effective_filament_screen()
        if effective_screen is None:
            return
        screen_pose = self._filament_screen_pose_mat4().astype(np.float64)
        center = screen_pose[:3, 3]
        normal = screen_pose[:3, 2]
        width = float(effective_screen[1])
        height = float(effective_screen[2])
        saturation = max(0.0, min(
            1.0, float(self._environment_screen_light_saturation)
        ))
        max_luminance = max(
            0.0, float(self._environment_screen_light_max_luminance)
        )
        rgb = np.mean(np.maximum(
            0.0,
            np.asarray([sample[:3] for sample in samples], dtype=np.float64),
        ), axis=0)
        luminance = float(np.dot(rgb, (0.2126, 0.7152, 0.0722)))
        if max_luminance > 0.0 and luminance > max_luminance:
            rgb *= max_luminance / max(luminance, 1e-6)
            luminance = max_luminance
        gray = np.full(3, luminance, dtype=np.float64)
        color = np.maximum(0.0, gray + (rgb - gray) * saturation)
        # Room EV is applied later to the complete Filament resolve image.
        # Counter-scale only these virtual screen emitters so changing room
        # brightness dims the authored room but not the screen reflection.
        exposure_compensation = 2.0 ** (-max(
            -8.0, min(8.0, float(self._filament_scene_exposure))
        ))
        intensity = max(
            0.0, float(self._environment_screen_area_light_intensity)
        ) * exposure_compensation
        applied = setter(
            tuple(float(value) for value in center),
            tuple(float(value) for value in normal),
            tuple(float(value) for value in color),
            half_width=width * 0.5, half_height=height * 0.5,
            intensity=intensity,
            enabled=True,
        )
        if not applied:
            return
        self._environment_screen_light_applied = True
        status = str(metadata.get("screen_light_sample_path", "unknown"))
        if status != self._environment_screen_light_status:
            self._environment_screen_light_status = status
            print(
                "[OpenXRViewer] Filament room screen reflection active: "
                f"sample={status} mode=screen_area "
                f"intensity={intensity:.2f} luminance={luminance:.3f} "
                "environment_only=True",
                flush=True,
            )

    def _apply_runtime_headset_identity(self, properties: Any) -> None:
        """Correct stale GUI presets from the live OpenXR system identity."""
        raw_name = getattr(properties, "system_name", "")
        if isinstance(raw_name, bytes):
            system_name = raw_name.decode("utf-8", errors="replace").strip()
        else:
            system_name = str(raw_name or "").strip()
        detected = detect_xr_headset_preset(system_name)
        self._runtime_system_name = system_name
        if detected is None:
            print(
                "[OpenXRViewer] Headset runtime identity: "
                f"{system_name or 'unknown'} (using configured preset "
                f"{self._headset_preset.key})",
                flush=True,
            )
            return
        configured_key = self._headset_preset.key
        controller_model = (
            controller_model_for_xr_headset(detected.key)
            or self.config.controller_model
        )
        if (
            detected.key == configured_key
            and str(controller_model).strip().casefold()
            == str(self.config.controller_model).strip().casefold()
        ):
            print(
                "[OpenXRViewer] Headset runtime identity: "
                f"{system_name} -> {detected.key} (configured preset matches)",
                flush=True,
            )
            return
        render_scale = (
            float(detected.recommended_render_scale)
            if self.config.render_scale_auto
            else float(self.config.render_scale)
        )
        self._headset_preset = detected
        # Runtime identity may correct the HMD profile and controller brand,
        # but it must not overwrite the user's authored/persisted screen
        # geometry. Doing so changes Glow placement and screen scale between
        # launches even though the scene itself did not change.
        self.config = replace(
            self.config,
            headset_model=detected.key,
            controller_model=controller_model,
            render_scale=render_scale,
            filament_screen_width=float(self.config.filament_screen_width),
            filament_screen_distance=float(self.config.filament_screen_distance),
        )
        brand = select_controller_brand(self._controller_brands, controller_model)
        self._controller_brand = brand
        self._controller_calibration_offset = np.asarray(
            brand.offset if brand is not None else (0.0, 0.0, 0.0),
            dtype=np.float64,
        )
        self._controller_calibration_rotation_deg = float(
            brand.rotation_deg if brand is not None else 0.0
        )
        print(
            "[OpenXRViewer] Headset runtime identity corrected: "
            f"{system_name} selected={detected.key} previous={configured_key} "
            f"render_scale={render_scale:.2f} "
            f"screen={self.config.filament_screen_width:.2f}m "
            f"distance={self.config.filament_screen_distance:.2f}m "
            f"controller={controller_model}",
            flush=True,
        )

    def initialize(self) -> None:
        if self._initialized:
            return
        self.exit_requested = False
        self.frame_count = 0
        self.session_state = None
        self.xr = _import_openxr()
        self._activate_rocm_openxr_stable_path()
        xr = self.xr
        available_extensions = {
            _decode_name(item.extension_name)
            for item in xr.enumerate_instance_extension_properties()
        }
        if self._VULKAN_EXTENSION not in available_extensions:
            raise OpenXrVulkanUnavailableError(
                f"OpenXR runtime does not expose {self._VULKAN_EXTENSION}"
            )

        optional_equirect = getattr(
            xr, "KHR_COMPOSITION_LAYER_EQUIRECT2_EXTENSION_NAME", None
        )
        optional_cylinder = getattr(
            xr, "KHR_COMPOSITION_LAYER_CYLINDER_EXTENSION_NAME", None
        )
        optional_refresh_rate = getattr(
            xr, "FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME", None
        )
        enabled_extensions = [self._VULKAN_EXTENSION]
        time_extension = "XR_KHR_win32_convert_performance_counter_time"
        self._performance_counter_time_supported = bool(
            os.name == "nt" and time_extension in available_extensions
            and hasattr(xr, "convert_time_to_win32_performance_counter_khr")
        )
        if self._performance_counter_time_supported:
            enabled_extensions.append(time_extension)
        print(
            "[OpenXRViewer] Media presentation clock: "
            + (
                "OpenXR predicted display -> QPC"
                if self._performance_counter_time_supported else "submitted-frame fallback"
            ),
            flush=True,
        )
        if optional_equirect and optional_equirect in available_extensions:
            enabled_extensions.append(optional_equirect)
            self._openxr_equirect_supported = hasattr(
                xr, "CompositionLayerEquirect2KHR"
            )
        self._openxr_cylinder_supported = bool(
            optional_cylinder
            and optional_cylinder in available_extensions
            and hasattr(xr, "CompositionLayerCylinderKHR")
        )
        if self._openxr_cylinder_supported:
            enabled_extensions.append(optional_cylinder)
        self._display_refresh_rate_supported = bool(
            optional_refresh_rate
            and optional_refresh_rate in available_extensions
            and hasattr(xr, "enumerate_display_refresh_rates_fb")
            and hasattr(xr, "request_display_refresh_rate_fb")
        )
        if self._display_refresh_rate_supported:
            enabled_extensions.append(optional_refresh_rate)
        print(
            "[OpenXRViewer] Display refresh-rate capability: "
            f"extension={bool(optional_refresh_rate and optional_refresh_rate in available_extensions)} "
            f"active={self._display_refresh_rate_supported}",
            flush=True,
        )
        print(
            "[OpenXRViewer] Equirect background capability: "
            f"extension={bool(optional_equirect and optional_equirect in available_extensions)} "
            f"binding={hasattr(xr, 'CompositionLayerEquirect2KHR')} "
            f"active={self._openxr_equirect_supported}",
            flush=True,
        )
        print(
            "[OpenXRViewer] Cylinder overlay capability: "
            f"extension={bool(optional_cylinder and optional_cylinder in available_extensions)} "
            f"binding={hasattr(xr, 'CompositionLayerCylinderKHR')} "
            f"active={self._openxr_cylinder_supported}",
            flush=True,
        )
        try:
            self.instance = xr.create_instance(
                xr.InstanceCreateInfo(
                    application_info=xr.ApplicationInfo(
                        application_name=self.config.application_name,
                        application_version=1,
                        engine_name="D2S",
                        engine_version=1,
                        api_version=xr.Version(1, 0, 0),
                    ),
                    enabled_extension_names=enabled_extensions,
                )
            )
            runtime_properties = xr.get_instance_properties(self.instance)
            runtime_name = runtime_properties.runtime_name
            if isinstance(runtime_name, bytes):
                runtime_name = runtime_name.decode("utf-8", errors="replace")
            self._openxr_runtime_name = str(runtime_name or "")
            print(
                f"[OpenXRViewer] OpenXR runtime selected: {runtime_name} "
                f"(XR_RUNTIME_JSON={os.environ.get('XR_RUNTIME_JSON', 'system default')})",
                flush=True,
            )
            self.system_id = xr.get_system(
                self.instance,
                xr.SystemGetInfo(form_factor=xr.FormFactor.HEAD_MOUNTED_DISPLAY),
            )
            self._screen_quad_max_extent = None
            try:
                system_properties = xr.get_system_properties(
                    self.instance, self.system_id
                )
                self._apply_runtime_headset_identity(system_properties)
                graphics = getattr(system_properties, "graphics_properties", None)
                width = int(getattr(graphics, "max_swapchain_image_width", 0) or 0)
                height = int(getattr(graphics, "max_swapchain_image_height", 0) or 0)
                if min(width, height) >= 16:
                    self._screen_quad_max_extent = (width, height)
            except Exception as exc:
                print(
                    "[OpenXRViewer] Headset runtime identity unavailable: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            requirements = _get_vulkan_graphics_requirements2(
                xr, self.instance, self.system_id
            )
            api_version = _select_vulkan_api_version(
                requirements, self.config.requested_vulkan_version
            )
            self._create_vulkan_objects(api_version)
            self._create_session_and_swapchains()
            self._prewarm_vulkan_glow_source()
            self._report_projection_composer_boundary()
            self._xr_instance = self.instance
            self._xr_session = self.session
            self._xr_space = self.reference_space
            self._init_controller_actions()
            self._load_filament_profile()
            # Filament Engine and all resources remain owned by the Presenter
            # thread. Filament rejects rendering from a thread that was not
            # adopted by its JobSystem, so native GLB loading cannot migrate
            # the Engine to a background thread.
            self._initialize_filament_bridges()
            self._initialize_msdf_text_atlas()
            self._initialize_msdf_quad_renderer()
            self._configure_controller_guide_quad_fallback()
            if self._rocm_backend:
                # VDXR/AMD rejects tool-quad swapchain creation/enumeration
                # after the frame loop starts. Build the reusable pool at the
                # session startup boundary instead.
                self._precreate_tool_quad_swapchains()
            elif self._controller_guide_quad_fallback:
                # The native guide is now submitted as a pre-created OpenXR
                # callout Quad on NVIDIA as well. Reserve just that layer here;
                # creating it on the first tracked frame can make VDXR reject
                # the swapchain.
                self._precreate_tool_quad_swapchains(
                    keys_override=("controller_proxy_callout", "screen_crop_handles"),
                )
            else:
                self._precreate_tool_quad_swapchains(keys_override=("screen_crop_handles",))
            adjustment_keys = _WINDOW_CURSOR_QUAD_KEYS
            if not self._tool_quads_disabled():
                adjustment_keys += ("screen_osd",)
            self._precreate_tool_quad_swapchains(keys_override=adjustment_keys)
            self._initialized = True
        except Exception:
            self.close()
            raise

    def poll_events(self, *, allow_begin: bool = True) -> None:
        self._ensure_initialized()
        xr = self.xr
        while True:
            try:
                event = xr.poll_event(self.instance)
            except xr.EventUnavailable:
                return

            if event.type == xr.StructureType.EVENT_DATA_SESSION_STATE_CHANGED:
                changed = ctypes.cast(
                    ctypes.byref(event),
                    ctypes.POINTER(xr.EventDataSessionStateChanged),
                ).contents
                focused = getattr(xr.SessionState, "FOCUSED", None)
                if focused is not None and self.session_state == focused and changed.state != focused:
                    self._cancel_blank_crop_trigger()
                self.session_state = changed.state
                if changed.state == xr.SessionState.READY and not self.session_running and allow_begin:
                    xr.begin_session(
                        self.session,
                        xr.SessionBeginInfo(
                            primary_view_configuration_type=self._view_configuration_type
                        ),
                    )
                    self.session_running = True
                elif changed.state == xr.SessionState.STOPPING and self.session_running:
                    xr.end_session(self.session)
                    self.session_running = False
                elif changed.state in (
                    xr.SessionState.EXITING,
                    xr.SessionState.LOSS_PENDING,
                ):
                    self.exit_requested = True
            elif allow_begin and event.type == xr.StructureType.EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING:
                self._recreate_reference_space_after_runtime_change()
            elif event.type == xr.StructureType.EVENT_DATA_INSTANCE_LOSS_PENDING:
                self.exit_requested = True

    def _invalidate_cached_composition_layers(self) -> None:
        """Drop layers that still carry a destroyed reference-space handle."""
        self._last_quad_layers = []
        self._last_screen_quad_layers = []
        self._last_screen_quad_geometry = None
        self._last_screen_layer_mode = None
        self._screen_quad_reprojection_frame_id = None
        self._screen_quad_reprojection_active = False

    def _recreate_reference_space_after_runtime_change(self) -> None:
        """Recreate the base XR space after a runtime relocation event."""
        self._invalidate_cached_composition_layers()
        self._reset_settings_menu_grab()
        self._filament_screen_head_initialized = False
        if self.xr is None or self.session is None or self._reference_space_type is None:
            self._profile_space_applied = False
            return
        try:
            new_space = self.xr.create_reference_space(
                self.session,
                self.xr.ReferenceSpaceCreateInfo(
                    reference_space_type=self._reference_space_type
                ),
            )
        except Exception as exc:
            # Keep the current space alive if the runtime cannot create a
            # replacement; the next valid view will retry profile application.
            print(
                f"[OpenXRViewer] Reference space change pending; "
                f"recreate failed: {exc}",
                flush=True,
            )
            self._profile_space_applied = False
            return
        old_space = self.reference_space
        self.reference_space = new_space
        self._xr_space = new_space
        self._profile_space_applied = False
        self._profile_space_calibration_pass = 0
        self._profile_space_pose_in_reference = np.eye(4, dtype=np.float32)
        self._profile_reference_head_anchor = None
        self._profile_space_preserve_anchor = False
        self._profile_initial_head = None
        self._profile_alignment_logged = False
        self._head_position_w = None
        self._head_forward_w = None
        print(
            "[OpenXRViewer] Reference space change accepted: "
            "runtime recenter will be combined with the active room seat",
            flush=True,
        )
        if old_space is not None:
            try:
                self.xr.destroy_space(old_space)
            except Exception:
                pass

    def run_frame(self) -> bool:
        frame_started = time.perf_counter()
        pre_end = wait_end = input_end = render_end = frame_end = 0.0
        end_duration = 0.0
        self._ensure_initialized()
        events_started = time.perf_counter()
        self.poll_events()
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_events", time.perf_counter() - events_started
            )
        if self.exit_requested:
            return False
        if self._vulkan_device_is_lost():
            self._request_fatal_device_loss()
            return False
        self._pump_desktop_settings_actions()
        self._pump_main_gui_openxr_controls_request()
        pre_end = time.perf_counter()
        if not self.session_running:
            self._notify_headset_waiting()
            time.sleep(0.01)
            return True

        xr = self.xr
        # Apply a released menu slider at the frame boundary, before the next
        # xrWaitFrame/xrBeginFrame pair. Swapchain dimensions are immutable.
        self._apply_pending_openxr_render_scale()
        self._publish_desktop_settings_snapshot()
        wait_started = time.perf_counter()
        frame_state = xr.wait_frame(self.session)
        wait_end = time.perf_counter()
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_wait_frame", time.perf_counter() - wait_started
            )
        # Keep xrWaitFrame at the frame boundary. Runtime-output conversion can
        # enqueue Vulkan work and must not delay the runtime's pacing decision.
        commands_started = time.perf_counter()
        self._drain_presenter_commands()
        if self._vulkan_device_is_lost():
            self._request_fatal_device_loss()
            return False
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_presenter_commands", time.perf_counter() - commands_started
            )
        if self._on_breakdown_inc is not None:
            self._on_breakdown_inc("openxr_loop", 1)
            self._on_breakdown_inc(
                "openxr_should_render" if frame_state.should_render else "openxr_no_render",
                1,
            )
        # The runtime display period, not CPU/GPU workload, owns the media
        # half-tick tolerance even when no refresh-rate request was needed.
        predicted_period = self._openxr_float(getattr(frame_state, "predicted_display_period", 0)) * 1e-9
        if math.isfinite(predicted_period) and predicted_period > 0.0:
            self._display_period_s = predicted_period
        predicted_time = self._openxr_float(getattr(frame_state, "predicted_display_time", 0)) * 1e-9
        previous_present_time = self._media_present_time_s
        self._media_present_time_s = predicted_time if math.isfinite(predicted_time) and predicted_time > 0.0 else None
        self._media_predicted_perf_time = self._display_time_to_perf_counter(frame_state.predicted_display_time)
        if previous_present_time is not None and self._media_present_time_s is not None:
            if self._media_present_time_s < previous_present_time:
                self._media_next_present_at = 0.0
        previous_frame_now = self._frame_now
        self._frame_now = time.perf_counter()
        if previous_frame_now > 0.0:
            self._last_frame_dt = max(
                0.001, min(0.1, self._frame_now - previous_frame_now)
            )
        if frame_state.should_render:
            self._notify_headset_active()
        # shouldRender is a per-frame runtime hint, not a headset disconnect.
        # Preserve the latest stereo output for the next renderable XR tick;
        # session/form-factor loss is handled by the explicit waiting paths.
        # Begin promptly after the runtime's pacing decision; sample controller
        # input within the frame budget instead of delaying xr.begin_frame.
        begin_started = time.perf_counter()
        with getattr(self.vulkan, "_lock", nullcontext()):
            xr.begin_frame(self.session)
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_begin_frame", time.perf_counter() - begin_started
            )
        controls_started = time.perf_counter()
        try:
            # Physical input must release injected holds even if xrSyncActions
            # fails while the headset session is unfocused.
            self._physical_input_has_priority(controller_sample=False)
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc("openxr_input_sample", 1)
            self._sync_controller_inputs(1.0 / 90.0)
            self._physical_input_has_priority()
            controller_chord_consumed = self._update_controller_input_toggle()
            if not (
                self._controller_input_disabled
                or self._controller_toggle_wait_for_release
            ):
                self._update_aim_poses(frame_state.predicted_display_time)
                self._update_grip_poses(frame_state.predicted_display_time)
                self._smooth_controller_poses()
            self._grip_l_now = bool(
                self._controller_input(0).get("grip", 0.0) > 0.5
            )
            self._grip_r_now = bool(
                self._controller_input(1).get("grip", 0.0) > 0.5
            )
            if not controller_chord_consumed:
                self._refresh_openxr_media_state()
                self._sync_media_controller_mode()
                blank_crop_consumed = self._handle_blank_crop_trigger()
            else:
                self._cancel_blank_crop_trigger()
                blank_crop_consumed = False
            if blank_crop_consumed:
                self._pointer_resume_hand = None
            if not controller_chord_consumed and not blank_crop_consumed:
                window_consumed = False
                if self._screen_crop_editing and not self._settings_menu.visible:
                    crop_consumed = self._handle_screen_crop_input(allow_drag=True)
                    menu_consumed = (
                        not self._crop_hover and self._crop_drag is None
                        and not self._crop_wait_for_release and self._handle_settings_menu_input()
                    )
                else:
                    media_consumed = self._window_handle_grab is None and self._handle_media_overlay_input()
                    can_open_menu = self._settings_menu.visible or not self._crop_wait_for_release
                    window_consumed = self._handle_screen_window_input(allow_hover=not media_consumed)
                    menu_consumed = media_consumed or (
                        not window_consumed and can_open_menu and self._handle_settings_menu_input()
                    )
                    crop_consumed = self._handle_screen_crop_input(allow_drag=False)
                if menu_consumed or crop_consumed or window_consumed:
                    self._pointer_resume_hand = None
                else:
                    self._handle_keyboard_input()
                    self._handle_vulkan_pointer_input()
                if not crop_consumed and not window_consumed:
                    self._handle_controller_shortcuts(controller_toggle_checked=True)
                    self._handle_controller_guide_input(self._last_frame_dt)
            if self._crop_drag is None and self._window_handle_grab is None:
                self._persist_screen_state_if_changed()
            self._persist_openxr_settings_if_due()
            self._last_controller_input_error = None
        except Exception as exc:
            # Keep one bad optional input path from terminating XR, but make
            # the failure observable instead of silently disabling all
            # keyboard, drag, and shortcut handling for the session.
            error = f"{type(exc).__name__}: {exc}"
            if type(exc).__name__ == "SessionNotFocused":
                self._reset_controller_toggle_timer()
                self._cancel_blank_crop_trigger()
                self._clear_screen_window_handles()
                self._reset_settings_menu_grab()
                self._settings_menu_handle_until = 0.0
            if error != self._last_controller_input_error:
                self._last_controller_input_error = error
                if type(exc).__name__ == "SessionNotFocused":
                    message = (
                        "[OpenXRViewer] Controller input deferred: "
                        "OpenXR session is not focused"
                    )
                else:
                    message = f"[OpenXRViewer] Controller input update failed: {error}"
                print(
                    message,
                    flush=True,
                )
        finally:
            input_end = time.perf_counter()
            if self._on_breakdown_add_time is not None:
                self._on_breakdown_add_time(
                    "openxr_controls", input_end - controls_started
                )
        layer_structures: list[Any] = []
        layer_pointers: list[Any] = []
        primary_layer_pointers: list[Any] = []
        try:
            if frame_state.should_render:
                locate_started = time.perf_counter()
                locate_call_started = time.perf_counter()
                view_state, views = xr.locate_views(
                    self.session,
                    xr.ViewLocateInfo(
                        view_configuration_type=self._view_configuration_type,
                        display_time=frame_state.predicted_display_time,
                        space=self.reference_space,
                    ),
                )
                if self._on_breakdown_add_time is not None:
                    self._on_breakdown_add_time(
                        "openxr_locate_call", time.perf_counter() - locate_call_started
                    )
                valid_flags = (
                    xr.ViewStateFlags.POSITION_VALID_BIT
                    | xr.ViewStateFlags.ORIENTATION_VALID_BIT
                )
                if view_state.view_state_flags & valid_flags == valid_flags:
                    # The first rebase can race VDXR's STAGE-floor update. Apply at
                    # most one calibration pass per XR tick so the final pass uses
                    # the next frame's measured pose rather than another locate in
                    # the same runtime tick.
                    if self._apply_profile_reference_space(views):
                        locate_call_started = time.perf_counter()
                        view_state, views = xr.locate_views(
                            self.session,
                            xr.ViewLocateInfo(
                                view_configuration_type=self._view_configuration_type,
                                display_time=frame_state.predicted_display_time,
                                space=self.reference_space,
                            ),
                        )
                        if self._on_breakdown_add_time is not None:
                            self._on_breakdown_add_time(
                                "openxr_locate_call",
                                time.perf_counter() - locate_call_started,
                            )
                    view_prepare_started = time.perf_counter()
                    self._cache_head_position(views)
                    self._report_profile_alignment()
                    self._initialize_filament_screen_from_head()
                    if self._on_breakdown_add_time is not None:
                        self._on_breakdown_add_time(
                            "openxr_view_prepare",
                            time.perf_counter() - view_prepare_started,
                        )
                    output_lock_started = time.perf_counter()
                    output_frame = self._select_presentable_output_frame(
                        time.perf_counter()
                    )
                    if (
                        self._filament_multiview_projection_diagnostic
                        and output_frame is not None
                    ):
                        # This diagnostic renders only Filament. Do not retain
                        # an inference output as the displayed SBS frame when
                        # neither eye entered source-image sampling.
                        self._abort_output_frame(output_frame)
                        output_frame = None
                    if self._on_breakdown_add_time is not None:
                        self._on_breakdown_add_time(
                            "openxr_output_lock",
                            time.perf_counter() - output_lock_started,
                        )
                    metrics_started = time.perf_counter()
                    self._update_tool_overlay_metrics(output_frame)
                    if self._on_breakdown_add_time is not None:
                        self._on_breakdown_add_time(
                            "openxr_overlay_metrics",
                            time.perf_counter() - metrics_started,
                        )
                    # Match the legacy frame gate: runtime rendering readiness
                    # is separate from the availability of a fresh stereo frame.
                    if (
                        output_frame is None
                        and not self._has_presented_frame
                        and not self._projection_array_eye_diagnostic
                        and not self._vulkan_multiview_eye_diagnostic
                        and not self._filament_multiview_projection_diagnostic
                    ):
                        if not self._source_frame_wait_logged:
                            self._source_frame_wait_logged = True
                            print(
                                "[OpenXRViewer] OpenXR render ready; "
                                "waiting for first runtime eye frame",
                                flush=True,
                            )
                        layer = None
                    else:
                        self._source_frame_wait_logged = False
                        # Render the world at the current headset pose on
                        # every XR tick; only inference input may be reused.
                        projection_started = time.perf_counter()
                        layer = self._render_projection_layer(views, output_frame)
                        if self._on_breakdown_add_time is not None:
                            self._on_breakdown_add_time(
                                "openxr_projection_layer",
                                time.perf_counter() - projection_started,
                            )
                    if layer is not None or self._last_screen_quad_layers:
                        layer_assembly_started = time.perf_counter()
                        panorama_layer = self._prepare_panorama_layer()
                        if panorama_layer is not None:
                            layer_structures.insert(0, panorama_layer)
                            panorama_pointer = ctypes.pointer(panorama_layer)
                            layer_pointers.insert(0, panorama_pointer)
                            primary_layer_pointers.insert(0, panorama_pointer)
                        if layer is not None:
                            layer_structures.append(layer)
                            projection_pointer = ctypes.pointer(layer)
                            layer_pointers.append(projection_pointer)
                            primary_layer_pointers.append(projection_pointer)
                        try:
                            quad_started = time.perf_counter()
                            self._last_quad_layers = self._render_quad_layers(output_frame)
                            if self._on_breakdown_add_time is not None:
                                self._on_breakdown_add_time(
                                    "openxr_quad_total",
                                    time.perf_counter() - quad_started,
                                )
                            if (
                                self._preview_queue is not None
                                and layer is None
                                and self._screen_quad_reprojection_active
                            ):
                                self._submit_quad_only_preview(views, output_frame)
                            if (
                                output_frame is not None
                                and not output_frame.metadata.get("_vulkan_release_attempted")
                            ):
                                # Projection still needs the GPU frame (including Glow)
                                # on the next XR tick, even if the Quad can be reused.
                                commit_started = time.perf_counter()
                                self._commit_output_frame(output_frame)
                                if self._on_breakdown_add_time is not None:
                                    self._on_breakdown_add_time(
                                        "openxr_output_commit",
                                        time.perf_counter() - commit_started,
                                    )
                        except Exception:
                            if output_frame is not None:
                                self._abort_output_frame(output_frame)
                            raise
                        self._has_presented_frame = True
                        layer_pointers_started = time.perf_counter()
                        controller_layer = self._render_controller_composition_layer(
                            views
                        )
                        controller_proxy_layer = self._render_vulkan_controller_proxy_layer(
                            views
                        )
                        ordered_layers = self._order_quad_and_controller_layers(controller_layer, controller_proxy_layer)
                        # Retain the ctypes payloads; composition order comes from layer_pointers.
                        layer_structures.extend(self._last_quad_layers)
                        layer_structures.extend(
                            item for item in (controller_layer, controller_proxy_layer) if item is not None
                        )
                        layer_pointers.extend(ctypes.pointer(item) for item in ordered_layers)
                        if self._on_breakdown_add_time is not None:
                            self._on_breakdown_add_time(
                                "openxr_layer_pointers",
                                time.perf_counter() - layer_pointers_started,
                            )
                        if self._on_breakdown_add_time is not None:
                            self._on_breakdown_add_time(
                                "openxr_layer_assembly",
                                time.perf_counter() - layer_assembly_started,
                            )
                if self._on_breakdown_add_time is not None:
                    self._on_breakdown_add_time(
                        "openxr_locate_total", time.perf_counter() - locate_started
                    )
        finally:
            render_end = time.perf_counter()
            if not bool(getattr(self.vulkan, "device_lost", False)):
                end_started = time.perf_counter()
                self._end_openxr_frame(
                    frame_state.predicted_display_time,
                    layer_pointers,
                    fallback_layer_pointers=primary_layer_pointers,
                )
                end_duration = time.perf_counter() - end_started
                if layer_pointers:
                    if self._displayed_output is not None:
                        owner = getattr(self._on_controller_shortcut, "__self__", None)
                        feedback = getattr(owner, "on_media_presented", None)
                        if callable(feedback):
                            clock_provider = getattr(owner, "media_presentation_clock", None)
                            clock = clock_provider() if callable(clock_provider) else {}
                            feedback_at, feedback_clock = self._media_feedback_clock(
                                self._media_predicted_perf_time, time.perf_counter(),
                                first_pending=clock.get("anchor_at") is None,
                            )
                            feedback(
                                {**(self._displayed_output.metadata or {}),
                                 "media_display_fps": 1.0 / self._display_period_s if self._display_period_s else 0.0,
                                 "media_feedback_clock": feedback_clock},
                                feedback_at,
                            )
                    self._record_xr_presented_frame()
                if self._on_breakdown_add_time is not None:
                    self._on_breakdown_add_time(
                        "openxr_end_frame", time.perf_counter() - end_started
                    )
        frame_end = time.perf_counter()
        if (
            _XR_SLOW_TRACE
            and pre_end > 0.0
            and wait_end > 0.0
            and input_end > 0.0
            and frame_end - frame_started >= _XR_SLOW_THRESHOLD_S
        ):
            print(
                "[XrSlow] "
                f"total={(frame_end - frame_started) * 1000.0:.1f}ms "
                f"pre={(pre_end - frame_started) * 1000.0:.1f} "
                f"wait={(wait_end - pre_end) * 1000.0:.1f} "
                f"input={(input_end - wait_end) * 1000.0:.1f} "
                f"render={(render_end - input_end) * 1000.0:.1f} "
                f"end={end_duration * 1000.0:.1f}",
                flush=True,
            )
        self.frame_count += 1
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_frame_total", frame_end - frame_started
            )
        return not self.exit_requested

    def _media_feedback_clock(self, predicted_at: float | None, submitted_at: float, *, first_pending: bool):
        """Do not anchor playback before a late first image was even submitted."""
        if not self._performance_counter_time_supported or predicted_at is None:
            return submitted_at, "submitted_frame_fallback"
        period = float(self._display_period_s or self._last_frame_dt)
        if first_pending and predicted_at < submitted_at - 0.5 * period:
            # Shader/WSI initialization can miss the first predicted tick.
            # Its physical scanout time is unknown; report a submission epoch
            # rather than advancing source time during that initialization.
            return submitted_at, "late_first_submission_fallback"
        return predicted_at, "xr_predicted_display_qpc"

    def _display_time_to_perf_counter(self, display_time: Any) -> float:
        """Map runtime display XrTime to the audio callback's host clock."""
        if not self._performance_counter_time_supported:
            return time.perf_counter()
        try:
            if not self._qpc_frequency:
                frequency = ctypes.c_longlong()
                counter = ctypes.c_longlong()
                kernel = ctypes.windll.kernel32
                if not kernel.QueryPerformanceFrequency(ctypes.byref(frequency)):
                    raise OSError("QueryPerformanceFrequency failed")
                if not kernel.QueryPerformanceCounter(ctypes.byref(counter)):
                    raise OSError("QueryPerformanceCounter failed")
                self._qpc_frequency = int(frequency.value)
                self._qpc_to_perf_offset = time.perf_counter() - counter.value / self._qpc_frequency
            counter = self.xr.convert_time_to_win32_performance_counter_khr(self.instance, display_time)
            return self._openxr_float(counter) / self._qpc_frequency + self._qpc_to_perf_offset
        except Exception as exc:
            self._performance_counter_time_supported = False
            print(f"[OpenXRViewer] Display/audio time conversion unavailable: {exc}", flush=True)
            return time.perf_counter()

    def _end_openxr_frame(
        self,
        display_time: Any,
        layer_pointers: list[Any],
        *,
        fallback_layer_pointers: list[Any] | None = None,
    ) -> None:
        """End an XR frame without letting an optional layer hide the screen."""
        end_info = self.xr.FrameEndInfo(
            display_time=display_time,
            environment_blend_mode=self._environment_blend_mode,
            layer_count=len(layer_pointers),
            layers=layer_pointers or None,
        )
        try:
            with getattr(self.vulkan, "_lock", nullcontext()):
                self.xr.end_frame(self.session, end_info)
        except Exception as exc:
            # VDXR can reject a cached quad/projection sub-image after a
            # render-scale or controller-scene rebuild.  The frame is still
            # valid if submitted without optional composition layers; this
            # keeps one bad layer from killing the presenter thread.
            error_name = type(exc).__name__
            if error_name != "SwapchainRectInvalidError":
                raise
            if not self._xr_invalid_rect_recovery_logged:
                self._xr_invalid_rect_recovery_logged = True
                print(
                    "[OpenXRViewer] OpenXR rejected a composition rect; "
                    "retrying the frame without optional layers",
                    flush=True,
                )
            recovery_layers = fallback_layer_pointers or []
            recovery_info = self.xr.FrameEndInfo(
                display_time=display_time,
                environment_blend_mode=self._environment_blend_mode,
                layer_count=len(recovery_layers),
                layers=recovery_layers or None,
            )
            with getattr(self.vulkan, "_lock", nullcontext()):
                self.xr.end_frame(self.session, recovery_info)

    def _set_shortcut_panel(self, name: str | None) -> None:
        # Menu/A cycle: hidden -> FPS -> FPS + screen-side shortcut guide -> hidden.
        # The screen overlays stay anchored to the screen, with FPS at its lower-left.
        self._hand_panel_cycle = 0
        self._hand_fps_visible = False
        self._hand_operation_guide_visible = False
        self._fps_overlay_visible = name in {"fps", "guide"}
        self._screen_operation_guide_visible = name == "guide"
        self._aperture_visible = name == "aperture"
        self._operation_guide_visible = self._screen_operation_guide_visible

    def _set_hand_shortcut_panel(self, name: str | None) -> None:
        # Retain compatibility for callers from the legacy B-panel path.
        self._hand_fps_visible = name == "fps"
        self._hand_operation_guide_visible = name == "guide"
        self._operation_guide_visible = (
            self._screen_operation_guide_visible
            or self._hand_operation_guide_visible
        )

    def _set_shortcut_skybox_brightness(self, brightness: float) -> None:
        self._filament_skybox_brightness = max(0.0, float(brightness))
        if self.filament_bridge is not None:
            self.filament_bridge.set_skybox_brightness(
                self._filament_skybox_brightness
            )

    def _apply_filament_scene_exposure_to_bridge(self, bridge=None) -> None:
        """Apply exposure only when Filament owns the final color pipeline."""
        bridge = self.filament_bridge if bridge is None else bridge
        if bridge is None or self._multiview_active:
            # The layered producer must keep Filament post-processing disabled;
            # VulkanProjectionScreenPass applies this exposure once during the
            # final HDR resolve. Calling the native setter here would rebuild
            # ColorGrading and force the multiview room View back to PP=true.
            return
        bridge.set_scene_exposure(self._filament_scene_exposure)

    def _configured_filament_glow_mode(self) -> str | None:
        """Return an explicit configured Glow mode before a profile is loaded."""
        env_glow_mode = os.environ.get("D2S_OPENXR_GLOW_MODE")
        if env_glow_mode:
            return self._normalize_filament_glow_mode(env_glow_mode)
        persisted_modes = getattr(self.config, "filament_glow_modes", {})
        if (
            isinstance(persisted_modes, dict)
            and self._filament_screen_state_environment in persisted_modes
        ):
            return self._normalize_filament_glow_mode(
                persisted_modes.get(self._filament_screen_state_environment)
            )
        return None

    @staticmethod
    def _normalize_filament_glow_mode(value: Any) -> str:
        mode = str(value or "off").strip().lower()
        return {
            "none": "off",
            "false": "off",
            "0": "off",
            "screen": "glow",
        }.get(mode, mode) if mode in {
            "off", "none", "false", "0", "screen", "surround",
            "glow", "veil",
        } else "off"

    def _apply_filament_glow_profile_fields(self, values: dict[str, Any]) -> None:
        env_glow_mode = os.environ.get("D2S_OPENXR_GLOW_MODE")
        persisted_modes = getattr(self.config, "filament_glow_modes", {})
        persisted_glow_mode = None
        if (
            not env_glow_mode
            and isinstance(persisted_modes, dict)
            and self._filament_screen_state_environment in persisted_modes
        ):
            # PyYAML's YAML 1.1 resolver reads an unquoted ``off`` value as
            # boolean False. Normalize it before the truthiness check so an
            # explicitly saved OFF choice cannot fall through to the profile
            # default (normally Surround).
            persisted_glow_mode = self._normalize_filament_glow_mode(
                persisted_modes.get(self._filament_screen_state_environment)
            )
        override_mode = env_glow_mode or persisted_glow_mode
        if override_mode:
            values = {
                **dict(values or {}),
                "glow_mode": override_mode,
            }
        if "glow_mode" in values:
            self._filament_glow_mode = self._normalize_filament_glow_mode(
                values.get("glow_mode")
            )
        persisted_transparencies = getattr(
            self.config, "filament_glow_transparencies", {}
        )
        persisted_transparency = None
        if isinstance(persisted_transparencies, dict):
            persisted_transparency = persisted_transparencies.get(
                self._filament_screen_state_environment
            )
        for key, attribute, minimum, maximum in (
            ("glow_intensity", "_filament_glow_intensity", 0.0, None),
            ("glow_width", "_filament_glow_width", 0.0, None),
            ("glow_intensity_multiplier", "_filament_glow_intensity_multiplier", 0.0, None),
            ("glow_shell_intensity_multiplier", "_filament_glow_shell_intensity_multiplier", 0.0, None),
            ("glow_shell_radius", "_filament_glow_shell_radius", 0.0, None),
            ("glow_shell_height", "_filament_glow_shell_height", 0.0, None),
            ("veil_intensity", "_veil_intensity", 0.0, None),
            ("veil_alpha", "_veil_alpha", 0.0, 1.0),
        ):
            if key not in values:
                continue
            try:
                number = max(float(minimum), float(values[key]))
                if maximum is not None:
                    number = min(float(maximum), number)
                setattr(self, attribute, number)
            except (TypeError, ValueError):
                continue
        if persisted_transparency is not None:
            try:
                transparency = min(
                    1.0, max(0.0, float(persisted_transparency))
                )
                self._veil_alpha = 1.0 - transparency
            except (TypeError, ValueError):
                pass
        if override_mode:
            # Profile values provide the authored defaults. An environment
            # override (including a persisted OFF choice) must also update
            # the derived multipliers so the saved choice is effective.
            self._set_filament_glow_mode(override_mode)

    def _cycle_filament_glow_mode(self) -> None:
        modes = ("surround", "glow", "veil", "off")
        current = self._normalize_filament_glow_mode(self._filament_glow_mode)
        if current not in modes:
            current = (
                "glow"
                if float(self._filament_glow_intensity_multiplier) > 0.0
                else "off"
            )
        next_mode = modes[(modes.index(current) + 1) % len(modes)]
        self._set_filament_glow_mode(next_mode, persist=True)

    def _set_filament_glow_mode(self, mode: str, *, persist: bool = False) -> None:
        next_mode = self._normalize_filament_glow_mode(mode)
        self._filament_glow_mode = next_mode
        if next_mode == "off":
            self._filament_glow_intensity_multiplier = 0.0
            self._filament_glow_shell_intensity_multiplier = 0.0
        elif next_mode == "surround":
            self._filament_glow_intensity_multiplier = 0.0
            if self._filament_glow_shell_intensity_multiplier <= 0.0:
                self._filament_glow_shell_intensity_multiplier = (
                    self._filament_glow_shell_default_multiplier
                )
        else:
            self._filament_glow_shell_intensity_multiplier = 0.0
        if (
            next_mode not in {"off", "surround"}
            and self._filament_glow_intensity_multiplier <= 0.0
        ):
            self._filament_glow_intensity_multiplier = (
                self._filament_glow_default_multiplier
            )
        label = {
            "surround": "Surround Glow",
            "glow": "Glow",
            "veil": "Veil",
            "off": "Off",
        }[next_mode]
        self._preset_name_overlay = label
        self._preset_osd_show_t = time.perf_counter()
        self._last_filament_glow_status = None
        if persist:
            self._persist_filament_glow_mode()
        print(f"[OpenXRViewer] Glow mode: {next_mode}", flush=True)

    def _persist_filament_glow_mode(self) -> None:
        """Persist the user-selected glow mode for the active environment."""
        if (
            not self._filament_glow_environment_enabled
            or not callable(self._on_controller_shortcut)
        ):
            return
        environment = str(
            self._filament_screen_state_environment or "Default"
        ).strip() or "Default"
        mode = self._normalize_filament_glow_mode(self._filament_glow_mode)
        handled = bool(
            self._on_controller_shortcut(
                "persist_openxr_glow_mode",
                environment=environment,
                mode=mode,
            )
        )
        if handled:
            modes = getattr(self.config, "filament_glow_modes", {})
            if not isinstance(modes, dict):
                modes = {}
                self.config.filament_glow_modes = modes
            modes[environment] = mode

    def _persist_filament_glow_transparency(self) -> None:
        """Persist the user-selected glow transparency for the active environment."""
        if (
            not self._filament_glow_environment_enabled
            or not callable(self._on_controller_shortcut)
        ):
            return
        environment = str(
            self._filament_screen_state_environment or "Default"
        ).strip() or "Default"
        transparency = min(1.0, max(0.0, 1.0 - float(self._veil_alpha)))
        handled = bool(
            self._on_controller_shortcut(
                "persist_openxr_glow_transparency",
                environment=environment,
                transparency=transparency,
            )
        )
        if handled:
            transparencies = getattr(
                self.config, "filament_glow_transparencies", {}
            )
            if not isinstance(transparencies, dict):
                transparencies = {}
                self.config.filament_glow_transparencies = transparencies
            transparencies[environment] = transparency

    def _apply_filament_lighting_preset(
        self, preset: dict[str, Any], *, apply_bridge: bool = True
    ) -> None:
        """Apply the legacy environment lighting-preset fields to Filament."""
        if not isinstance(preset, dict):
            return
        for key, attribute in (
            ("preview_exposure", "_filament_scene_exposure"),
            ("preview_skybox_brightness", "_filament_skybox_brightness"),
            ("controller_head_light_intensity", "_filament_fill_light_intensity"),
            ("env_ambient_light_intensity_lux", "_filament_ambient_light_intensity_lux"),
            ("controller_ambient_light_intensity_lux", "_controller_ambient_light_intensity_lux"),
            ("controller_hdr_ambient_light_intensity_lux", "_controller_hdr_ambient_light_intensity_lux"),
            ("controller_light_intensity_candela", "_controller_light_intensity_candela"),
            ("controller_head_light_weight", "_controller_head_light_weight"),
            ("controller_top_light_weight", "_controller_top_light_weight"),
            ("controller_head_light_falloff", "_controller_head_light_falloff"),
            ("controller_top_light_falloff", "_controller_top_light_falloff"),
            ("controller_screen_light_intensity_lux", "_controller_screen_light_intensity_lux"),
            ("controller_screen_light_saturation", "_controller_screen_light_saturation"),
            ("controller_screen_light_max_luminance", "_controller_screen_light_max_luminance"),
            ("controller_screen_light_smoothing_seconds", "_controller_screen_light_smoothing_seconds"),
            ("controller_screen_light_sample_hz", "_controller_screen_light_sample_hz"),
            ("environment_screen_light_intensity_candela", "_environment_screen_light_intensity_candela"),
            ("environment_screen_light_saturation", "_environment_screen_light_saturation"),
            ("environment_screen_light_max_luminance", "_environment_screen_light_max_luminance"),
            ("environment_screen_light_smoothing_seconds", "_environment_screen_light_smoothing_seconds"),
            ("environment_screen_light_sample_hz", "_environment_screen_light_sample_hz"),
            ("environment_screen_light_falloff", "_environment_screen_light_falloff"),
            ("environment_screen_light_offset", "_environment_screen_light_offset"),
            ("glow_sample_hz", "_filament_glow_sample_hz"),
            ("glow_smoothing_seconds", "_filament_glow_smoothing_seconds"),
        ):
            if key in preset:
                try:
                    setattr(self, attribute, float(preset[key]))
                except (TypeError, ValueError):
                    pass
        for keys, attribute in (
            (("env_ambient_color", "ambient_color"), "_filament_ambient_light_color"),
            (("controller_head_light_color", "env_head_light_color", "head_light_color"), "_filament_fill_light_color"),
            (("controller_ambient_light_color",), "_controller_ambient_light_color_override"),
            (("controller_hdr_ambient_light_color",), "_controller_hdr_ambient_light_color_override"),
            (("controller_top_light_color",), "_controller_top_light_color"),
            (("controller_head_light_offset",), "_controller_head_light_offset"),
            (("controller_top_light_offset",), "_controller_top_light_offset"),
        ):
            for key in keys:
                value = preset.get(key)
                if isinstance(value, (list, tuple)) and len(value) >= 3:
                    try:
                        setattr(self, attribute, tuple(float(item) for item in value[:3]))
                    except (TypeError, ValueError):
                        pass
                    break
        for key, attribute in (
            ("controller_head_light_cast_shadows", "_controller_head_light_cast_shadows"),
            ("controller_top_light_cast_shadows", "_controller_top_light_cast_shadows"),
            ("controller_screen_light_enabled", "_controller_screen_light_enabled"),
            ("controller_screen_light_cast_shadows", "_controller_screen_light_cast_shadows"),
            ("environment_screen_light_enabled", "_environment_screen_light_enabled"),
            ("environment_screen_light_cast_shadows", "_environment_screen_light_cast_shadows"),
        ):
            if key in preset:
                setattr(self, attribute, bool(preset[key]))
        direction = preset.get("env_fill_light_direction", preset.get("fill_light_direction"))
        if isinstance(direction, (list, tuple)) and len(direction) >= 3:
            try:
                self._filament_fill_light_direction = tuple(
                    float(item) for item in direction[:3]
                )
            except (TypeError, ValueError):
                pass
        for attribute in (
            "_filament_ambient_light_intensity_lux",
            "_controller_ambient_light_intensity_lux",
            "_controller_hdr_ambient_light_intensity_lux",
            "_controller_light_intensity_candela",
            "_controller_head_light_weight",
            "_controller_top_light_weight",
        ):
            setattr(self, attribute, max(0.0, float(getattr(self, attribute))))
        self._controller_head_light_falloff = max(
            0.001, float(self._controller_head_light_falloff)
        )
        self._controller_top_light_falloff = max(
            0.001, float(self._controller_top_light_falloff)
        )
        self._controller_screen_light_intensity_lux = max(
            0.0, float(self._controller_screen_light_intensity_lux)
        )
        self._controller_screen_light_saturation = max(
            0.0, min(1.0, float(self._controller_screen_light_saturation))
        )
        self._controller_screen_light_max_luminance = max(
            0.0, float(self._controller_screen_light_max_luminance)
        )
        self._controller_screen_light_smoothing_seconds = max(
            0.0, float(self._controller_screen_light_smoothing_seconds)
        )
        self._controller_screen_light_sample_hz = max(
            1.0, float(self._controller_screen_light_sample_hz)
        )
        self._environment_screen_light_intensity_candela = max(
            0.0, float(self._environment_screen_light_intensity_candela)
        )
        self._environment_screen_light_saturation = max(
            0.0, min(1.0, float(self._environment_screen_light_saturation))
        )
        self._environment_screen_light_max_luminance = max(
            0.0, float(self._environment_screen_light_max_luminance)
        )
        self._environment_screen_light_smoothing_seconds = max(
            0.0, float(self._environment_screen_light_smoothing_seconds)
        )
        self._environment_screen_light_sample_hz = max(
            1.0, float(self._environment_screen_light_sample_hz)
        )
        self._environment_screen_light_falloff = max(
            0.01, float(self._environment_screen_light_falloff)
        )
        self._environment_screen_light_offset = max(
            0.0, float(self._environment_screen_light_offset)
        )
        self._filament_glow_sample_hz = max(
            1.0, float(self._filament_glow_sample_hz)
        )
        self._filament_glow_smoothing_seconds = max(
            0.0, float(self._filament_glow_smoothing_seconds)
        )
        self._apply_filament_glow_profile_fields(preset)
        if not apply_bridge or self.filament_bridge is None:
            return
        bridge = self.filament_bridge
        self._apply_filament_scene_exposure_to_bridge(bridge)
        bridge.set_skybox_brightness(self._filament_skybox_brightness)
        self._apply_filament_bridge_lighting(bridge)

    def _cycle_shortcut_screen_preset(self) -> None:
        if self._filament_screen is None:
            return
        self._shortcut_screen_preset_index = (
            self._shortcut_screen_preset_index + 1
        ) % len(self._shortcut_screen_presets)
        self._apply_shortcut_screen_preset(self._shortcut_screen_preset_index)

    def _apply_shortcut_screen_preset(self, index: int) -> None:
        """Apply the legacy screen preset size, distance, and head-facing pose."""
        if self._filament_screen is None or not self._shortcut_screen_presets:
            return
        index = int(index) % len(self._shortcut_screen_presets)
        _name, width, distance = self._shortcut_screen_presets[index]
        old_position, old_width, old_height, rotation = self._filament_screen
        if self._head_position_w is not None and self._head_forward_w is not None:
            hx, hy, hz = self._head_position_w
            fx, _fy, fz = self._head_forward_w
            horizontal = math.sqrt(float(fx) * float(fx) + float(fz) * float(fz))
            if horizontal > 1e-4:
                fx /= horizontal
                fz /= horizontal
            else:
                fx, fz = 0.0, -1.0
            position = (
                float(hx) + float(fx) * float(distance),
                # Use the current tracked eye height; cached startup height
                # can be stale while a reference space is being recentered.
                float(hy),
                float(hz) + float(fz) * float(distance),
            )
            rotation = (
                math.degrees(math.atan2(-float(fx), -float(fz))),
                0.0,
                0.0,
            )
        else:
            position = (0.0, 0.0, -float(distance))
            rotation = (0.0, 0.0, 0.0)
        height = float(width) * float(old_height) / max(float(old_width), 1e-6)
        self._filament_screen = (
            tuple(float(value) for value in position),
            float(width),
            height,
            rotation,
        )
        self._preset_name_overlay = (
            f"{_name}  {float(width):.2f} x {float(height):.2f} m"
            f"  @ {float(distance):.2f} m"
        )
        self._preset_osd_show_t = time.perf_counter()

    def _recenter_filament_screen_to_head(self) -> None:
        """Face the current head direction while preserving screen size and distance."""
        if (
            self._filament_screen is None
            or self._head_position_w is None
            or self._head_forward_w is None
        ):
            return
        try:
            position, width, height, _rotation = self._filament_screen
            position = np.asarray(position, dtype=np.float64)
            head = np.asarray(self._head_position_w, dtype=np.float64)
            forward = np.asarray(self._head_forward_w, dtype=np.float64)
        except (TypeError, ValueError):
            return
        if (
            position.shape != (3,)
            or head.shape != (3,)
            or forward.shape != (3,)
            or not np.all(np.isfinite(position))
            or not np.all(np.isfinite(head))
            or not np.all(np.isfinite(forward))
        ):
            return

        forward_xz = forward[[0, 2]].copy()
        forward_length = float(np.linalg.norm(forward_xz))
        if not np.isfinite(forward_length) or forward_length <= 1e-4:
            forward_xz = np.asarray((0.0, -1.0), dtype=np.float64)
        else:
            forward_xz /= forward_length

        distance = float(np.linalg.norm(position[[0, 2]] - head[[0, 2]]))
        if not np.isfinite(distance) or distance < 0.25 or distance > 50.0:
            try:
                distance = float(self._shortcut_screen_presets[5][2])
            except (IndexError, TypeError, ValueError):
                distance = 2.5
            distance = max(0.25, distance)

        fx, fz = (float(value) for value in forward_xz)
        yaw = math.degrees(math.atan2(-fx, -fz))
        self._filament_screen = (
            (
                float(head[0]) + fx * distance,
                float(head[1]),
                float(head[2]) + fz * distance,
            ),
            float(width),
            float(height),
            (yaw, 0.0, 0.0),
        )
        self._reset_orientation_offsets()
        self._clear_screen_grab_anchors()
        self._anim_target_pan_x = None
        self._persist_screen_state(force=True)
        self._preset_name_overlay = "Screen Recentered"
        self._preset_osd_show_t = time.perf_counter()
        if self._keyboard_visible:
            self._recall_keyboard_layout()

    def _controller_callback_depth_strength(self) -> float | None:
        """Read the synchronously updated runtime value when available."""
        callback = self._on_controller_shortcut
        owner = getattr(callback, "__self__", None)
        context = getattr(owner, "context", None)
        state = getattr(context, "openxr_state", None)
        snapshot = getattr(state, "runtime_settings_snapshot", None)
        value = getattr(snapshot, "depth_strength", None)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return max(0.0, value)

    def _reset_controller_interaction_state(self, *, desktop_only: bool = False) -> None:
        """Release remote desktop holds and, unless requested, scene gestures."""
        self._pointer_resume_hand = None
        self._cancel_touch_contacts()
        for name, up_flag in (
            ("left", _MOUSEEVENTF_RIGHTUP),
            ("right", _MOUSEEVENTF_LEFTUP),
        ):
            button_vk = 0x02 if name == "left" else 0x01
            if self._pointer_state.get(name) != "idle" and not _physical_key_down(button_vk):
                _send_mouse_flags(up_flag)
            self._pointer_state[name] = "idle"
            self._pointer_press_time[name] = 0.0
            self._touch_trig_prev[name] = float(
                self._controller_input(0 if name == "left" else 1).get(
                    "trigger", 0.0
                ) or 0.0
            )

        for hand in ("l", "r"):
            held_key_attr = f"_kb_held_key_{hand}"
            held_mods_attr = f"_kb_held_mods_{hand}"
            held_mods = getattr(self, held_mods_attr, None)
            if held_mods is not None:
                try:
                    shift_dn, ctrl_dn, alt_dn, win_dn, key = held_mods
                    kbd = ctypes.windll.user32.keybd_event
                    if not _physical_key_down(int(key)):
                        kbd(int(key), 0, _KEYEVENTF_KEYUP, 0)
                    for active, virtual_key in (
                        (win_dn, 0x5B),
                        (alt_dn, 0x12),
                        (shift_dn, 0x10),
                        (ctrl_dn, 0x11),
                    ):
                        if active and not _physical_key_down(virtual_key):
                            kbd(virtual_key, 0, _KEYEVENTF_KEYUP, 0)
                except (AttributeError, OSError, TypeError, ValueError):
                    pass
            setattr(self, held_key_attr, None)
            setattr(self, held_mods_attr, None)
            setattr(self, f"_kb_trig_prev_{hand}", 0.0)
            setattr(self, f"_kb_rpt_t_{hand}", 0.0)
            setattr(self, f"_kb_rpt_n_{hand}", 0)

        if self._arrow_left_held or self._arrow_right_held:
            try:
                self._send_arrow_impl(0.0, "left", "right", deadzone=0.04)
            except (AttributeError, OSError):
                self._arrow_left_held = False
                self._arrow_right_held = False
        if self._arrow_up_held or self._arrow_down_held:
            try:
                self._send_arrow_impl(0.0, "up", "down", deadzone=0.04)
            except (AttributeError, OSError):
                self._arrow_up_held = False
                self._arrow_down_held = False

        if desktop_only:
            return

        self._cancel_blank_crop_trigger()
        self._media_overlay_trigger_down = [False, False]
        self._media_overlay_pending_selection = None
        self._media_overlay_scroll_drag_hand = None
        self._settings_menu_trigger_down = [False, False]
        if hasattr(self._settings_menu, "_trigger_down"):
            self._settings_menu._trigger_down = [False, False]
        self._settings_menu_cursor_hits = (None, None)
        self._reset_settings_menu_grab()
        self._grip_l_now = False
        self._grip_r_now = False
        self._grip_target_l = None
        self._grip_target_r = None
        self._both_grip_anchor = None
        self._keyboard_grab_anchor = None
        self._kb_grab_local_l = None
        self._kb_grab_local_r = None
        for name in self._shortcut_last:
            self._shortcut_last[name] = False
            self._shortcut_pressed_at[name] = 0.0
            self._shortcut_long_fired[name] = False
        self._guide_ab_started_at = 0.0
        self._guide_brand_switch_fired = False
        self._guide_calibration_fired = False
        self._guide_calibration_b_last = False

    def _media_player_mode_active(self) -> bool:
        """Disable desktop forwarding for file playback, including before state arrives."""
        owner = getattr(self._on_controller_shortcut, "__self__", None)
        context = getattr(owner, "context", None)
        capture_config = getattr(context, "capture_config", None)
        capture_mode = str(getattr(capture_config, "capture_mode", "")).strip().casefold()
        if capture_mode:
            return capture_mode in {"file", "video", "image"}
        return str(self._media_overlay_state.get("mode", "")).strip().casefold() in {
            "video", "image", "browser",
        }

    def _sync_media_controller_mode(self) -> None:
        media_mode = self._media_player_mode_active()
        if media_mode and not getattr(self, "_media_remote_input_blocked", False):
            # Release only injected desktop holds, not player/menu trigger state.
            self._reset_controller_interaction_state(desktop_only=True)
            self._release_locked_modifiers()
            if self._keyboard_visible:
                self._persist_panel_layout()
            self._keyboard_visible = False
            self._kb_hover_l = None
            self._kb_hover_r = None
            self._scroll_accum_x = 0.0
            self._scroll_accum_y = 0.0
            print("[OpenXRViewer] Media player: controller desktop forwarding disabled", flush=True)
        self._media_remote_input_blocked = media_mode

    def _dispatch_controller_shortcut(self, action: str, **values) -> None:
        """Apply shared shortcut actions to Vulkan-owned presentation state."""
        if self._media_player_mode_active() and action in {
            "toggle_keyboard", "arrow_axes", "copy", "cut", "paste", "enter",
        }:
            return
        if action == "cycle_status_panel":
            self._status_panel_cycle = (self._status_panel_cycle + 1) % 3
            self._set_shortcut_panel(
                (None, "fps", "guide")[self._status_panel_cycle]
            )
        elif action == "toggle_operation_guide":
            self._hand_operation_guide_visible = not bool(
                self._hand_operation_guide_visible
            )
            self._operation_guide_visible = (
                self._screen_operation_guide_visible
                or self._hand_operation_guide_visible
            )
        elif action == "controller_input_mode_changed":
            self._reset_controller_interaction_state()
            print(
                "[OpenXRViewer] Controller input "
                f"{'disabled' if values.get('disabled') else 'enabled'}",
                flush=True,
            )
        elif action == "toggle_keyboard":
            self._clear_screen_window_handles()
            self._keyboard_visible = not self._keyboard_visible
            self._keyboard_grab_anchor = None
            self._kb_grab_local_l = None
            self._kb_grab_local_r = None
            if self._keyboard_visible:
                if self._keyboard_world_position is None:
                    screen = self._effective_filament_screen()
                    screen_width = float(screen[1]) if screen is not None else 2.4
                    self._keyboard_width = max(0.3, min(4.0, screen_width * 0.8))
                    self._keyboard_height = self._keyboard_width * _KB_TEX_H / float(_KB_TEX_W)
                self._recall_keyboard_layout()
                self._keyboard_keys = []
                self._keyboard_texture_key = None
            else:
                self._persist_panel_layout()
        elif action == "reset_screen":
            if self._filament_screen_initial is not None and self._filament_screen is not None:
                initial = self._filament_screen_initial
                if self._operation_guide_environment_mode():
                    self._filament_screen = initial
                else:
                    position, width, height, _initial_rotation = initial
                    _old_position, _old_width, _old_height, rotation = self._filament_screen
                    self._filament_screen = (position, width, height, rotation)
                self._persist_screen_state(force=True)
                self._preset_name_overlay = "Screen Reset"
                self._preset_osd_show_t = time.perf_counter()
        elif action == "cycle_screen_preset":
            self._cycle_shortcut_screen_preset()
            self._persist_screen_state(force=True)
        elif action == "toggle_screen_shape":
            self._screen_curved = not self._screen_curved
            self._screen_curve_half_angle = 0.72 if self._screen_curved else 0.0
            self._preset_name_overlay = (
                "Curved Screen" if self._screen_curved else "Flat Screen"
            )
            self._preset_osd_show_t = time.perf_counter()
        elif action in {"toggle_background", "toggle_environment_background"}:
            if self._filament_skybox_brightness > 0.0:
                self._shortcut_saved_skybox_brightness = (
                    self._filament_skybox_brightness
                )
                self._set_shortcut_skybox_brightness(0.0)
            else:
                self._set_shortcut_skybox_brightness(
                    self._shortcut_saved_skybox_brightness or 1.0
                )
        elif action == "cycle_room_environment":
            self._cycle_room_environment()
        elif action == "toggle_passthrough":
            bridge = self.filament_bridge
            if bridge is None or not getattr(
                bridge, "passthrough_backdrop_abi_available", False
            ):
                self._unsupported_shortcut_actions.add(action)
                return
            self._passthrough_backdrop = not self._passthrough_backdrop
            bridge.set_passthrough_backdrop(self._passthrough_backdrop)
        elif action == "switch_controller_brand":
            self._switch_shortcut_controller_brand()
        elif action == "toggle_controller_calibration":
            self._controller_calibration_mode = not self._controller_calibration_mode
            print(
                "[OpenXRViewer] Controller calibration: "
                f"{'on' if self._controller_calibration_mode else 'off'}",
                flush=True,
            )
        elif action == "adjust_controller_calibration":
            self._controller_calibration_offset[1] += float(values.get("offset_y", 0.0))
            self._controller_calibration_offset[2] += float(values.get("offset_z", 0.0))
            self._controller_calibration_rotation_deg += float(
                values.get("rotation_deg", 0.0)
            )
        elif action == "save_controller_calibration":
            self._save_shortcut_controller_calibration()
        elif action == "rotate_screen":
            if self._screen_ray_hit_for_hand(0) is not None:
                self._adjust_shortcut_screen_rotation(
                    float(values.get("yaw_delta", 0.0)),
                    float(values.get("pitch_delta", 0.0)),
                )
        elif action == "resize_screen":
            # The pointer path below already applies the legacy exponential
            # right-grip/right-stick curve. Do not add the guide mixin's old
            # fixed-speed delta a second time in the same XR frame.
            laser_hit = self._screen_ray_hit_for_hand(1)
            if (
                not self._right_grip_screen_pointer_applied
                and laser_hit is not None
            ):
                self._adjust_shortcut_screen_size(
                    float(values.get("width_delta", 0.0)),
                    float(values.get("distance_delta", 0.0)),
                    laser_hit=laser_hit,
                )
        elif action == "rotate_keyboard":
            self._keyboard_rotation_offset += np.asarray(
                (values.get("yaw_delta", 0.0), values.get("pitch_delta", 0.0)),
                dtype=np.float64,
            )
        elif action == "orbit_keyboard":
            self._set_keyboard_world_position(self._keyboard_pose_mat4()[:3, 3] + np.asarray((
                float(values.get("horizontal", 0.0)) * 0.4, float(values.get("vertical", 0.0)) * 0.4, 0.0,
            )))
        elif action == "resize_keyboard":
            self._adjust_shortcut_keyboard(
                float(values.get("width_delta", 0.0)),
                float(values.get("distance_delta", 0.0)),
            )
        elif action == "arrow_axes":
            if (
                self._physical_input_override
                or _physical_mouse_active(timeout=0.0)
                or _physical_keyboard_active(timeout=0.0)
            ):
                return
            self._send_arrow_impl(
                float(values.get("horizontal", 0.0)),
                "left", "right", deadzone=0.04,
            )
            self._send_arrow_impl(
                float(values.get("vertical", 0.0)),
                "up", "down", deadzone=0.04,
            )
        elif action == "scroll_axes":
            desktop_input_blocked = (
                self._media_player_mode_active()
                or self._physical_input_override
                or _physical_mouse_active(timeout=0.0)
                or _physical_keyboard_active(timeout=0.0)
            )
            horizontal = float(values.get("horizontal", 0.0))
            vertical = -float(values.get("vertical", 0.0))
            dt = float(values.get("dt", self._last_frame_dt))
            menu = self._settings_menu
            menu_hit = self._settings_menu_ray_hit(1) if menu.visible else None
            if menu.visible and menu.scroll_viewport_contains(menu_hit):
                slider_drag = bool(
                    self._settings_menu_trigger_down[0]
                    or self._settings_menu_trigger_down[1]
                ) and bool(
                    self._settings_menu.active_key
                    and not self._settings_menu.active_key.startswith("step:")
                )
                if (
                    self._settings_menu_grab_hand is None
                    and not slider_drag
                ):
                    menu.scroll_by_wheel_axis(
                        vertical, dt, float(self._input_deadzone())
                    )
                # A menu hit owns the vertical wheel component, including at
                # the scroll limits. Preserve horizontal desktop scrolling.
                if not desktop_input_blocked:
                    self._accum_scroll(horizontal, 0.0, dt)
            elif not desktop_input_blocked:
                self._accum_scroll(horizontal, vertical, dt)
        elif action in {"copy", "cut", "paste", "enter"}:
            # The hardware keyboard has priority over shortcut injection:
            # clipboard gestures are dropped while the user types on the
            # physical keyboard.
            if not (
                self._physical_input_override
                or _physical_keyboard_active(timeout=0.0)
                or _physical_mouse_active(timeout=0.0)
            ):
                shortcut_vk, shortcut_ctrl = {
                    "copy": (0x43, True),
                    "cut": (0x58, True),
                    "paste": (0x56, True),
                    "enter": (0x0D, False),
                }[action]
                _send_key(shortcut_vk, ctrl=shortcut_ctrl)
        else:
            handled = bool(
                self._on_controller_shortcut
                and self._on_controller_shortcut(action, **values)
            )
            if handled and action in {
                "adjust_depth_strength",
                "reset_depth",
                "toggle_stereo",
            }:
                # RuntimeCallbacks owns the depth value. The presenter owns
                # the legacy Quad prompt. Read the callback's synchronous
                # runtime snapshot so continuous stick input updates the
                # displayed value before the next rendered output arrives.
                callback_depth = self._controller_callback_depth_strength()
                previous_depth = self._tool_overlay_depth_strength
                if callback_depth is not None:
                    self._tool_overlay_depth_strength = callback_depth
                    self._tool_overlay_depth_strength_pending = callback_depth
                elif action == "adjust_depth_strength":
                    target = max(
                        0.0,
                        min(
                            10.0,
                            previous_depth + float(values.get("delta", 0.0)),
                        ),
                    )
                    self._tool_overlay_depth_strength = target
                    self._tool_overlay_depth_strength_pending = target
                if action == "toggle_stereo":
                    was_enabled = previous_depth > 0.0
                    self._depth_osd_message = (
                        "3D mode off"
                        if (callback_depth == 0.0 or (callback_depth is None and was_enabled))
                        else "3D mode on"
                    )
                else:
                    self._depth_osd_message = None
                self._depth_osd_show_t = time.perf_counter()
            if not handled:
                self._unsupported_shortcut_actions.add(action)

    def _input_deadzone(self) -> float:
        return 0.15

    def _adjust_shortcut_screen_rotation(
        self, yaw_delta: float, pitch_delta: float
    ) -> None:
        if self._filament_screen is None:
            return
        position, width, height, rotation = self._filament_screen
        next_rotation = (
            float(rotation[0]) + yaw_delta,
            max(-89.0, min(89.0, float(rotation[1]) + pitch_delta)),
            float(rotation[2]),
        )
        self._filament_screen = (position, width, height, next_rotation)
        self._screen_osd_show_t = time.perf_counter()

    def _adjust_shortcut_screen_size(
        self, width_delta: float, distance_delta: float, laser_hit: Any = None
    ) -> None:
        if self._filament_screen is None:
            return
        position, width, height, rotation = self._filament_screen
        next_width = max(0.3, float(width) + width_delta)
        next_height = next_width * float(height) / max(float(width), 1e-6)
        head = np.asarray(
            self._head_position_w if self._head_position_w is not None else (0, 0, 0),
            dtype=np.float64,
        )
        radial = np.asarray(position, dtype=np.float64) - head
        distance = max(float(np.linalg.norm(radial)), 1e-6)
        next_distance = max(0.3, distance + distance_delta)
        distance_offset = radial / distance * (next_distance - distance)
        next_position = self._resize_screen_anchored(next_width, next_height, laser_hit)
        if next_position is None:
            next_position = np.asarray(position, dtype=np.float64)
        next_position += distance_offset
        self._filament_screen = (
            tuple(float(value) for value in next_position),
            next_width,
            next_height,
            rotation,
        )
        self._screen_osd_show_t = time.perf_counter()

    def _resize_screen_anchored(
        self, width: float, height: float, laser_hit: Any = None
    ) -> np.ndarray | None:
        """Resize the screen while keeping the current laser UV at its world point."""
        if self._filament_screen is None:
            return None
        position, _old_width, _old_height, rotation = self._filament_screen
        anchor_world = None
        if laser_hit is not None:
            anchor_world = self._screen_uv_to_world(float(laser_hit[0]), float(laser_hit[1]))
        self._filament_screen = (position, float(width), float(height), rotation)
        next_position = np.asarray(position, dtype=np.float64)
        if anchor_world is not None:
            resized_anchor = self._screen_uv_to_world(float(laser_hit[0]), float(laser_hit[1]))
            if resized_anchor is not None:
                next_position += anchor_world - resized_anchor
                self._filament_screen = (
                    tuple(float(value) for value in next_position),
                    float(width),
                    float(height),
                    rotation,
                )
        return next_position

    def _adjust_shortcut_keyboard(
        self, width_delta: float, distance_delta: float
    ) -> None:
        position = self._keyboard_pose_mat4()[:3, 3]
        next_width = max(0.3, min(4.0, self._keyboard_width + width_delta))
        if next_width != self._keyboard_width:
            self._keyboard_width = next_width
            self._keyboard_height = next_width * _KB_TEX_H / float(_KB_TEX_W)
            self._keyboard_keys = []
        if distance_delta:
            head = np.asarray(self._head_position_w if self._head_position_w is not None else (0, 0, 0))
            radial = position - head
            distance = float(np.linalg.norm(radial))
            if distance > 1e-6:
                position = head + radial * (max(0.3, distance + distance_delta) / distance)
        self._set_keyboard_world_position(position)

    def _apply_keyboard_grip_stick(self, inputs) -> bool:
        axis, value = self._screen_control_stick_axis(
            float(inputs.get("joystick_x", 0.0) or 0.0), float(inputs.get("joystick_y", 0.0) or 0.0),
        )
        dt = self._screen_stick_dt()
        strength = self._screen_control_axis_value(value)
        if axis == "distance" and strength:
            # Vulkan Y is inverted. Use the same hold acceleration as the main screen.
            strength = -strength
            speed = self._screen_hold_speed(strength, dt=dt, control="distance")
            self._adjust_shortcut_keyboard(0.0, math.copysign(speed * dt, strength))
            return True
        self._reset_screen_control_hold("distance")
        if axis == "size" and strength:
            self._adjust_shortcut_keyboard(0.75 * strength * dt, 0.0)
            return True
        return False

    def _switch_shortcut_controller_brand(self) -> None:
        if (
            self._vulkan_controller_proxy_enabled
            or not self._controller_brands
        ):
            return
        names = sorted(self._controller_brands)
        current_name = getattr(self._controller_brand, "name", None)
        index = names.index(current_name) if current_name in names else -1
        next_brand = self._controller_brands[names[(index + 1) % len(names)]]
        previous = self._controller_brand
        bridge = self.filament_bridge
        try:
            if bridge is not None and hasattr(bridge, "load_controller"):
                bridge.load_controller(0, next_brand.left_glb.read_bytes())
                bridge.load_controller(1, next_brand.right_glb.read_bytes())
                self._apply_controller_material_profile(bridge, next_brand)
        except Exception:
            if bridge is not None and previous is not None:
                bridge.load_controller(0, previous.left_glb.read_bytes())
                bridge.load_controller(1, previous.right_glb.read_bytes())
                self._apply_controller_material_profile(bridge, previous)
            raise
        self._controller_brand = next_brand
        self._controller_calibration_offset = np.asarray(
            next_brand.offset, dtype=np.float64
        )
        self._controller_calibration_rotation_deg = float(next_brand.rotation_deg)
        ambient_multiplier = float(
            getattr(next_brand, "ambient_light_multiplier", 1.0)
        )
        if bridge is not None:
            self._apply_filament_bridge_lighting(bridge)
        anchor = self._resolve_controller_b_button_local(force=True)
        anchor_text = (
            "unresolved"
            if anchor is None
            else ", ".join(f"{value:.6f}" for value in anchor)
        )
        print(
            f"[OpenXRViewer] Switched controller: {next_brand.name}; "
            f"ambient_multiplier={ambient_multiplier:.2f}; "
            f"B-button anchor=({anchor_text})",
            flush=True,
        )

    def _controller_model_display_name(self) -> str:
        if self._vulkan_controller_proxy_enabled:
            return str(getattr(self._controller_brand, "profile_id", "None") or "None").title()
        return str(getattr(self._controller_brand, "name", "") or "Unknown")

    def _save_shortcut_controller_calibration(self) -> None:
        brand = self._controller_brand
        if brand is None:
            return
        profile_path = brand.root / "profile.json"
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            profile = {}
        overrides = profile.setdefault("overrides", {})
        overrides["model_offset"] = [
            round(float(value), 6) for value in self._controller_calibration_offset
        ]
        overrides["model_rotation_deg"] = round(
            float(self._controller_calibration_rotation_deg), 4
        )
        profile_path.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self._controller_calibration_mode = False
        print(f"[OpenXRViewer] Controller calibration saved: {profile_path}", flush=True)

    def _pulse_haptic(
        self,
        hand_path_str="/user/hand/right",
        *,
        amplitude=0.18,
        duration_s=0.018,
        min_interval_s=0.045,
    ) -> bool:
        """Send a short controller haptic pulse; failures are non-fatal."""
        action = getattr(self, "_act_haptic", None)
        xr = getattr(self, "xr", None)
        session = getattr(self, "session", None)
        if session is None:
            session = getattr(self, "_xr_session", None)
        if action is None or xr is None or session is None:
            return False

        now = time.perf_counter()
        last_attr = (
            "_haptic_last_l"
            if hand_path_str == "/user/hand/left"
            else "_haptic_last_r"
        )
        if now - float(getattr(self, last_attr, 0.0) or 0.0) < float(min_interval_s):
            return False

        try:
            path = getattr(
                self,
                "_path_left" if hand_path_str == "/user/hand/left" else "_path_right",
                None,
            )
            if path is None:
                instance = getattr(self, "instance", None)
                if instance is None:
                    instance = getattr(self, "_xr_instance", None)
                if instance is None:
                    return False
                path = xr.string_to_path(instance, hand_path_str)
            duration_ns = max(1, int(float(duration_s) * 1_000_000_000))
            vibration = xr.HapticVibration(
                duration=duration_ns,
                frequency=xr.FREQUENCY_UNSPECIFIED,
                amplitude=max(0.0, min(1.0, float(amplitude))),
            )
            xr.apply_haptic_feedback(
                session,
                xr.HapticActionInfo(action=action, subaction_path=path),
                vibration,
            )
            setattr(self, last_attr, now)
            return True
        except Exception:
            return False

    def _press_key(self, key, key_idx, held_key_attr, held_mods_attr):
        return self._press_key_impl(key, key_idx, held_key_attr, held_mods_attr)

    def _refresh_or_upload_keyboard_content(self) -> None:
        # Tool quads rebuild their RGBA payload from the current state each XR tick.
        return None

    def _keyboard_base_position(self, screen_pose: np.ndarray) -> np.ndarray:
        _position, _screen_width, screen_height, _rotation = self._filament_screen or (
            (0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
        )
        local_position = np.asarray(
            (0.0, -float(screen_height) / 2.0 - float(screen_height) * 0.15
             - float(self._keyboard_height) / 2.0, 0.0),
            dtype=np.float64,
        )
        return screen_pose[:3, 3] + screen_pose[:3, :3] @ local_position

    def _keyboard_pose_mat4(self) -> np.ndarray:
        screen_pose = self._filament_screen_pose_mat4()
        keyboard_position = self._keyboard_world_position
        if keyboard_position is None:
            keyboard_position = self._keyboard_base_position(screen_pose)
        # The legacy keyboard is independently head-facing. Do not inherit a
        # room/profile screen rotation when that rotation is not head-facing.
        head = self._head_position_w
        if head is not None:
            direction_from_head = keyboard_position - np.asarray(head, dtype=np.float64)
            distance = float(np.linalg.norm(direction_from_head))
        else:
            direction_from_head = None
            distance = 0.0
        if direction_from_head is not None and distance > 1e-6:
            nx, ny, nz = direction_from_head / distance
            base_yaw = math.atan2(-float(nx), -float(nz))
            base_pitch = math.asin(max(-1.0, min(1.0, float(ny))))
            matrix = euler_to_mat4(
                base_yaw + math.radians(float(self._keyboard_rotation_offset[0])),
                base_pitch + math.radians(float(self._keyboard_rotation_offset[1])),
                0.0,
            ).astype(np.float64)
        else:
            matrix = screen_pose.copy().astype(np.float64)
            local_rotation = euler_to_mat4(
                0.0,
                math.radians(float(self._keyboard_rotation_offset[1])),
                math.radians(float(self._keyboard_rotation_offset[0])),
            ).astype(np.float64)
            matrix[:3, :3] = matrix[:3, :3] @ local_rotation[:3, :3]
        matrix[:3, 3] = keyboard_position
        return matrix.astype(np.float64)

    def _keyboard_plane_hit(self, origin, direction):
        if not self._keyboard_visible:
            return None, None
        if not self._keyboard_keys:
            _rgba, self._keyboard_keys = build_keyboard_rgba(
                self._kb_show_shifted, self._keyboard_width, self._keyboard_height
            )
        hit = self._keyboard_ray_local(origin, direction, self._keyboard_pose_mat4())
        if hit is None:
            return None, None
        _, x, y = hit
        if abs(x) > self._keyboard_width / 2.0 or abs(y) > self._keyboard_height / 2.0:
            return None, None
        return x, y

    @staticmethod
    def _keyboard_ray_local(origin, direction, pose) -> tuple[float, float, float] | None:
        normal = pose[:3, 2]
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-6:
            return None
        delta = np.asarray(origin, dtype=np.float64) - pose[:3, 3]
        distance = -float(np.dot(normal, delta) / denominator)
        if not math.isfinite(distance) or distance <= 0.0:
            return None
        local = (delta + np.asarray(direction, dtype=np.float64) * distance) @ pose[:3, :2]
        return distance, float(local[0]), float(local[1])

    def _controller_interaction_ray(self, hand, *, snap_to_screen: bool = True):
        """Return the legacy-calibrated ray used by the visible laser."""
        aim_matrix = self._aim_mat_l if hand == 0 else self._aim_mat_r
        if aim_matrix is None:
            return None, None
        grip_matrix = self._grip_mat_l if hand == 0 else self._grip_mat_r
        origin, direction = self._get_smoothed_ray(hand)
        has_smoothed_ray = origin is not None and direction is not None
        if not has_smoothed_ray:
            if grip_matrix is not None:
                raw_origin = (
                    grip_matrix[:3, 3] + grip_matrix[:3, 1] * 0.020
                ).astype(np.float64)
            else:
                raw_origin = aim_matrix[:3, 3].astype(np.float64)
            origin = raw_origin
            direction = (-aim_matrix[:3, 2]).astype(np.float64)
        else:
            origin = np.asarray(origin, dtype=np.float64)
            direction = np.asarray(direction, dtype=np.float64)
            if grip_matrix is not None:
                raw_origin = (
                    grip_matrix[:3, 3] + grip_matrix[:3, 1] * 0.020
                ).astype(np.float64)
            else:
                raw_origin = aim_matrix[:3, 3].astype(np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        right_axis = aim_matrix[:3, 0].astype(np.float64)
        right_axis /= max(float(np.linalg.norm(right_axis)), 1e-8)
        angle = math.radians(12.0)
        direction = self._normalize_interaction_ray(
            direction * math.cos(angle)
            + np.cross(right_axis, direction) * math.sin(angle)
            + right_axis
            * float(np.dot(right_axis, direction))
            * (1.0 - math.cos(angle))
        )
        if (
            snap_to_screen and has_smoothed_ray and not self._settings_menu.visible and not self._screen_crop_editing
            and not self._keyboard_visible
            and not self._window_handle_hover and self._window_handle_grab is None
        ):
            # The smoothed ray may leave the finite screen by a small amount
            # while the unsmoothed hand pose is still close to an edge. Copy
            # the legacy edge constraint so the visible laser and interaction
            # hit remain latched to the nearest edge instead of disappearing.
            # A visible settings Quad has input priority over the screen. Its
            # cursor must follow the real controller ray instead of inheriting
            # the screen-only edge attraction behind the panel.
            if self._screen_ray_hit(aim_matrix, raw_origin, direction) is None:
                raw_direction = (-aim_matrix[:3, 2]).astype(np.float64)
                raw_direction /= max(float(np.linalg.norm(raw_direction)), 1e-8)
                raw_direction = self._normalize_interaction_ray(
                    raw_direction * math.cos(angle)
                    + np.cross(right_axis, raw_direction) * math.sin(angle)
                    + right_axis
                    * float(np.dot(right_axis, raw_direction))
                    * (1.0 - math.cos(angle))
                )
                if self._screen_ray_hit(aim_matrix, raw_origin, raw_direction) is None:
                    plane_uv = self._screen_plane_uv(raw_origin, direction)
                    if plane_uv is not None:
                        clamped_u = max(0.0, min(1.0, float(plane_uv[0])))
                        clamped_v = max(0.0, min(1.0, float(plane_uv[1])))
                        clamped_world = self._screen_uv_to_world(clamped_u, clamped_v)
                        edge_direction = clamped_world - raw_origin
                        edge_length = float(np.linalg.norm(edge_direction))
                        if edge_length > 1e-6:
                            edge_direction /= edge_length
                            edge_angle = math.acos(
                                max(-1.0, min(1.0, float(np.dot(raw_direction, edge_direction))))
                            )
                            if edge_angle < self._ray_edge_deadzone_rad:
                                direction = edge_direction
        direction = self._settings_menu_grab_ray_direction(hand, origin, direction)
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        return origin, direction

    def _controller_visual_ray(self, hand: int):
        if self._window_cursor_hits[hand] is not None:
            return self._controller_interaction_ray(hand, snap_to_screen=False)
        return self._controller_interaction_ray(hand)

    def _settings_menu_grab_ray_direction(
        self, hand: int, origin: np.ndarray, fallback: np.ndarray
    ) -> np.ndarray:
        """Aim the grabbed controller beam at the fixed panel-local anchor."""
        if int(hand) != self._settings_menu_grab_hand:
            return fallback
        anchor = self._settings_menu_grab_anchor_w
        if anchor is None:
            return fallback
        direction = np.asarray(anchor, dtype=np.float64) - np.asarray(
            origin, dtype=np.float64
        )
        length = float(np.linalg.norm(direction))
        if length <= 1e-6:
            return fallback
        return direction / length

    @staticmethod
    def _normalize_interaction_ray(direction: np.ndarray) -> np.ndarray:
        result = np.asarray(direction, dtype=np.float64)
        result /= max(float(np.linalg.norm(result)), 1e-8)
        return result

    def _screen_plane_uv(self, origin: np.ndarray, direction: np.ndarray):
        """Return unbounded UV on the screen-center plane for edge snapping."""
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        position, width, height, rotation = screen
        pose = euler_to_mat4(
            *(math.radians(float(value)) for value in rotation)
        ).astype(np.float64)
        pose[:3, 3] = np.asarray(position, dtype=np.float64)
        normal = pose[:3, 2]
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-6:
            return None
        distance = float(np.dot(normal, pose[:3, 3] - origin) / denominator)
        if distance <= 0.0:
            return None
        hit = np.asarray(origin, dtype=np.float64) + np.asarray(direction, dtype=np.float64) * distance
        local = np.linalg.inv(pose) @ np.append(hit, 1.0)
        return (
            float(local[0]) / max(float(width), 1e-6) + 0.5,
            float(local[1]) / max(float(height), 1e-6) + 0.5,
        )

    def _screen_ray_hit_for_hand(self, hand):
        aim_matrix = self._aim_mat_l if hand == 0 else self._aim_mat_r
        origin, direction = self._controller_interaction_ray(hand)
        if origin is None or direction is None:
            return None
        return self._screen_ray_hit(aim_matrix, origin, direction)

    def _screen_hit_world_for_hand(self, hand):
        """Return the current calibrated laser hit in screen world space."""
        hit = self._screen_ray_hit_for_hand(hand)
        if hit is None or self._filament_screen is None:
            return None
        u, v = (float(hit[0]), float(hit[1]))
        return self._screen_uv_to_world(u, v)

    @staticmethod
    def _clamp_screen_crop_percent(value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(numeric):
            return 0.0
        return max(0.0, min(45.0, numeric))

    def _screen_crop_sides(self) -> tuple[float, float, float, float]:
        if self._screen_crop_edges is not None:
            return self._screen_crop_edges
        horizontal = self._clamp_screen_crop_percent(self._screen_crop_width_percent)
        vertical = self._clamp_screen_crop_percent(self._screen_crop_height_percent)
        return horizontal, vertical, horizontal, vertical

    def _screen_crop_uv(self) -> tuple[float, float, float, float]:
        left, top, right, bottom = self._screen_crop_sides()
        return left / 100.0, top / 100.0, (100.0 - left - right) / 100.0, (100.0 - top - bottom) / 100.0

    def _uncropped_curve_half_angle(self) -> float:
        if not self._screen_curved:
            return 0.0
        angle = float(self._screen_curve_half_angle)
        if not math.isfinite(angle) or angle <= 1e-6:
            angle = self._DEFAULT_SCREEN_CURVE_HALF_ANGLE
        return min(angle, math.pi / 2.0)

    def _effective_filament_screen(self):
        """Keep the uncropped edges anchored to the original plane or cylinder."""
        screen = self._filament_screen
        if screen is None:
            return None
        position, width, height, rotation = screen
        left, top, visible_width, visible_height = self._screen_crop_uv()
        dx = left + visible_width * 0.5 - 0.5
        dy = 0.5 - top - visible_height * 0.5
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            basis = euler_to_mat4(*(math.radians(value) for value in rotation))[:3, :3]
            half_angle = self._uncropped_curve_half_angle()
            if half_angle:
                mid = 2.0 * half_angle * dx
                radius = width / (2.0 * half_angle)
                offset = (radius * math.sin(mid), dy * height, radius * (1.0 - math.cos(mid)))
                if abs(mid) > 1e-9:
                    rotated = basis @ euler_to_mat4(-mid, 0.0, 0.0)[:3, :3]
                    pitch = math.asin(float(np.clip(-rotated[1, 2], -1.0, 1.0)))
                    if abs(math.cos(pitch)) < 1e-5:
                        yaw = math.atan2(-rotated[2, 0], rotated[0, 0])
                        roll = 0.0
                    else:
                        yaw = math.atan2(rotated[0, 2], rotated[2, 2])
                        roll = math.atan2(rotated[1, 0], rotated[1, 1])
                    rotation = tuple(map(math.degrees, (yaw, pitch, roll)))
            else:
                offset = (dx * width, dy * height, 0.0)
            position = tuple(float(item) for item in np.asarray(position) + basis @ offset)
        return position, float(width) * visible_width, float(height) * visible_height, rotation

    def _effective_screen_curve_half_angle(self) -> float:
        return self._uncropped_curve_half_angle() * self._screen_crop_uv()[2]

    def _screen_ray_hit(self, matrix, ray_origin=None, ray_direction=None, *, full_source=False, unbounded=False):
        screen = self._filament_screen if full_source else self._effective_filament_screen()
        if matrix is None or screen is None:
            return None
        position, width, height, rotation = screen
        pose = euler_to_mat4(*(math.radians(float(value)) for value in rotation)).astype(np.float64)
        pose[:3, 3] = np.asarray(position, dtype=np.float64)
        origin = (
            matrix[:3, 3].astype(np.float64)
            if ray_origin is None
            else np.asarray(ray_origin, dtype=np.float64)
        )
        direction = (
            (-matrix[:3, 2]).astype(np.float64)
            if ray_direction is None
            else np.asarray(ray_direction, dtype=np.float64)
        )
        direction /= max(float(np.linalg.norm(direction)), 1e-10)
        if self._screen_curved:
            # Match the legacy _laser_screen_hit_uv cylinder geometry and
            # return the same bottom-to-top UV convention used by the GLB
            # screen mesh. Analytic roots avoid a frame-dependent scan.
            half_width = float(width) / 2.0
            half_height = float(height) / 2.0
            half_angle = (self._uncropped_curve_half_angle() if full_source
                          else self._effective_screen_curve_half_angle())
            radius = half_width / max(half_angle, 1e-8)
            local_origin = pose[:3, :3].T @ (origin - pose[:3, 3])
            local_direction = pose[:3, :3].T @ direction
            ox, oy, oz = (float(value) for value in local_origin)
            dx, _dy, dz = (float(value) for value in local_direction)
            qa = dx * dx + dz * dz
            qb = 2.0 * (ox * dx + (oz - radius) * dz)
            qc = ox * ox + (oz - radius) * (oz - radius) - radius * radius
            if abs(qa) < 1e-10:
                return None
            discriminant = qb * qb - 4.0 * qa * qc
            if discriminant < 0.0:
                return None
            root = math.sqrt(max(0.0, discriminant))
            roots = sorted(
                ((-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa))
            )
            for distance in roots:
                if distance <= 0.01:
                    continue
                local_hit = local_origin + local_direction * distance
                if not unbounded and abs(float(local_hit[1])) > half_height + 1e-6:
                    continue
                angle = math.atan2(
                    float(local_hit[0]), radius - float(local_hit[2])
                )
                if abs(angle) > (math.pi * 0.99 if unbounded else half_angle + 1e-6):
                    continue
                return (
                    float((angle + half_angle) / (2.0 * half_angle)),
                    float((float(local_hit[1]) + half_height) / (2.0 * half_height)),
                )
            return None
        normal = pose[:3, 2]
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-6:
            return None
        distance = float(np.dot(normal, pose[:3, 3] - origin) / denominator)
        if distance <= 0.0:
            return None
        hit = origin + direction * distance
        local = np.linalg.inv(pose) @ np.append(hit, 1.0)
        if unbounded:
            return float(local[0]) / width + 0.5, float(local[1]) / height + 0.5
        if abs(float(local[0])) > width / 2.0 or abs(float(local[1])) > height / 2.0:
            return None
        return (
            max(0.0, min(1.0, float(local[0]) / width + 0.5)),
            max(0.0, min(1.0, 0.5 + float(local[1]) / height)),
        )

    def _screen_uv_to_world(self, u: float, v: float) -> np.ndarray | None:
        """Convert screen UV to the current flat or curved screen surface."""
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        position, width, height, rotation = screen
        pose = euler_to_mat4(
            *(math.radians(float(value)) for value in rotation)
        ).astype(np.float64)
        pose[:3, 3] = np.asarray(position, dtype=np.float64)
        if self._screen_curved:
            half_angle = self._effective_screen_curve_half_angle()
            radius = float(width) / 2.0 / max(half_angle, 1e-8)
            angle = -half_angle + 2.0 * half_angle * float(u)
            local = np.asarray(
                (
                    radius * math.sin(angle),
                    (float(v) - 0.5) * float(height),
                    radius * (1.0 - math.cos(angle)),
                ),
                dtype=np.float64,
            )
        else:
            local = np.asarray(
                (
                    (float(u) - 0.5) * float(width),
                    (float(v) - 0.5) * float(height),
                    0.0,
                ),
                dtype=np.float64,
            )
        return pose[:3, 3] + pose[:3, :3] @ local

    def _set_filament_screen_pose(self, position, rotation=None) -> None:
        if self._filament_screen is None:
            return
        _old_position, width, height, old_rotation = self._filament_screen
        pose_rotation = tuple(rotation if rotation is not None else old_rotation)
        self._filament_screen = (tuple(float(value) for value in position), width, height, pose_rotation)

    def _set_keyboard_world_position(self, position) -> None:
        self._keyboard_world_position = np.asarray(position, dtype=np.float64).copy()

    @staticmethod
    def _rotation_delta_euler_degrees(rotation: np.ndarray) -> tuple[float, float, float]:
        """Convert a relative rotation matrix to the viewer yaw/pitch/roll order."""
        pitch = math.asin(max(-1.0, min(1.0, -float(rotation[1, 2]))))
        cos_pitch = math.cos(pitch)
        if abs(cos_pitch) > 1e-6:
            yaw = math.atan2(float(rotation[0, 2]), float(rotation[2, 2]))
            roll = math.atan2(float(rotation[1, 0]), float(rotation[1, 1]))
        else:
            yaw = math.atan2(-float(rotation[2, 0]), float(rotation[0, 0]))
            roll = 0.0
        return tuple(math.degrees(value) for value in (yaw, pitch, roll))

    def _apply_grip_screen_rotation(self, hand_index: int) -> None:
        # The legacy right-grip wrist-rotation feature was disabled. Screen
        # rotation remains available only through the legacy left-grip gesture
        # and the documented left-grip/right-stick shortcut.
        if int(hand_index) != 0:
            return
        if self._filament_screen is None:
            return
        suffix = "l" if hand_index == 0 else "r"
        grip_matrix = self._grip_mat_l if hand_index == 0 else self._grip_mat_r
        grip_anchor = getattr(self, f"_grip_rotation_anchor_{suffix}")
        screen_anchor = getattr(self, f"_screen_rotation_anchor_{suffix}")
        if grip_matrix is None or grip_anchor is None or screen_anchor is None:
            return
        relative = (
            np.asarray(grip_matrix[:3, :3], dtype=np.float64)
            @ np.asarray(grip_anchor, dtype=np.float64).T
        )
        _yaw, _pitch, roll = self._rotation_delta_euler_degrees(relative)
        if (
            abs(float(roll)) < 45.0
            or bool(getattr(self, "_grip_screen_rotation_snapped_l", False))
        ):
            return
        direction = 1.0 if float(roll) > 0.0 else -1.0
        rotation = (
            float(screen_anchor[0]),
            max(-89.0, min(89.0, float(screen_anchor[1]))),
            float(screen_anchor[2]) + direction * 90.0,
        )
        self._set_filament_screen_pose(self._filament_screen[0], rotation)
        self._grip_screen_rotation_snapped_l = True

    def _reset_screen_control_hold(self, control: str) -> None:
        setattr(self, f"_screen_{control}_hold_seconds", 0.0)
        setattr(self, f"_screen_{control}_hold_direction", 0)

    def _reset_screen_control_axis(self) -> None:
        self._screen_control_axis = None

    def _reset_screen_stick_motion(self) -> None:
        self._reset_screen_control_hold("distance")
        self._reset_screen_control_hold("size")
        self._reset_screen_control_axis()

    def _screen_stick_dt(self) -> float:
        return max(0.001, min(0.1, float(self._last_frame_dt)))

    def _apply_screen_grip_stick(self, inputs, laser_hit) -> bool:
        axis, value = self._screen_control_stick_axis(
            float(inputs.get("joystick_x", 0.0) or 0.0), float(inputs.get("joystick_y", 0.0) or 0.0),
        )
        before = self._filament_screen
        if axis == "size":
            self._apply_right_grip_screen_resize(value, dt=self._screen_stick_dt(), laser_hit=laser_hit)
        else:
            self._reset_screen_control_hold("size")
        if axis == "distance":
            self._apply_right_grip_screen_distance(value, dt=self._screen_stick_dt(), laser_hit=laser_hit)
        else:
            self._reset_screen_control_hold("distance")
        return self._filament_screen is not before

    def _screen_control_axis_value(self, value: float) -> float:
        """Apply the screen-control deadzone while retaining full range."""
        value = max(-1.0, min(1.0, float(value)))
        magnitude = abs(value)
        deadzone = float(self._screen_control_deadzone)
        if magnitude <= deadzone:
            return 0.0
        remapped = (magnitude - deadzone) / max(1e-6, 1.0 - deadzone)
        return math.copysign(min(1.0, remapped), value)

    def _screen_control_stick_axis(
        self, joystick_x: float, joystick_y: float
    ) -> tuple[str | None, float]:
        """Select one screen axis, suppressing diagonal thumbstick coupling."""
        x = max(-1.0, min(1.0, float(joystick_x)))
        y = max(-1.0, min(1.0, float(joystick_y)))
        magnitude = math.hypot(x, y)
        if magnitude <= float(self._screen_control_deadzone):
            self._reset_screen_control_axis()
            return None, 0.0

        axis = self._screen_control_axis
        if axis not in ("size", "distance"):
            axis = "size" if abs(x) >= abs(y) else "distance"
        elif axis == "size" and abs(y) > abs(x) + 0.12:
            axis = "distance"
        elif axis == "distance" and abs(x) > abs(y) + 0.12:
            axis = "size"
        self._screen_control_axis = axis
        # Return the raw selected component. The axis handler applies the
        # scalar deadzone/remapping exactly once.
        return axis, x if axis == "size" else y

    def _screen_hold_speed(self, axis_value: float, *, dt: float, control: str) -> float:
        """Return speed from hold duration and normalized stick strength."""
        value = float(axis_value)
        strength = min(1.0, abs(value))
        if strength <= 1e-6:
            self._reset_screen_control_hold(control)
            return 0.0
        direction = 1 if value > 0.0 else -1
        direction_attr = f"_screen_{control}_hold_direction"
        hold_attr = f"_screen_{control}_hold_seconds"
        if getattr(self, direction_attr) != direction:
            setattr(self, hold_attr, 0.0)
        hold_seconds = min(
            float(self._screen_control_max_hold_seconds),
            float(getattr(self, hold_attr)) + max(0.0, float(dt)),
        )
        setattr(self, direction_attr, direction)
        setattr(self, hold_attr, hold_seconds)
        hold_speed = min(
            float(self._screen_control_max_speed),
            float(self._screen_control_min_speed)
            + float(self._screen_control_acceleration) * hold_seconds,
        )
        # A quadratic response gives the center of the Quest thumbstick a
        # useful precision band while retaining the configured full-stick
        # rate. The deadzone has already been removed by the caller.
        return hold_speed * strength * strength

    def _apply_right_grip_screen_distance(
        self, joystick_y: float, *, dt: float, laser_hit: Any
    ) -> None:
        """Move the screen radially with precision hold-time acceleration."""
        if (
            self._filament_screen is None
            or self._head_position_w is None
            or laser_hit is None
        ):
            self._reset_screen_control_hold("distance")
            return
        # The Vulkan controller input contract exposes the thumbstick Y axis
        # with the sign flipped from the legacy raw OpenXR value. Restore the
        # legacy sign for this operation: pushing the stick forward must move
        # the screen away from the head.
        legacy_joystick_y = -self._screen_control_axis_value(joystick_y)
        if legacy_joystick_y == 0.0:
            self._reset_screen_control_hold("distance")
            return
        speed = self._screen_hold_speed(
            legacy_joystick_y, dt=dt, control="distance"
        )
        if speed <= 0.0:
            return
        position, width, height, rotation = self._filament_screen
        head = np.asarray(self._head_position_w, dtype=np.float64)
        radial = np.asarray(position, dtype=np.float64) - head
        radius = float(np.linalg.norm(radial))
        if radius <= 1e-6:
            return
        radial /= radius
        # Match the legacy sign: positive raw OpenXR Y increases the
        # head-to-screen radius.
        next_radius = max(
            0.3,
            radius + speed * (1.0 if legacy_joystick_y > 0.0 else -1.0) * dt,
        )
        next_position = head + radial * next_radius
        dx, dy, dz = (next_position - head) / next_radius
        next_rotation = (
            math.degrees(math.atan2(-float(dx), -float(dz))),
            math.degrees(math.asin(max(-1.0, min(1.0, float(dy))))),
            float(rotation[2]),
        )
        self._set_filament_screen_pose(next_position, next_rotation)
        self._screen_osd_show_t = time.perf_counter()

    def _apply_right_grip_screen_resize(
        self, joystick_x: float, *, dt: float, laser_hit: Any
    ) -> None:
        """Resize the screen with precision hold-time acceleration."""
        if (
            self._filament_screen is None
            or laser_hit is None
        ):
            self._reset_screen_control_hold("size")
            return
        control_value = self._screen_control_axis_value(joystick_x)
        if control_value == 0.0:
            self._reset_screen_control_hold("size")
            return
        speed = self._screen_hold_speed(control_value, dt=dt, control="size")
        if speed <= 0.0:
            return
        position, width, height, rotation = self._filament_screen
        next_width = max(0.3, float(width) + math.copysign(speed * dt, control_value))
        next_height = next_width * float(height) / max(float(width), 1e-6)
        self._resize_screen_anchored(next_width, next_height, laser_hit)
        self._screen_osd_show_t = time.perf_counter()

    def _screen_projection_world_points(self) -> np.ndarray | None:
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        position, width, height, rotation = screen
        if width <= 0.0 or height <= 0.0:
            return None
        screen_pose = euler_to_mat4(
            *(math.radians(float(value)) for value in rotation[:3])
        ).astype(np.float64)
        center = np.asarray(position, dtype=np.float64)
        right = screen_pose[:3, 0].astype(np.float64)
        up = screen_pose[:3, 1].astype(np.float64)
        forward = np.cross(right, up)
        half_width = float(width) * 0.5
        half_height = float(height) * 0.5
        if self._screen_curved:
            segments = 48
            half_angle = self._effective_screen_curve_half_angle()
            radius = half_width / half_angle
            points = []
            for segment in range(segments + 1):
                angle = -half_angle + 2.0 * half_angle * segment / segments
                local_x = radius * math.sin(angle)
                local_z = radius * (1.0 - math.cos(angle))
                column_center = center + right * local_x + forward * local_z
                points.extend((
                    column_center - up * half_height,
                    column_center + up * half_height,
                ))
            return np.asarray(points, dtype=np.float64)
        return np.asarray(
            (
                center - right * half_width - up * half_height,
                center + right * half_width - up * half_height,
                center + right * half_width + up * half_height,
                center - right * half_width + up * half_height,
            ),
            dtype=np.float64,
        )

    def _screen_projection_points(
        self,
        view: Any,
        swapchain_size: tuple[int, int],
    ) -> np.ndarray | None:
        try:
            sc_w, sc_h = int(swapchain_size[0]), int(swapchain_size[1])
            world_points = self._screen_projection_world_points()
            if sc_w <= 0 or sc_h <= 0 or world_points is None:
                return None
            eye_pose = _xr_view_pose_to_model_mat4(view.pose).astype(np.float64)
            camera_points = (
                np.linalg.inv(eye_pose)
                @ np.concatenate(
                    (world_points, np.ones((len(world_points), 1), dtype=np.float64)),
                    axis=1,
                ).T
            ).T[:, :3]
            depth = -camera_points[:, 2]
            valid = np.isfinite(depth) & (depth > 1e-6)
            if not np.all(valid):
                return None
            fov = view.fov
            tan_left = math.tan(float(fov.angle_left))
            tan_right = math.tan(float(fov.angle_right))
            tan_down = math.tan(float(fov.angle_down))
            tan_up = math.tan(float(fov.angle_up))
            if (
                not all(math.isfinite(value) for value in (
                    tan_left, tan_right, tan_down, tan_up,
                ))
                or tan_right <= tan_left
                or tan_up <= tan_down
            ):
                return None
            ndc_x = 2.0 * (
                camera_points[valid, 0] / depth[valid] - tan_left
            ) / (tan_right - tan_left) - 1.0
            ndc_y = 2.0 * (
                camera_points[valid, 1] / depth[valid] - tan_down
            ) / (tan_up - tan_down) - 1.0
            points = np.column_stack((
                (ndc_x * 0.5 + 0.5) * sc_w,
                (1.0 - (ndc_y * 0.5 + 0.5)) * sc_h,
            ))
            if len(points) != len(world_points) or not np.all(np.isfinite(points)):
                return None
            return points
        except (AttributeError, IndexError, TypeError, ValueError, np.linalg.LinAlgError):
            return None

    def _screen_projection_quad(
        self,
        view: Any,
        swapchain_size: tuple[int, int],
    ) -> np.ndarray | None:
        if self._screen_curved:
            return None
        points = self._screen_projection_points(view, swapchain_size)
        return points if points is not None and points.shape == (4, 2) else None

    def _screen_projection_bounds(
        self,
        view: Any,
        swapchain_size: tuple[int, int],
    ) -> tuple[float, float, float, float] | None:
        points = self._screen_projection_points(view, swapchain_size)
        if points is None:
            return None
        sc_w, sc_h = int(swapchain_size[0]), int(swapchain_size[1])
        return (
            max(float(np.min(points[:, 0])), 0.0),
            max(float(np.min(points[:, 1])), 0.0),
            min(float(np.max(points[:, 0])), float(sc_w)),
            min(float(np.max(points[:, 1])), float(sc_h)),
        )

    def _screen_footprint_pixels(
        self,
        view: Any,
        swapchain_size: tuple[int, int],
    ) -> tuple[float, float] | None:
        bounds = self._screen_projection_bounds(view, swapchain_size)
        if bounds is None:
            return None
        return max(0.0, bounds[2] - bounds[0]), max(0.0, bounds[3] - bounds[1])

    def _report_screen_resolution(
        self,
        views: list[Any],
        output_frame: VulkanStereoOutputFrame | None,
    ) -> None:
        """Rate-limit screen pixel diagnostics while retaining the newest state."""

        if output_frame is None or self._filament_screen is None:
            return
        sources = (
            (
                int(getattr(output_frame.left_eye, "width", 0)),
                int(getattr(output_frame.left_eye, "height", 0)),
            ),
            (
                int(getattr(output_frame.right_eye, "width", 0)),
                int(getattr(output_frame.right_eye, "height", 0)),
            ),
        )
        targets = self._projection_eye_extents()
        if len(views) < 2 or len(targets) < 2:
            return
        footprints = tuple(
            self._screen_footprint_pixels(views[index], targets[index])
            for index in range(2)
        )
        metadata = dict(output_frame.metadata or {})
        render_size = metadata.get("render_size", metadata.get("source_render_size"))
        if isinstance(render_size, (list, tuple)) and len(render_size) >= 2:
            render_size_label = f"{int(render_size[0])}x{int(render_size[1])}"
        else:
            render_size_label = str(render_size or "unknown")
        screen = self._filament_screen

        # The projected footprint is useful in the message, but it is view-dependent
        # and must not decide whether a resolution diagnostic is emitted.
        plan = self._active_screen_sampling_plan
        resolution_status = (
            sources,
            targets,
            render_size_label,
            None if plan is None else plan.mode,
        )
        if resolution_status == self._last_screen_resolution_status:
            if not self._pending_screen_resolution_log:
                return
        else:
            self._last_screen_resolution_status = resolution_status
            self._pending_screen_resolution_log = True

        now = time.perf_counter()
        if (
            self._last_screen_resolution_log_t > 0.0
            and now - self._last_screen_resolution_log_t
            < _SCREEN_DIAGNOSTIC_LOG_INTERVAL_SECONDS
        ):
            return
        self._pending_screen_resolution_log = False
        self._last_screen_resolution_log_t = now

        def format_size(size: tuple[int, int]) -> str:
            return f"{size[0]}x{size[1]}"

        def format_footprint(footprint: tuple[float, float] | None) -> str:
            if footprint is None:
                return "unknown"
            return f"{round(footprint[0])}x{round(footprint[1])}"

        def format_density(
            source: tuple[int, int], footprint: tuple[float, float] | None
        ) -> str:
            if footprint is None or footprint[0] <= 0.0 or footprint[1] <= 0.0:
                return "unknown"
            return f"{source[0] / footprint[0]:.2f}x{source[1] / footprint[1]:.2f}"

        quality_size = (
            "unknown" if plan is None or plan.quality_size is None
            else format_size(plan.quality_size)
        )

        print(
            "[OpenXRViewer] screen resolution "
            f"source_left={format_size(sources[0])} "
            f"source_right={format_size(sources[1])} "
            f"render_size={render_size_label} "
            f"screen_footprint_left={format_footprint(footprints[0])} "
            f"screen_footprint_right={format_footprint(footprints[1])} "
            f"projection_target_left={format_size(targets[0])} "
            f"projection_target_right={format_size(targets[1])} "
            f"quality_image={quality_size} "
            f"filter={plan.mode if plan is not None else 'unknown'} "
            f"rcas={getattr(self._vulkan_projection_screen_pass, 'rcas_sharpness', 0.0):.2f} "
            f"render_scale={self._openxr_render_scale:.2f} "
            f"runtime_capped={self._openxr_runtime_capped} "
            f"source_per_screen_pixel_left={format_density(sources[0], footprints[0])} "
            f"source_per_screen_pixel_right={format_density(sources[1], footprints[1])} "
            f"screen_m={float(screen[1]):.3f}x{float(screen[2]):.3f} "
            f"distance_m={float(np.linalg.norm(np.asarray(screen[0], dtype=np.float64))):.3f} "
            f"curved={bool(self._screen_curved)}",
            flush=True,
        )

    def _target_monitor_rect(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) of the captured monitor.

        Port of the legacy ``_get_target_monitor_rect``. Monitor indices
        follow the MSS 1-based convention; falls back to the primary monitor.
        Cached per monitor index so the Win32 enumeration runs once.
        """
        cached = getattr(self, "_target_mon_rect_cache", None)
        if cached is not None and cached[0] == self.config.monitor_index:
            return cached[1]
        if sys.platform != "win32":
            rect = (0, 0, 1920, 1080)
        else:
            from ctypes import wintypes

            class _RECT(ctypes.Structure):
                _fields_ = [
                    ("left", wintypes.LONG),
                    ("top", wintypes.LONG),
                    ("right", wintypes.LONG),
                    ("bottom", wintypes.LONG),
                ]

            class _MONITORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("rcMonitor", _RECT),
                    ("rcWork", _RECT),
                    ("dwFlags", wintypes.DWORD),
                ]

            monitors: list[tuple[int, int, int, int]] = []

            def _enumerate_monitor(
                _handle, _hdc, _p_rect, _lparam
            ) -> bool:
                info = _MONITORINFO()
                info.cbSize = ctypes.sizeof(_MONITORINFO)
                ctypes.windll.user32.GetMonitorInfoW(
                    _handle, ctypes.byref(info)
                )
                r = info.rcMonitor
                monitors.append(
                    (r.left, r.top, r.right - r.left, r.bottom - r.top)
                )
                return True

            _CALLBACK = ctypes.WINFUNCTYPE(
                wintypes.BOOL,
                wintypes.HMONITOR,
                wintypes.HDC,
                ctypes.POINTER(_RECT),
                wintypes.LPARAM,
            )
            ctypes.windll.user32.EnumDisplayMonitors(
                None, None, _CALLBACK(_enumerate_monitor), 0
            )
            index = max(0, int(self.config.monitor_index) - 1)
            rect = (
                monitors[index] if index < len(monitors) else (0, 0, 1920, 1080)
            )
        self._target_mon_rect_cache = (int(self.config.monitor_index), rect)
        return rect

    def _cursor_pixel_for_screen_uv(self, u: float, v: float) -> tuple[int, int]:
        """Map the bottom-to-top screen UV to virtual-desktop cursor pixels.

        Matches the legacy ``_screen_uv_to_source_top_uv``: v=0 is the bottom
        of the screen quad (image bottom), so the Windows cursor y must use
        ``(1 - v)`` because Windows y grows downward.
        """
        left, top, width, height = self._target_monitor_rect()
        crop_x, crop_y, crop_width, crop_height = self._screen_crop_uv()
        source_u = crop_x + max(0.0, min(1.0, float(u))) * crop_width
        source_v_top = crop_y + (1.0 - max(0.0, min(1.0, float(v)))) * crop_height
        return (
            int(left + source_u * width),
            int(top + source_v_top * height),
        )

    def _hand_keyboard_hit(self, hand_index: int) -> bool:
        """True when the hand's laser currently intersects the keyboard."""
        if not self._keyboard_visible:
            return False
        origin, direction = self._controller_interaction_ray(hand_index)
        if origin is None or direction is None:
            return False
        return self._keyboard_plane_hit(origin, direction) != (None, None)

    def _screen_edge_px_for_hand(self, hand_index: int):
        """Clamp the interaction ray to the screen edge in desktop pixels.

        An active touch drag that briefly grazes off-screen keeps updating at
        the clamped edge so Windows sees uninterrupted motion data (the legacy
        fast-drag "cursor stuck at edge" fix).
        """
        origin, direction = self._controller_interaction_ray(hand_index)
        if origin is None or direction is None:
            return None
        uv = self._screen_plane_uv(origin, direction)
        if uv is None:
            return None
        u = max(0.0, min(1.0, float(uv[0])))
        v = max(0.0, min(1.0, float(uv[1])))
        return self._cursor_pixel_for_screen_uv(u, v)

    def _clamp_touch_px(self, x: float, y: float) -> tuple[int, int]:
        """Clamp touch coordinates to the captured monitor's pixel bounds."""
        left, top, width, height = self._target_monitor_rect()
        if width > 0 and height > 0:
            x = max(float(left), min(float(left + width - 1), x))
            y = max(float(top), min(float(top + height - 1), y))
        return int(round(x)), int(round(y))

    def _update_touch_contacts(self, inputs, hits) -> bool:
        """Drive Windows multi-touch contacts for both hands (preferred).

        Returns True while touch injection is active, in which case the mouse
        click/drag fallback is disabled. Mirrors the legacy ``_handle_triggers``
        lifecycle with the documented bug fixes applied:
          * the raw laser-mapped pixel position is used directly (the second
            EMA stage caused drag lag / "fast drag = small move" / cursor hang),
          * an active contact survives off-screen by clamping to the screen
            edge, and
          * an UP fires at the current laser position (no post-release snap).
        ``SetCursorPos`` suppression during a two-contact gesture is handled
        by the caller via ``_touch_state``.
        """
        if not _TOUCH_AVAILABLE or _touch_injector is None:
            return False
        hands = []
        for name, hand_index, hit in (
            ("left", 0, hits[0]),
            ("right", 1, hits[1]),
        ):
            trigger = float(inputs[hand_index].get("trigger", 0.0) or 0.0)
            keyboard_hit = self._hand_keyboard_hit(hand_index)
            valid = hit is not None and not keyboard_hit
            if valid:
                self._touch_px[name] = self._cursor_pixel_for_screen_uv(
                    hit[0], hit[1]
                )
            else:
                edge = self._screen_edge_px_for_hand(hand_index)
                if edge is not None:
                    self._touch_px[name] = edge
            self._touch_valid[name] = valid
            suffix = "l" if hand_index == 0 else "r"
            grip = bool(
                float(inputs[hand_index].get("grip", 0.0) or 0.0) > 0.5
                and getattr(self, f"_grip_target_{suffix}") in ("screen", "keyboard")
            )
            trig_prev = self._touch_trig_prev[name]
            if self._touch_state[name] == "down":
                want_down = trigger > 0.3 and not grip
            else:
                want_down = (
                    trigger >= 0.7 and trig_prev < 0.7 and valid and not grip
                )
            hands.append(
                {
                    "name": name,
                    "contact_id": (
                        _TOUCH_CONTACT_ID_LEFT
                        if hand_index == 0
                        else _TOUCH_CONTACT_ID_RIGHT
                    ),
                    "want_down": want_down,
                    "px": self._touch_px[name],
                    "trig": trigger,
                }
            )
        # Two simultaneous DOWNs spread around their midpoint so pinch/zoom
        # responds with less physical travel (legacy gain).
        if len(hands) == 2 and all(hand["want_down"] for hand in hands):
            gain = float(_TOUCH_PINCH_SPREAD_GAIN)
            if gain > 1.0:
                p0 = hands[0]["px"]
                p1 = hands[1]["px"]
                cx = (float(p0[0]) + float(p1[0])) * 0.5
                cy = (float(p0[1]) + float(p1[1])) * 0.5
                hands[0]["px"] = self._clamp_touch_px(
                    cx + (float(p0[0]) - cx) * gain,
                    cy + (float(p0[1]) - cy) * gain,
                )
                hands[1]["px"] = self._clamp_touch_px(
                    cx + (float(p1[0]) - cx) * gain,
                    cy + (float(p1[1]) - cy) * gain,
                )
        for hand in hands:
            self._touch_trig_prev[hand["name"]] = hand["trig"]
            # Only publish a real transition (DOWN / held UPDATE / UP from a
            # held contact), matching the legacy _handle_triggers call pattern.
            if hand["want_down"] or self._touch_state[hand["name"]] == "down":
                px = hand["px"]
                _touch_injector.set(
                    hand["contact_id"], px[0], px[1], hand["want_down"]
                )
            self._touch_state[hand["name"]] = "down" if hand["want_down"] else "idle"
        _touch_injector.flush()
        return bool(_touch_injector.available)

    def _cancel_touch_contacts(self) -> None:
        """Lift every active touch contact (menu open / grip / shutdown)."""
        if not _TOUCH_AVAILABLE or _touch_injector is None:
            return
        for name, contact_id in (
            ("left", _TOUCH_CONTACT_ID_LEFT),
            ("right", _TOUCH_CONTACT_ID_RIGHT),
        ):
            if self._touch_state[name] == "down":
                px = self._touch_px[name]
                _touch_injector.set(contact_id, px[0], px[1], want_down=False)
                self._touch_state[name] = "idle"
        _touch_injector.flush()

    def _physical_input_event_pending(self) -> bool:
        """Return whether a new non-injected physical input event arrived."""
        current = _physical_input_generation()
        previous = getattr(self, "_last_physical_input_generation", current)
        self._last_physical_input_generation = current
        return current != previous

    def _physical_input_has_priority(self, *, controller_sample: bool = True) -> bool:
        """Latch physical ownership until an intentional new trigger press."""
        inputs = (self._controller_input(0), self._controller_input(1))
        previous_triggers = self._physical_priority_trigger_down
        trigger_down = tuple(
            float(hand.get("trigger", 0.0) or 0.0) >= self._TRIGGER_PRESS_THRESHOLD
            or (previous and float(hand.get("trigger", 0.0) or 0.0) > self._TRIGGER_RELEASE_THRESHOLD)
            for hand, previous in zip(inputs, previous_triggers)
        )
        if controller_sample:
            self._physical_priority_trigger_down = trigger_down
        physical_event = self._physical_input_event_pending()
        if (
            physical_event
            or _physical_mouse_active(timeout=0.0)
            or _physical_keyboard_active(timeout=0.0)
        ):
            if physical_event:
                self._physical_priority_wait_for_release = True
            if not self._physical_input_override:
                self._physical_input_override = True
                self._physical_priority_wait_for_release = True
                self._reset_controller_interaction_state(desktop_only=True)
                self._release_locked_modifiers()
                self._kb_hover_l = None
                self._kb_hover_r = None
                self._kb_show_shifted = bool(self._caps_lock)
                self._scroll_accum_x = 0.0
                self._scroll_accum_y = 0.0
            if controller_sample and not any(trigger_down):
                self._physical_priority_wait_for_release = False
            return True
        if controller_sample and not any(trigger_down):
            self._physical_priority_wait_for_release = False
        if controller_sample and sum(trigger_down) == 1:
            hand = trigger_down.index(True)
            if not previous_triggers[hand]:
                self._pointer_control_hand = hand
        if (
            self._physical_input_override
            and controller_sample
            and not self._physical_priority_wait_for_release
            and not self._controller_input_disabled
            and not self._controller_toggle_wait_for_release
            and not any(previous_triggers)
            and sum(trigger_down) == 1
        ):
            self._physical_input_override = False
            self._touch_trig_prev = {"left": 0.0, "right": 0.0}
            self._pointer_resume_hand = self._pointer_control_hand
        return self._physical_input_override

    def _clear_screen_window_handles(self) -> None:
        self._window_handles_until = 0.0
        self._window_handle_hover = ()
        self._window_near_corners = ()
        self._window_cursor_hits = (None, None)
        grab = self._window_handle_grab
        if grab is not None:
            self._window_handle_grab = None
            self._window_handles_wait_for_release = True
            self._reset_screen_stick_motion()
            if grab.keyboard:
                if grab.screen[1] != self._keyboard_width:
                    self._keyboard_keys = []
            else:
                self._persist_screen_state(force=True)

    def _handle_screen_window_input(self, *, allow_hover: bool) -> bool:
        keyboard = self._keyboard_visible
        inputs = (self._controller_input(0), self._controller_input(1))
        previous = self._window_handle_buttons
        controls = ("trigger", "grip")
        press = (self._TRIGGER_PRESS_THRESHOLD if keyboard else SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD, 0.58)
        release = (SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD, 0.40)
        buttons = tuple(
            tuple(
                float(inputs[hand].get(control, 0.0) or 0.0)
                > (release[index] if previous[hand][index] else press[index])
                for index, control in enumerate(controls)
            )
            for hand in (0, 1)
        )
        self._window_handle_buttons = buttons
        screen = None if keyboard else self._effective_filament_screen()
        grab = self._window_handle_grab
        available = (
            (not self._tool_quads_disabled() if keyboard else screen is not None)
            and allow_hover and not self._screen_crop_editing and not self._settings_menu.visible
            and not self._controller_input_disabled and not self._crop_wait_for_release
            and not self._tool_quads_dead and not _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS")
        )
        if not available or (grab is not None and grab.keyboard != keyboard):
            self._clear_screen_window_handles()
        if self._window_handles_wait_for_release:
            if not any(any(pair) for pair in buttons):
                self._window_handles_wait_for_release = False
            return True
        if not available:
            return False

        grab = self._window_handle_grab
        if grab is not None:
            aim = self._aim_mat_l if grab.hand == 0 else self._aim_mat_r
            origin, direction = self._controller_interaction_ray(grab.hand, snap_to_screen=False)
            held = buttons[grab.hand][controls.index(grab.control)]
            if not held or aim is None or origin is None or direction is None:
                self._clear_screen_window_handles()
                if aim is not None:
                    self._window_handles_until = self._frame_now + HIDE_DELAY_S
                return True
            if grab.handle == MOVE_HANDLE:
                hand_input = inputs[grab.hand]
                if grab.keyboard:
                    adjusted = self._apply_keyboard_grip_stick(hand_input)
                    if adjusted:
                        position = self._keyboard_pose_mat4()[:3, 3]
                        grab.screen = (position, self._keyboard_width, self._keyboard_height, ())
                else:
                    adjusted = self._apply_screen_grip_stick(hand_input, self._window_cursor_hits[grab.hand])
                    if adjusted:
                        grab.screen = self._filament_screen
                if adjusted:
                    # Rebase on stick motion so releasing the stick doesn't undo the adjustment.
                    grab.origin, grab.direction = origin.copy(), direction.copy()
                    self._window_handles_until = self._frame_now + HIDE_DELAY_S
                    return True
            head = None if self._head_position_w is None else np.asarray(self._head_position_w)
            result = grab.apply(origin, direction, head)
            if grab.keyboard:
                position, width, _, _ = result
                if grab.handle != MOVE_HANDLE:
                    self._keyboard_width = max(0.3, min(4.0, width))
                    self._keyboard_height = self._keyboard_width * _KB_TEX_H / float(_KB_TEX_W)
                self._set_keyboard_world_position(position)
            else:
                self._filament_screen = result
            self._window_handles_until = self._frame_now + HIDE_DELAY_S
            return True

        if keyboard:
            basis = self._keyboard_pose_mat4()
            width, height = self._keyboard_width, self._keyboard_height
            panel = (basis[:3, 3].copy(), width, height, ())
        else:
            panel = self._filament_screen
            _, width, height, _ = screen
        margins = self._screen_crop_handle_margins(panel if keyboard else screen)
        aspect_steps = round(32.0 * width / height)
        next_hover = ()
        nearby = set()
        cursor_hits = [None, None]
        for hand, aim in enumerate((self._aim_mat_l, self._aim_mat_r)):
            if aim is None:
                continue
            origin, direction = self._controller_interaction_ray(hand, snap_to_screen=False)
            if origin is None or direction is None:
                continue
            if keyboard:
                local = self._keyboard_ray_local(origin, direction, basis)
                if local is None:
                    continue
                reach, x, y = local
                hit = (x / width + 0.5, y / height + 0.5)
            else:
                hit = self._screen_ray_hit(aim, origin, direction, unbounded=True)
            if hit is None or not near_window_perimeter(*hit, margins):
                continue
            self._window_handles_until = self._frame_now + HIDE_DELAY_S
            handle = window_handle_at(*hit, margins, aspect_steps=aspect_steps)
            corner = window_corner_near(*hit, margins)
            if corner:
                nearby.add(corner)
            if handle or (
                not (0.0 <= hit[0] <= 1.0 and 0.0 <= hit[1] <= 1.0)
                and (corner or window_edge_gap_at(*hit, margins, aspect_steps=aspect_steps))
            ):
                cursor_hits[hand] = hit
            if not handle:
                continue
            next_hover = handle
            control = next((name for name, down, was_down in zip(
                controls, buttons[hand], previous[hand], strict=True
            ) if down and not was_down), None)
            if control is None:
                continue
            if not keyboard:
                world_hit = self._screen_uv_to_world(*hit)
                if world_hit is None:
                    continue
                reach = float(np.dot(world_hit - origin, direction))
            if not math.isfinite(reach) or reach < 0.03:
                continue
            if not keyboard:
                _position, width, height, rotation = screen
                basis = euler_to_mat4(*(math.radians(value) for value in rotation))
            # Scale from the actual picked corner about the fixed panel center.
            axis = basis[:3, 0] * (width * (hit[0] - 0.5)) + basis[:3, 1] * (height * (hit[1] - 0.5))
            self._window_handle_grab = ScreenHandleGrab(
                hand, control, handle, panel, origin.copy(), direction.copy(), reach, axis, keyboard=keyboard,
                resize_normal=basis[:3, 2].copy(),
            )
            self._window_handle_hover = handle
            self._window_near_corners = ()
            self._window_cursor_hits = (hit, None) if hand == 0 else (None, hit)
            self._reset_screen_stick_motion()
            self._reset_controller_interaction_state(desktop_only=True)
            if keyboard:
                self._kb_hover_l = self._kb_hover_r = None
            self._pulse_haptic("/user/hand/left" if hand == 0 else "/user/hand/right")
            return True
        self._window_handle_hover = next_hover
        self._window_near_corners = tuple(sorted(nearby))
        self._window_cursor_hits = tuple(cursor_hits)
        return False

    def _set_screen_crop_editing(self, enabled: bool) -> None:
        if enabled and (self._tool_quads_dead or _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS")):
            return
        self._clear_screen_window_handles()
        self._screen_crop_editing = enabled
        self._crop_hover = ()
        self._crop_drag = None
        self._crop_wait_for_release = True
        self._reset_controller_interaction_state(desktop_only=True)
        for button in self._shortcut_last:
            self._shortcut_last[button] = False
            self._shortcut_pressed_at[button] = 0.0
            self._shortcut_long_fired[button] = False
        if enabled:
            self._close_settings_menu()
        else:
            self._persist_screen_state(force=True)
        self._refresh_crop_menu_values()
        self._settings_menu.mark_dirty()

    def _set_manual_crop_edges(self, edges: tuple[float, ...], *, persist: bool = False) -> None:
        if edges != self._screen_crop_sides() or self._screen_dynamic_crop or self._screen_auto_crop_pending:
            self._screen_crop_edges = edges
            self._screen_dynamic_crop = False
            self._screen_auto_crop_pending = False
            self._screen_crop_detector_inflight = False
            self._reset_screen_crop_hysteresis()
            self._refresh_crop_menu_values()
            self._settings_menu.mark_dirty()
        if persist:
            self._persist_screen_state(force=True)

    def _refresh_crop_menu_values(self) -> None:
        for side, value in zip(CROP_SIDES, self._screen_crop_sides(), strict=True):
            self._settings_menu_values[f"screen:crop_{side}"] = value
        self._settings_menu_values["screen:edit_crop"] = self._screen_crop_editing
        self._settings_menu_values["screen:dynamic_crop"] = self._screen_dynamic_crop

    def _screen_crop_handle_margins(self, screen) -> tuple[int, int]:
        position, width, height, _rotation = screen
        distance = 2.0 if self._head_position_w is None else math.dist(position, self._head_position_w)
        # Use the farthest corner as the target distance so controls remain
        # easy to acquire at the sides of a large virtual screen.
        return crop_margin_steps(width, height, distance + 0.5 * math.hypot(width, height))

    def _cancel_blank_crop_trigger(self) -> None:
        # Don't arm a held trigger after regaining focus or after a chord.
        self._blank_crop_pressed = True
        self._blank_crop_started_at = None
        self._settings_menu.reset_trigger_sample(1)

    def _right_trigger_is_on_crop_blank(self) -> bool:
        screen = self._effective_filament_screen()
        if (
            screen is None or self._aim_mat_r is None or self._settings_menu.visible
            or self._controller_input_disabled or self._controller_calibration_mode
            or self._window_handle_grab is not None or self._window_handles_wait_for_release
            or self._crop_drag is not None or self._crop_wait_for_release
            or self._grip_l_now or self._grip_r_now or self._tool_quads_dead
            or _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS")
        ):
            return False
        origin, direction = self._controller_interaction_ray(1)
        if origin is None or direction is None:
            return False
        hit = self._screen_ray_hit(self._aim_mat_r, origin, direction, unbounded=True)
        if hit is not None:
            u, v = hit
            if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                return False
            margins = self._screen_crop_handle_margins(screen)
            if self._screen_crop_editing:
                if crop_handle_at(u, v, margins):
                    return False
            elif not self._keyboard_visible and self._window_hit_blocks_blank(u, v, margins, screen[1], screen[2]):
                return False
        if self._keyboard_visible:
            keyboard = self._keyboard_pose_mat4()
            local = self._keyboard_ray_local(origin, direction, keyboard)
            if local is not None:
                _, x, y = local
                width, height = self._keyboard_width, self._keyboard_height
                u, v = x / width + 0.5, y / height + 0.5
                if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                    return False
                margins = self._screen_crop_handle_margins((keyboard[:3, 3], width, height, ()))
                if not self._screen_crop_editing and self._window_hit_blocks_blank(u, v, margins, width, height):
                    return False
        return (
            not self._media_overlay_visible()
            or self._media_overlay_ray_hit(1, browser=bool(self._media_overlay_state.get("browser_visible"))) is None
        )

    @staticmethod
    def _window_hit_blocks_blank(u: float, v: float, margins: tuple[int, int], width: float, height: float) -> bool:
        aspect_steps = round(32.0 * width / height)
        return bool(
            window_corner_near(u, v, margins) or window_handle_at(u, v, margins, aspect_steps=aspect_steps)
            or window_edge_gap_at(u, v, margins, aspect_steps=aspect_steps)
        )

    def _handle_blank_crop_trigger(self) -> bool:
        """Take over a right press begun on blank space, through its release."""
        trigger = float(self._controller_input(1).get("trigger", 0.0) or 0.0)
        released = trigger <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD
        if not self._blank_crop_pressed and trigger >= SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD:
            self._blank_crop_pressed = True
            if not self._settings_menu_trigger_down[1] and self._right_trigger_is_on_crop_blank():
                self._blank_crop_captured = True
                self._blank_crop_started_at = self._shortcut_time()
                self._settings_menu.reset_trigger_sample(1)
                return True
        captured = self._blank_crop_captured
        started_at = self._blank_crop_started_at
        if captured and started_at is not None:
            if not self._right_trigger_is_on_crop_blank():
                self._blank_crop_started_at = None
            elif self._shortcut_time() - started_at >= _CROP_BLANK_HOLD_SECONDS:
                self._blank_crop_started_at = None
                self._set_screen_crop_editing(not self._screen_crop_editing)
            elif released:
                self._open_settings_menu()
        if released:
            self._blank_crop_pressed = False
            self._blank_crop_captured = False
            self._blank_crop_started_at = None
        return captured

    def _handle_screen_crop_input(self, *, allow_drag: bool) -> bool:
        self._crop_hover = ()
        if not self._screen_crop_editing and not self._crop_wait_for_release:
            return False
        inputs = (self._controller_input(0), self._controller_input(1))
        triggers = tuple(float(hand.get("trigger", 0.0) or 0.0) for hand in inputs)
        if self._crop_wait_for_release:
            shortcuts_released = not any(
                self._shortcut_pressed(hand, button)
                for hand in inputs for button in ("stick_click", "grip", "menu_button", "a_button", "b_button", "x_button", "y_button")
            )
            if shortcuts_released and all(trigger <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD for trigger in triggers):
                self._crop_wait_for_release = False
            return True
        screen = self._effective_filament_screen()
        if screen is None or self._controller_input_disabled or self._settings_menu.visible or not allow_drag:
            if self._crop_drag is not None:
                self._crop_drag = None
                self._crop_wait_for_release = True
            return True
        drag = self._crop_drag
        if drag is not None and triggers[drag[0]] <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD:
            self._crop_drag = None
            self._crop_wait_for_release = True
            self._persist_screen_state(force=True)
            return True
        margins = self._screen_crop_handle_margins(screen)
        for hand in ((drag[0],) if drag is not None else (0, 1)):
            aim = self._aim_mat_l if hand == 0 else self._aim_mat_r
            origin, direction = self._controller_interaction_ray(hand)
            if aim is None or origin is None or direction is None:
                if drag is not None:
                    self._crop_drag = None
                    self._crop_wait_for_release = True
                continue
            full_hit = self._screen_ray_hit(aim, origin, direction, full_source=True, unbounded=True)
            if full_hit is None:
                continue
            if drag is None:
                left, top, width, height = self._screen_crop_uv()
                u = (full_hit[0] - left) / width
                v = (full_hit[1] - (1.0 - top - height)) / height
                sides = crop_handle_at(u, v, margins)
                if sides:
                    self._crop_hover = sides
                    if triggers[hand] >= SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD:
                        self._crop_drag = hand, sides, self._screen_crop_sides(), full_hit
                        self._pulse_haptic("/user/hand/left" if hand == 0 else "/user/hand/right")
                        break
            else:
                self._set_manual_crop_edges(drag_crop_edges(drag[2], drag[1], drag[3], full_hit))
        return True

    def _handle_vulkan_pointer_input(self) -> None:
        """Reuse legacy trigger hold/drag semantics for the Vulkan screen."""
        self._right_grip_screen_pointer_applied = False
        self._sync_media_controller_mode()
        desktop_input_blocked = self._media_player_mode_active() or self._physical_input_has_priority()
        now = time.perf_counter()
        inputs = (self._controller_input(0), self._controller_input(1))
        hits = (self._screen_ray_hit_for_hand(0), self._screen_ray_hit_for_hand(1))
        left_grip = bool(inputs[0].get("grip", 0.0) > 0.5)
        right_grip = bool(inputs[1].get("grip", 0.0) > 0.5)
        if not (
            right_grip
            and not left_grip
            and (self._grip_target_r == "keyboard" or (self._grip_target_r == "screen" and hits[1] is not None))
        ):
            self._reset_screen_stick_motion()
        stick_active = (
            abs(float(inputs[0].get("joystick_x", 0.0))) > 0.04
            or abs(float(inputs[0].get("joystick_y", 0.0))) > 0.04,
            abs(float(inputs[1].get("joystick_x", 0.0))) > self._input_deadzone()
            or abs(float(inputs[1].get("joystick_y", 0.0))) > self._input_deadzone(),
        )
        grip_matrices = (self._grip_mat_l, self._grip_mat_r)
        grip_values = (left_grip, right_grip)
        for index, suffix in enumerate(("l", "r")):
            target_attr = f"_grip_target_{suffix}"
            anchor_attr = "_left_grab_anchor" if index == 0 else "_right_grab_anchor"
            rotation_attr = f"_grip_rotation_anchor_{suffix}"
            screen_rotation_attr = f"_screen_rotation_anchor_{suffix}"
            if not grip_values[index]:
                setattr(self, target_attr, None)
                setattr(self, anchor_attr, None)
                setattr(self, rotation_attr, None)
                setattr(self, screen_rotation_attr, None)
                setattr(self, f"_kb_grab_local_{suffix}", None)
                if index == 0:
                    self._grip_screen_rotation_snapped_l = False
                setattr(self, f"_screen_hit_grab_anchor_{suffix}", None)
                continue
            if getattr(self, target_attr) is None:
                # Match the legacy rising-edge latch: a highlighted key is
                # sufficient to select the keyboard, even if the ray is in a
                # key gap on the next frame.
                keyboard_hit = self._keyboard_visible and (
                    getattr(self, f"_kb_hover_{suffix}") is not None
                    or self._hand_keyboard_hit(index)
                )
                if keyboard_hit:
                    setattr(self, target_attr, "keyboard")
                elif hits[index] is not None:
                    setattr(self, target_attr, "screen")

            if (
                index == 0
                and getattr(self, target_attr) == "screen"
                and getattr(self, rotation_attr) is None
                and grip_matrices[index] is not None
                and self._filament_screen is not None
            ):
                # The old renderer records the left grip pose on the rising
                # edge. Without this anchor the later 45-degree snap test can
                # never observe wrist rotation.
                setattr(
                    self,
                    rotation_attr,
                    np.asarray(grip_matrices[index][:3, :3], dtype=np.float64).copy(),
                )
                screen_rotation = self._filament_screen[3]
                normalized_roll = ((float(screen_rotation[2]) + 180.0) % 360.0) - 180.0
                if abs(normalized_roll) < 45.0:
                    base_roll = 0.0
                elif 45.0 <= normalized_roll < 135.0:
                    base_roll = 90.0
                elif -135.0 < normalized_roll <= -45.0:
                    base_roll = -90.0
                else:
                    base_roll = 0.0
                setattr(
                    self,
                    screen_rotation_attr,
                    (
                        float(screen_rotation[0]),
                        float(screen_rotation[1]),
                        base_roll,
                    ),
                )
                self._grip_screen_rotation_snapped_l = False

        both_grips = left_grip and right_grip
        if both_grips and not any(stick_active) and all(
            matrix is not None for matrix in grip_matrices
        ):
            common_target = (
                self._grip_target_l
                if self._grip_target_l == self._grip_target_r
                else None
            )
            center = (
                grip_matrices[0][:3, 3].astype(np.float64)
                + grip_matrices[1][:3, 3].astype(np.float64)
            ) * 0.5
            if common_target == "screen" and self._filament_screen is not None:
                if self._both_grip_anchor is None:
                    self._both_grip_anchor = (
                        "screen",
                        np.asarray(self._filament_screen[0], dtype=np.float64) - center,
                    )
                self._set_filament_screen_pose(center + self._both_grip_anchor[1])
            elif common_target == "keyboard":
                if self._both_grip_anchor is None:
                    self._both_grip_anchor = (
                        "keyboard", self._keyboard_pose_mat4()[:3, 3] - center
                    )
                keyboard_position = center + self._both_grip_anchor[1]
                self._set_keyboard_world_position(keyboard_position)
        else:
            self._both_grip_anchor = None
            for index, suffix in enumerate(("l", "r")):
                if not grip_values[index] or grip_matrices[index] is None:
                    continue
                anchor_attr = "_left_grab_anchor" if index == 0 else "_right_grab_anchor"
                rotation_attr = f"_grip_rotation_anchor_{suffix}"
                screen_rotation_attr = f"_screen_rotation_anchor_{suffix}"
                if stick_active[index]:
                    setattr(self, anchor_attr, None)
                    setattr(self, rotation_attr, None)
                    setattr(self, f"_screen_hit_grab_anchor_{suffix}", None)
                    setattr(self, f"_kb_grab_local_{suffix}", None)
                    continue
                target = getattr(self, f"_grip_target_{suffix}")
                if target == "keyboard":
                    # Port the legacy keyboard grip-to-move behavior: keep
                    # the laser's original keyboard-local point attached
                    # while moving the panel on a sphere around the head.
                    ray_origin, ray_direction = self._controller_interaction_ray(index)
                    if ray_origin is None or ray_direction is None:
                        continue
                    keyboard_pose = self._keyboard_pose_mat4()
                    normal = keyboard_pose[:3, 2].astype(np.float64)
                    denominator = float(np.dot(normal, ray_direction))
                    if abs(denominator) < 1e-6:
                        continue
                    distance = float(
                        np.dot(normal, keyboard_pose[:3, 3] - ray_origin)
                        / denominator
                    )
                    if distance < 0.05:
                        continue
                    hit_world = (
                        np.asarray(ray_origin, dtype=np.float64)
                        + np.asarray(ray_direction, dtype=np.float64) * distance
                    )
                    local_hit = np.linalg.inv(keyboard_pose) @ np.append(
                        hit_world, 1.0
                    )
                    keyboard_local_attr = f"_kb_grab_local_{suffix}"
                    keyboard_local = getattr(self, keyboard_local_attr)
                    if keyboard_local is None:
                        setattr(
                            self,
                            keyboard_local_attr,
                            np.asarray(local_hit[:2], dtype=np.float64),
                        )
                        continue

                    desired_center = (
                        hit_world
                        - keyboard_pose[:3, 0] * float(keyboard_local[0])
                        - keyboard_pose[:3, 1] * float(keyboard_local[1])
                    )
                    if self._head_position_w is not None:
                        head = np.asarray(self._head_position_w, dtype=np.float64)
                        current_radius_vector = keyboard_pose[:3, 3] - head
                        current_radius = float(np.linalg.norm(current_radius_vector))
                        desired_radius_vector = desired_center - head
                        desired_radius = float(np.linalg.norm(desired_radius_vector))
                        if current_radius > 1e-6 and desired_radius > 1e-6:
                            desired_center = (
                                head
                                + desired_radius_vector / desired_radius * current_radius
                            )
                    self._set_keyboard_world_position(desired_center)
                elif target == "screen" and self._filament_screen is not None:
                    # Match the legacy renderer: the point selected by the
                    # visible laser stays attached to the same screen-local
                    # coordinate while the hand moves or rotates.
                    hit_world = self._screen_hit_world_for_hand(index)
                    if hit_world is None:
                        continue
                    screen_position, screen_width, screen_height, screen_rotation = (
                        self._filament_screen
                    )
                    screen_pose = self._filament_screen_pose_mat4()
                    screen_center = screen_pose[:3, 3].astype(np.float64)
                    screen_basis = screen_pose[:3, :3].astype(np.float64)
                    hit_anchor_attr = f"_screen_hit_grab_anchor_{suffix}"
                    hit_anchor = getattr(self, hit_anchor_attr)
                    if hit_anchor is None:
                        hit_anchor = screen_basis.T @ (hit_world - screen_center)
                        setattr(self, hit_anchor_attr, hit_anchor)
                    target_center = hit_world - screen_basis @ hit_anchor
                    target_rotation = screen_rotation
                    if index == 1 and self._head_position_w is not None:
                        # Right-hand legacy drag orbits around the head while
                        # preserving the current screen distance and keeps the
                        # screen normal aimed back at the head.
                        head = np.asarray(self._head_position_w, dtype=np.float64)
                        original_radius = float(np.linalg.norm(screen_center - head))
                        radial = target_center - head
                        radial_length = float(np.linalg.norm(radial))
                        if original_radius > 1e-6 and radial_length > 1e-6:
                            target_center = head + radial / radial_length * original_radius
                            dx, dy, dz = (target_center - head) / original_radius
                            target_rotation = (
                                math.degrees(math.atan2(-float(dx), -float(dz))),
                                math.degrees(math.asin(max(-1.0, min(1.0, float(dy))))),
                                float(screen_rotation[2]),
                            )
                    self._set_filament_screen_pose(target_center, target_rotation)
                    if index == 0:
                        self._apply_grip_screen_rotation(index)
        if (
            right_grip
            and not left_grip
            and getattr(self, "_grip_target_r", None) == "screen"
            and self._filament_screen is not None
        ):
            self._right_grip_screen_pointer_applied = True
            self._apply_screen_grip_stick(inputs[1], hits[1])
        if right_grip and not left_grip and self._grip_target_r == "keyboard":
            self._apply_keyboard_grip_stick(inputs[1])
        # Screen/keyboard panel transforms remain available during physical
        # ownership. Only OS mouse, touch and keyboard injection is suspended.
        if desktop_input_blocked:
            return
        resume_hand = self._pointer_resume_hand
        self._pointer_resume_hand = None
        resume_mouse_click = (
            resume_hand is not None
            and hits[resume_hand] is not None
            and not self._hand_keyboard_hit(resume_hand)
            and float(inputs[resume_hand].get("trigger", 0.0) or 0.0) >= self._TRIGGER_PRESS_THRESHOLD
        )
        if resume_mouse_click or any(state != "idle" for state in self._pointer_state.values()):
            # The takeover press uses the existing immediate mouse click/drag
            # path. Keep that gesture on mouse input until release so touch
            # injection cannot turn the same press into a second click.
            touch_active = False
            for name, hand in zip(("left", "right"), inputs):
                self._touch_trig_prev[name] = float(hand.get("trigger", 0.0) or 0.0)
        else:
            touch_active = self._update_touch_contacts(inputs, hits)
        for name, hand, hit, down_flag, up_flag in (
            ("left", inputs[0], hits[0], _MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
            ("right", inputs[1], hits[1], _MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
        ):
            trigger = float(hand.get("trigger", 0.0) or 0.0)
            state = self._pointer_state[name]
            hand_index = 0 if name == "left" else 1
            keyboard_hit = self._hand_keyboard_hit(hand_index)
            if touch_active:
                # Windows multi-touch is the preferred input. The OS pins the
                # cursor to an active contact, so only move SetCursorPos for
                # hover, and never fight a two-contact gesture (pinch/zoom/pan)
                # with it.
                if (
                    hand_index == self._pointer_control_hand
                    and hit is not None
                    and not keyboard_hit
                    and not (
                        self._touch_state["left"] == "down"
                        and self._touch_state["right"] == "down"
                    )
                ):
                    _set_cursor_pos(*self._cursor_pixel_for_screen_uv(hit[0], hit[1]))
                self._pointer_state[name] = "idle"
                continue
            if hit is None or keyboard_hit:
                if state != "idle":
                    _send_mouse_flags(up_flag)
                self._pointer_state[name] = "idle"
                continue
            # Follow the last pressed controller's circle; another controller's
            # hover must not move the desktop cursor away from that click.
            if hand_index == self._pointer_control_hand or trigger >= 0.7 or state == "dragging":
                _set_cursor_pos(*self._cursor_pixel_for_screen_uv(hit[0], hit[1]))
            if state == "idle" and trigger >= 0.7:
                _send_mouse_flags(down_flag)
                _send_mouse_flags(up_flag)
                self._pointer_press_time[name] = now
                self._pointer_state[name] = "pressed"
            elif state == "pressed":
                if trigger <= 0.3:
                    self._pointer_state[name] = "idle"
                elif now - self._pointer_press_time[name] >= 0.35:
                    _send_mouse_flags(down_flag)
                    self._pointer_state[name] = "dragging"
            elif state == "dragging":
                if trigger <= 0.3:
                    _send_mouse_flags(up_flag)
                    self._pointer_state[name] = "idle"

    def _open_settings_menu(self) -> None:
        self._cancel_touch_contacts()
        if self._head_position_w is None or self._head_model_matrix is None:
            return
        self._reset_settings_menu_grab()
        self._settings_menu_handle_until = 0.0
        pose = self._settings_menu_matrix()
        first_open = pose is None
        if first_open:
            pose = self._head_panel_view_matrix()
            pose[:3, 3] -= pose[:3, 2] * 1.1 + pose[:3, 1] * 0.12
        recalled = self._recall_tool_panel(pose, SETTINGS_MENU_WORLD_SIZE, prefer_below=False, first_open=first_open)
        if first_open or recalled is not pose:
            self._set_settings_menu_matrix(recalled)
        self._refresh_settings_menu_values()
        self._refresh_openxr_media_state(force=True)
        self._settings_menu.open()

    def _close_settings_menu(self) -> None:
        self._settings_menu.close()
        self._persist_panel_layout()

    def _head_panel_view_matrix(self) -> np.ndarray:
        head = self._head_model_matrix.copy()
        head[:3, 3] = self._head_position_w
        return head

    def _recall_tool_panel(self, pose, size, *, prefer_below: bool, first_open: bool = False):
        frustum = view_rect(self._head_fovs)
        if frustum is None or self._head_model_matrix is None or self._head_position_w is None:
            return pose
        head = self._head_panel_view_matrix()
        screen = self._effective_filament_screen()
        occluder = None
        if screen is not None:
            position, width, height, rotation = screen
            screen_pose = euler_to_mat4(*(math.radians(value) for value in rotation)).astype(np.float64)
            screen_pose[:3, 3] = position
            occluder = panel_view_rect(head, screen_pose, (width, height))
        return recall_panel(
            head, frustum, pose, size, occluder=occluder, prefer_below=prefer_below, keep_visible=not first_open,
        )

    def _recall_keyboard_layout(self) -> None:
        pose = self._keyboard_pose_mat4()
        recalled = self._recall_tool_panel(pose, (self._keyboard_width, self._keyboard_height), prefer_below=True)
        if recalled is not pose:
            self._keyboard_rotation_offset[:] = 0.0
        self._set_keyboard_world_position(recalled[:3, 3])

    def _load_panel_layout(self) -> None:
        self._panel_layout_last_saved = {}
        states = self.config.filament_screen_states
        state = states.get(_PANEL_LAYOUT_STATE_KEY) if isinstance(states, dict) else None
        if not isinstance(state, dict):
            return

        def vector(data, key, length):
            result = np.asarray(data[key], dtype=np.float64)
            if result.shape != (length,) or not np.isfinite(result).all():
                raise ValueError(key)
            return result

        try:
            keyboard = state["keyboard"]
            position = vector(keyboard, "position", 3)
            rotation = vector(keyboard, "rotation_offset", 2)
            width = float(keyboard["width"])
            if not math.isfinite(width) or not 0.3 <= width <= 4.0:
                raise ValueError("keyboard width")
            self._keyboard_world_position = position
            self._keyboard_rotation_offset = rotation
            self._keyboard_width = width
            self._keyboard_height = width * _KB_TEX_H / float(_KB_TEX_W)
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        try:
            menu = state["menu"]
            position = vector(menu, "position", 3)
            quaternion = vector(menu, "quaternion", 4)
            norm = float(np.linalg.norm(quaternion))
            if not math.isfinite(norm) or norm < 1e-6:
                raise ValueError("menu quaternion")
            self._settings_menu_pose = tuple(map(float, position)), tuple(map(float, quaternion / norm))
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        self._panel_layout_last_saved = self._panel_layout_payload()

    def _panel_layout_payload(self) -> dict:
        state = {}
        if self._keyboard_world_position is not None:
            state["keyboard"] = {
                "position": self._keyboard_world_position.tolist(),
                "width": float(self._keyboard_width),
                "rotation_offset": self._keyboard_rotation_offset.tolist(),
            }
        if self._settings_menu_pose is not None:
            position, quaternion = self._settings_menu_pose
            state["menu"] = {"position": list(position), "quaternion": list(quaternion)}
        return state

    def _persist_panel_layout(self) -> None:
        if not callable(self._on_controller_shortcut):
            return
        state = self._panel_layout_payload()
        if state and state != self._panel_layout_last_saved and self._on_controller_shortcut(
            "persist_openxr_screen_state", environment=_PANEL_LAYOUT_STATE_KEY, state=state,
        ):
            self._panel_layout_last_saved = state
            if isinstance(self.config.filament_screen_states, dict):
                self.config.filament_screen_states[_PANEL_LAYOUT_STATE_KEY] = state

    def _settings_menu_matrix(self) -> np.ndarray | None:
        if self._settings_menu_pose is None:
            return None
        position, quaternion = self._settings_menu_pose
        qx, qy, qz, qw = quaternion
        quaternion_value = type(
            "MenuQuaternion", (), {"x": qx, "y": qy, "z": qz, "w": qw}
        )()
        matrix = _xr_quat_to_mat4(quaternion_value).astype(np.float64)
        matrix[:3, 3] = np.asarray(position, dtype=np.float64)
        return matrix

    def _set_settings_menu_matrix(self, matrix: np.ndarray) -> None:
        self._settings_menu_pose = (
            tuple(float(value) for value in matrix[:3, 3]),
            tuple(float(value) for value in _mat3_to_quat_xyzw(matrix[:3, :3])),
        )

    def _resolve_environment_selection(
        self, model: str
    ) -> tuple[Path | None, Path, Path | None]:
        environments_root = Path(__file__).resolve().parent / "environments"
        requested = str(model or "Default").strip() or "Default"
        canonical = next(
            (key for key in discover_environment_keys() if key.lower() == requested.lower()),
            requested,
        )
        room_dir = environments_root / canonical
        profile_path = room_dir / "profile.json"
        if not profile_path.is_file():
            raise FileNotFoundError(f"environment profile not found: {profile_path}")
        profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        if not isinstance(profile, dict):
            raise ValueError(f"environment profile root must be an object: {profile_path}")
        glb_value = profile.get("glb", "environment.glb")
        glb_path = None
        if glb_value not in (None, "", False):
            glb_path = room_dir / str(glb_value)
            if not glb_path.is_file():
                raise FileNotFoundError(f"environment GLB not found: {glb_path}")
        background = profile.get("background")
        background = background if isinstance(background, dict) else {}
        image_value = (
            background.get("image") or background.get("path")
            or background.get("file") or profile.get("background_image")
        )
        panorama_path = None
        if image_value:
            panorama_path = room_dir / str(image_value)
            if not panorama_path.is_file():
                raise FileNotFoundError(
                    f"environment panorama not found: {panorama_path}"
                )
        if glb_path is None and panorama_path is None and canonical != "Default":
            raise ValueError(f"environment has neither GLB nor panorama: {canonical}")
        return glb_path, profile_path, panorama_path

    def _release_panorama_sources(self) -> None:
        if self._panorama_staging is not None:
            self._panorama_staging.close()
            self._panorama_staging = None
        if self._panorama_swapchain is not None:
            self._destroy_projection_swapchain(self._panorama_swapchain)
            self._panorama_swapchain = None
        for attribute in ("_vulkan_panorama_image", "_vulkan_panorama_staging"):
            image = getattr(self, attribute)
            if image is not None:
                image.close()
                setattr(self, attribute, None)
        self._panorama_size = None
        self._panorama_layer = None
        self._panorama_failed = False
        self._panorama_skip_logged = False
        if hasattr(self, "_panorama_initial_orientation"):
            del self._panorama_initial_orientation

    def _reset_environment_profile_state(self) -> None:
        self._filament_profile_data = {}
        self._filament_view_poses = ()
        self._filament_view_pose_index = 0
        self._room_seat_height_offset = 0.0
        self._filament_lighting_presets = ()
        self._filament_lighting_preset_index = 0
        self._profile_near_plane = 0.05
        self._profile_far_plane = 1000.0
        self._filament_scene_exposure = self.config.filament_scene_exposure_ev
        self._filament_skybox_brightness = self.config.filament_skybox_brightness
        self._filament_ambient_light_color = self.config.filament_ambient_light_color
        self._controller_ambient_light_color_override = None
        self._controller_hdr_ambient_light_color_override = None
        self._filament_ambient_light_intensity_lux = (
            self.config.filament_ambient_light_intensity_lux
        )
        self._controller_ambient_light_intensity_lux = (
            self.config.filament_controller_ambient_light_intensity_lux
        )
        self._controller_hdr_ambient_light_intensity_lux = (
            self.config.filament_controller_hdr_ambient_light_intensity_lux
        )
        self._controller_light_intensity_candela = (
            self.config.filament_controller_light_intensity_candela
        )
        self._filament_fill_light_color = self.config.filament_fill_light_color
        self._filament_fill_light_intensity = self.config.filament_fill_light_intensity
        self._filament_fill_light_direction = self.config.filament_fill_light_direction
        self._controller_head_light_weight = self.config.filament_controller_head_light_weight
        self._controller_top_light_weight = self.config.filament_controller_top_light_weight
        self._controller_top_light_color = self.config.filament_controller_top_light_color
        self._controller_head_light_offset = self.config.filament_controller_head_light_offset
        self._controller_top_light_offset = self.config.filament_controller_top_light_offset
        self._controller_head_light_falloff = self.config.filament_controller_head_light_falloff
        self._controller_top_light_falloff = self.config.filament_controller_top_light_falloff
        self._controller_head_light_cast_shadows = (
            self.config.filament_controller_head_light_cast_shadows
        )
        self._controller_top_light_cast_shadows = (
            self.config.filament_controller_top_light_cast_shadows
        )
        self._controller_screen_light_enabled = (
            self.config.filament_controller_screen_light_enabled
        )
        self._controller_screen_light_intensity_lux = (
            self.config.filament_controller_screen_light_intensity_lux
        )
        self._controller_screen_light_saturation = (
            self.config.filament_controller_screen_light_saturation
        )
        self._controller_screen_light_max_luminance = (
            self.config.filament_controller_screen_light_max_luminance
        )
        self._controller_screen_light_smoothing_seconds = (
            self.config.filament_controller_screen_light_smoothing_seconds
        )
        self._controller_screen_light_sample_hz = (
            self.config.filament_controller_screen_light_sample_hz
        )
        self._controller_screen_light_cast_shadows = (
            self.config.filament_controller_screen_light_cast_shadows
        )
        self._environment_screen_light_enabled = (
            self.config.filament_environment_screen_light_enabled
        )
        self._environment_screen_light_intensity_candela = (
            self.config.filament_environment_screen_light_intensity_candela
        )
        self._environment_screen_area_light_intensity = 6.0
        self._environment_screen_light_saturation = (
            self.config.filament_environment_screen_light_saturation
        )
        self._environment_screen_light_max_luminance = (
            self.config.filament_environment_screen_light_max_luminance
        )
        self._environment_screen_light_smoothing_seconds = (
            self.config.filament_environment_screen_light_smoothing_seconds
        )
        self._environment_screen_light_sample_hz = (
            self.config.filament_environment_screen_light_sample_hz
        )
        self._environment_screen_light_falloff = (
            self.config.filament_environment_screen_light_falloff
        )
        self._environment_screen_light_offset = (
            self.config.filament_environment_screen_light_offset
        )
        self._environment_screen_light_cast_shadows = (
            self.config.filament_environment_screen_light_cast_shadows
        )
        self._filament_glow_sample_hz = self.config.filament_glow_sample_hz
        self._filament_glow_smoothing_seconds = (
            self.config.filament_glow_smoothing_seconds
        )
        self._controller_hdr_lighting = False
        self._filament_screen = None
        self._filament_screen_initial = None
        self._filament_screen_profile_authored = False
        self._filament_screen_head_initialized = False
        self._filament_screen_state_environment = "Default"
        self._filament_screen_persisted_state = None
        self._filament_screen_last_persisted_signature = None
        self._filament_screen_last_persist_time = 0.0
        self._screen_crop_width_percent = 0.0
        self._screen_crop_height_percent = 0.0
        self._screen_crop_edges = None
        self._crop_drag = None
        self._screen_dynamic_crop = False
        self._screen_auto_crop_pending = False
        self._screen_crop_detector_inflight = False
        self._screen_crop_detector_next = 0.0
        self._screen_crop_last_detector_serial = -1
        self._screen_crop_hysteresis_candidate = None
        self._screen_crop_hysteresis_hits = 0
        self._settings_menu_allow_curve = True
        self._screen_curved = False
        self._screen_curve_half_angle = 0.0
        self._screen_initial_curve_half_angle = 0.0
        self._filament_glow_mode = "off"
        self._filament_glow_intensity = 0.175
        self._filament_glow_width = 0.75
        self._filament_glow_default_multiplier = 1.5
        self._filament_glow_intensity_multiplier = 0.0
        self._filament_glow_shell_default_multiplier = 1.85
        self._filament_glow_shell_intensity_multiplier = 0.0
        self._filament_glow_shell_radius = 20.0
        self._filament_glow_shell_height = 9.5
        self._veil_intensity = 1.5
        self._veil_alpha = 1.0
        self._settings_menu_reset_defaults = {}

    def _capture_settings_menu_reset_defaults(
        self,
        profile_values: dict[str, Any] | None = None,
        lighting_values: dict[str, Any] | None = None,
    ) -> None:
        """Capture per-environment menu defaults before user adjustments."""
        defaults: dict[str, Any] = {
            "room:seat_index": int(self._filament_view_pose_index),
            "room:exposure": float(self._filament_scene_exposure),
            "room:screen_reflection_enabled": bool(
                self._environment_screen_light_enabled
            ),
        }
        if self._filament_screen_initial is not None:
            defaults["screen:rotation"] = tuple(
                float(value) for value in self._filament_screen_initial[3]
            )
            defaults["screen:curve_half_angle"] = float(
                self._screen_initial_curve_half_angle
            )

        authored_glow = {**dict(profile_values or {}), **dict(lighting_values or {})}
        override_mode = os.environ.get("D2S_OPENXR_GLOW_MODE")
        defaults["glow:mode"] = self._normalize_filament_glow_mode(
            override_mode or authored_glow.get("glow_mode", "off")
        )
        try:
            veil_alpha = float(authored_glow.get("veil_alpha", 1.0))
        except (TypeError, ValueError):
            veil_alpha = 1.0
        defaults["glow:transparency"] = min(1.0, max(0.0, 1.0 - veil_alpha))
        self._settings_menu_reset_defaults = defaults

    def _reset_settings_menu_card(self, key: str) -> None:
        defaults = self._settings_menu_reset_defaults
        if key == "reset:screen_placement":
            initial = self._filament_screen_initial
            current = self._filament_screen
            if initial is not None and current is not None:
                self._filament_screen = (
                    initial[0], initial[1], initial[2], current[3]
                )
                self._persist_screen_state(force=True)
                self._refresh_settings_menu_values()
        elif key == "reset:screen_rotation":
            initial = self._filament_screen_initial
            current = self._filament_screen
            if initial is not None and current is not None:
                rotation = defaults.get("screen:rotation", initial[3])
                self._filament_screen = (
                    current[0], current[1], current[2], tuple(rotation)
                )
                self._persist_screen_state(force=True)
                self._refresh_settings_menu_values()
        elif key == "reset:screen_shape":
            half_angle = float(defaults.get(
                "screen:curve_half_angle", self._screen_initial_curve_half_angle
            ))
            self._screen_curve_half_angle = max(0.0, min(half_angle, math.pi / 2.0))
            self._screen_curved = (
                self._settings_menu_allow_curve
                and self._screen_curve_half_angle > 1e-6
            )
            if not self._screen_curved:
                self._screen_curve_half_angle = 0.0
            self._persist_screen_state(force=True)
            self._refresh_settings_menu_values()
        elif key == "reset:depth_stereo":
            settings = {"depth_strength": 0.25, "cross_eyed": False}
            self._settings_menu_values.update(settings)
            self._dispatch_controller_shortcut(
                "set_runtime_settings", settings=settings, persist=True
            )
        elif key == "reset:render_quality":
            settings = {
                name: value for name, value in PICTURE_DEFAULTS.items()
                if name.startswith("vulkan_projection_")
            }
            self._settings_menu_values.update(settings)
            self._dispatch_controller_shortcut(
                "set_runtime_settings", settings=settings, persist=True
            )
        elif key == "reset:color_adjustment":
            settings = {
                name: value for name, value in PICTURE_DEFAULTS.items()
                if name.startswith("color_")
            }
            self._settings_menu_values.update(settings)
            self._dispatch_controller_shortcut(
                "set_runtime_settings", settings=settings, persist=True
            )
        elif key == "reset:glow_modes":
            mode = self._normalize_filament_glow_mode(
                defaults.get("glow:mode", self._filament_glow_mode)
            )
            self._set_filament_glow_mode(mode, persist=True)
            self._settings_menu_values["glow:mode"] = mode
        elif key == "reset:glow_transparency":
            transparency = min(1.0, max(0.0, float(defaults.get(
                "glow:transparency", 1.0 - self._veil_alpha
            ))))
            self._veil_alpha = 1.0 - transparency
            self._settings_menu_values["glow:transparency"] = transparency
            self._persist_filament_glow_transparency()
        elif key == "reset:room_seats":
            index = int(defaults.get("room:seat_index", 0))
            if self._filament_view_poses:
                self._apply_settings_menu_seat(index)
            else:
                previous_head_transform = (
                    None if self._profile_head_transform is None
                    else np.asarray(
                        self._profile_head_transform, dtype=np.float64
                    ).copy()
                )
                if self._profile_head_transform is not None:
                    self._profile_head_transform[1, 3] -= float(
                        self._room_seat_height_offset
                    )
                    self._move_settings_menu_with_profile_head(
                        previous_head_transform
                    )
                self._room_seat_height_offset = 0.0
                self._settings_menu_values["room:seat_index"] = index
                self._settings_menu_values["room:seat_height"] = 0.0
        elif key == "reset:room_scene":
            self._filament_scene_exposure = float(defaults.get(
                "room:exposure", self._filament_scene_exposure
            ))
            self._environment_screen_light_enabled = bool(defaults.get(
                "room:screen_reflection_enabled",
                self._environment_screen_light_enabled,
            ))
            self._settings_menu_values["room:exposure"] = (
                self._filament_scene_exposure
            )
            self._settings_menu_values["room:screen_reflection_enabled"] = (
                self._environment_screen_light_enabled
            )
            self._apply_filament_scene_exposure_to_bridge()
            if not self._environment_screen_light_enabled and self.filament_bridge is not None:
                self._update_environment_screen_lights(None, self.filament_bridge)
        else:
            return
        if key in {"reset:room_seats", "reset:room_scene"}:
            self._queue_openxr_setting_persistence(
                "room:reset", None
            )
        self._flush_openxr_settings_and_screen_state()
        self._settings_menu.mark_dirty()

    def _hot_switch_environment(self, model: str) -> bool:
        try:
            glb_path, profile_path, panorama_path = (
                self._resolve_environment_selection(model)
            )
            glb_data = glb_path.read_bytes() if glb_path is not None else None
        except Exception as exc:
            self._preset_name_overlay = f"Room switch failed: {exc}"
            self._preset_osd_show_t = time.perf_counter()
            print(f"[OpenXRViewer] Environment hot switch rejected: {exc}", flush=True)
            return False

        old_config = self.config
        old_paths = (
            old_config.filament_glb_path,
            old_config.filament_profile_path,
            old_config.filament_panorama_path,
        )
        old_glb_data = None
        if old_paths[0]:
            try:
                old_glb_data = Path(old_paths[0]).read_bytes()
            except OSError:
                pass
        previous_head_transform = (
            None if self._profile_head_transform is None
            else np.asarray(self._profile_head_transform, dtype=np.float64).copy()
        )
        try:
            bridge = self.filament_bridge
            if bridge is not None:
                # Drain Filament's render thread before touching any Vulkan
                # projection pipelines.  vkDeviceWaitIdle alone cannot stop
                # Filament from submitting another command after it returns.
                bridge.wait_for_idle()
            if self.vulkan is not None:
                self.vulkan.wait_idle()
            # A custom/legacy presenter may still hold a pass created without
            # panorama support. Upgrade it at this frame boundary, never from
            # the first HDR render call.
            self._ensure_vulkan_projection_screen_pass(
                enable_panorama=(
                    bool(panorama_path)
                    and (
                        self._is_rocm_backend()
                        or not self._openxr_equirect_supported
                    )
                )
            )
            if bridge is not None:
                if glb_data is None:
                    bridge.unload_glb()
                else:
                    bridge.load_glb(glb_data)
            self._release_panorama_sources()
            self.config = replace(
                self.config,
                filament_glb_path=(str(glb_path) if glb_path is not None else None),
                filament_profile_path=str(profile_path),
                filament_panorama_path=(
                    str(panorama_path) if panorama_path is not None else None
                ),
            )
            self._reset_environment_profile_state()
            self._load_filament_profile()
            self._shortcut_saved_skybox_brightness = (
                self._filament_skybox_brightness
            )
            self._filament_glow_environment_enabled = bool(
                glb_path is None and panorama_path is None
            )
            if bridge is None and glb_path is not None:
                self._initialize_filament_bridges()
                bridge = self.filament_bridge
                if bridge is None:
                    raise RuntimeError(
                        "Filament Bridge is unavailable for the selected GLB room"
                    )
            if bridge is not None:
                self._apply_filament_scene_exposure_to_bridge(bridge)
                bridge.set_skybox_brightness(self._filament_skybox_brightness)
                self._apply_filament_bridge_lighting(bridge)
            self._move_settings_menu_with_profile_head(previous_head_transform)
            self._profile_space_applied = False
            self._profile_space_calibration_pass = 0
            self._profile_space_preserve_anchor = bool(
                self._profile_reference_head_anchor is not None
            )
            self._profile_reference_space_change_ignored_logged = False
            self._profile_alignment_logged = False
            selected = profile_path.parent.name
            self._settings_menu_values["room:model"] = selected
            self._refresh_settings_menu_values()
            self._dispatch_controller_shortcut(
                "select_environment_model", model=selected
            )
            self._preset_name_overlay = f"Room: {selected}"
            self._preset_osd_show_t = time.perf_counter()
            self._settings_menu.mark_dirty()
            print(
                f"[OpenXRViewer] Environment hot switch complete: model={selected}",
                flush=True,
            )
            return True
        except Exception as exc:
            print(
                f"[OpenXRViewer] Environment hot switch failed: "
                f"{type(exc).__name__}: {exc}; restoring previous environment",
                flush=True,
            )
            self.config = old_config
            try:
                if self.filament_bridge is not None:
                    self.filament_bridge.wait_for_idle()
                    if old_glb_data is None:
                        self.filament_bridge.unload_glb()
                    else:
                        self.filament_bridge.load_glb(old_glb_data)
                self._release_panorama_sources()
                self._reset_environment_profile_state()
                self._load_filament_profile()
                self._apply_filament_bridge_lighting()
            except Exception as rollback_exc:
                print(
                    "[OpenXRViewer] Environment rollback failed: "
                    f"{type(rollback_exc).__name__}: {rollback_exc}",
                    flush=True,
                )
            self._preset_name_overlay = f"Room switch failed: {type(exc).__name__}"
            self._preset_osd_show_t = time.perf_counter()
            self._settings_menu.mark_dirty()
            return False

    def _cycle_room_environment(self) -> None:
        models = tuple(
            str(key) for key, _label in self._settings_menu.room_models
        )
        if not models:
            return
        current = str(
            self._settings_menu_values.get("room:model")
            or (
                Path(self.config.filament_profile_path).parent.name
                if self.config.filament_profile_path else "Default"
            )
        )
        current_index = next(
            (index for index, model in enumerate(models)
             if model.casefold() == current.casefold()),
            -1,
        )
        next_model = models[(current_index + 1) % len(models)]
        self._hot_switch_environment(next_model)

    def _move_settings_menu_with_profile_head(
        self, previous_head_transform: np.ndarray | None
    ) -> None:
        if (
            previous_head_transform is None
            or self._profile_head_transform is None
        ):
            return
        menu_matrix = self._settings_menu_matrix()
        if menu_matrix is None:
            return
        seat_delta = (
            np.asarray(self._profile_head_transform, dtype=np.float64)
            @ np.linalg.inv(np.asarray(previous_head_transform, dtype=np.float64))
        )
        self._set_settings_menu_matrix(seat_delta @ menu_matrix)

    def _reset_settings_menu_grab(self) -> None:
        self._settings_menu_grab_hand = None
        self._settings_menu_grab_relative = None
        self._settings_menu_grab_filtered_pose = None
        self._settings_menu_grab_local_uv = None
        self._settings_menu_grab_anchor_w = None
        self._settings_menu_grab_with_trigger = False
        self._settings_menu_cursor_hits = (None, None)

    def _settings_menu_point_world(
        self, local_uv: tuple[float, float] | None
    ) -> np.ndarray | None:
        if local_uv is None:
            return None
        menu_matrix = self._settings_menu_matrix()
        if menu_matrix is None:
            return None
        u, v = (float(value) for value in local_uv)
        local_point = np.asarray(
            ((u - 0.5) * SETTINGS_MENU_WORLD_SIZE[0],
             (0.5 - v) * SETTINGS_MENU_WORLD_SIZE[1], 0.0),
            dtype=np.float64,
        )
        return menu_matrix[:3, 3] + menu_matrix[:3, :3] @ local_point

    def _handle_settings_menu_grip_drag(
        self, inputs, hits: tuple[tuple[float, float] | None, ...]
    ) -> None:
        grip_matrices = (self._grip_mat_l, self._grip_mat_r)
        active_hand = self._settings_menu_grab_hand
        if active_hand is not None and grip_matrices[active_hand] is None:
            self._reset_settings_menu_grab()
        for hand in (0, 1):
            pressed = float(inputs[hand].get("grip", 0.0) or 0.0) > 0.5
            new_grip = pressed and not self._settings_menu_grip_down[hand]
            self._settings_menu_grip_down[hand] = pressed
            trigger = float(inputs[hand].get("trigger", 0.0) or 0.0)
            if self._settings_menu_grab_hand == hand:
                held = (
                    trigger > SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD
                    if self._settings_menu_grab_with_trigger else pressed
                )
                if not held:
                    self._reset_settings_menu_grab()
                continue
            hit = hits[hand]
            if self._settings_menu_grab_hand is not None or hit is None or grip_matrices[hand] is None:
                continue
            new_trigger = (
                hit[1] > 1.0 and trigger >= SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD
                and not self._settings_menu_trigger_down[hand] and self._settings_menu.active_hand is None
            )
            if not new_grip and not new_trigger:
                continue
            menu_matrix = self._settings_menu_matrix()
            if menu_matrix is not None:
                grip = np.asarray(grip_matrices[hand], dtype=np.float64)
                self._settings_menu_grab_hand = hand
                self._settings_menu_grab_with_trigger = new_trigger and not new_grip
                self._settings_menu_grab_local_uv = (float(hit[0]), float(hit[1]))
                self._settings_menu_grab_filtered_pose = grip.copy()
                self._settings_menu_grab_relative = np.linalg.inv(grip) @ menu_matrix
        hand = self._settings_menu_grab_hand
        if (
            hand is not None
            and self._settings_menu_grab_relative is not None
            and grip_matrices[hand] is not None
        ):
            raw_grip = np.asarray(grip_matrices[hand], dtype=np.float64)
            filtered = self._settings_menu_grab_filtered_pose
            if filtered is None:
                filtered = raw_grip.copy()
            dt = max(0.001, min(0.1, float(self._last_frame_dt)))

            position_delta = raw_grip[:3, 3] - filtered[:3, 3]
            position_error = float(np.linalg.norm(position_delta))
            position_follow = min(1.0, 0.3 + position_error / 0.04)
            position_alpha = 1.0 - (1.0 - position_follow) ** (dt * 90.0)
            filtered[:3, 3] += position_delta * position_alpha

            previous_quaternion = self._mat3_to_quat(filtered[:3, :3])
            target_quaternion = self._mat3_to_quat(raw_grip[:3, :3])
            dot = min(abs(float(np.dot(previous_quaternion, target_quaternion))), 1.0)
            angle_error = 2.0 * math.acos(dot) if dot < 1.0 else 0.0
            if angle_error >= self._ray_deadzone_rad:
                rotation_follow = min(1.0, 0.3 + angle_error / 0.04)
                rotation_alpha = 1.0 - (1.0 - rotation_follow) ** (dt * 90.0)
                filtered_quaternion = self._slerp_quat(
                    previous_quaternion, target_quaternion, rotation_alpha
                )
                filtered[:3, :3] = self._quat_to_mat3(filtered_quaternion)

            self._settings_menu_grab_filtered_pose = filtered
            target = filtered @ self._settings_menu_grab_relative
            self._set_settings_menu_matrix(target)
            self._settings_menu_grab_anchor_w = self._settings_menu_point_world(
                self._settings_menu_grab_local_uv
            )

    def _environment_menu_room_models(
        self, locale: str
    ) -> tuple[tuple[str, str], ...]:
        now = time.monotonic()
        if self._environment_menu_cache_enabled and self._environment_menu_cache:
            expires_at, cached_locale, models = self._environment_menu_cache
            if now < expires_at and cached_locale == locale:
                return models
        environment_keys = discover_environment_keys()
        display_names = load_environment_display_names(environment_keys)
        environments_root = Path(__file__).resolve().parent / "environments"
        room_keys = []
        for key in environment_keys:
            try:
                profile = json.loads(
                    (environments_root / key / "profile.json").read_text(
                        encoding="utf-8-sig"
                    )
                )
            except (OSError, ValueError):
                continue
            background = profile.get("background") if isinstance(profile, dict) else None
            has_panorama = (
                isinstance(background, dict)
                and background.get("image") not in (None, "", False)
                and str(profile.get("environment_type", "")).strip().lower()
                == "panorama"
            )
            if isinstance(profile, dict) and (
                key.lower() == "default"
                or profile.get("glb") not in (None, "", False)
                or has_panorama
            ):
                room_keys.append(key)
        models = tuple(
            (key, environment_display_label(key, locale, display_names))
            for key in room_keys
        )
        if self._environment_menu_cache_enabled:
            self._environment_menu_cache = (
                now + 10.0,
                str(locale),
                models,
            )
        return models

    def _refresh_settings_menu_values(self) -> None:
        snapshot = None
        callback = self._on_controller_shortcut
        owner = getattr(callback, "__self__", None)
        context = getattr(owner, "context", None)
        state = getattr(context, "openxr_state", None)
        snapshot = getattr(state, "runtime_settings_snapshot", None)
        defaults = {
            "color_brightness": 1.0, "color_contrast": 1.0,
            "color_saturation": 1.0, "color_gamma": 1.0,
            "color_temperature": 0.0, "color_tint": 0.0,
            "vulkan_projection_min_lod": 0.0,
            "vulkan_projection_max_lod": 0.35,
            "vulkan_projection_mip_lod_bias": -0.35,
            "vulkan_projection_rcas_sharpness": 0.5,
        }
        for key, default in defaults.items():
            value = getattr(snapshot, key, None) if snapshot is not None else None
            if value is not None:
                self._settings_menu_values[key] = float(value)
            else:
                self._settings_menu_values.setdefault(key, default)
        self._settings_menu_values.setdefault(
            "openxr_render_scale", self._openxr_render_scale
        )
        self._settings_menu_values["openxr_render_auto"] = bool(
            self._openxr_render_scale_auto
        )
        depth_value = getattr(snapshot, "depth_strength", None) if snapshot is not None else None
        if depth_value is not None:
            self._settings_menu_values["depth_strength"] = float(depth_value)
        else:
            self._settings_menu_values.setdefault("depth_strength", 0.25)
        cross_eyed = getattr(snapshot, "cross_eyed", None) if snapshot is not None else None
        if cross_eyed is not None:
            self._settings_menu_values["cross_eyed"] = bool(cross_eyed)
        else:
            self._settings_menu_values.setdefault("cross_eyed", False)
        locale = self._overlay_language()
        self._settings_menu.room_models = self._environment_menu_room_models(locale)
        selected_room = (
            Path(self.config.filament_profile_path).parent.name
            if self.config.filament_profile_path else "Default"
        )
        # The Room tab is the environment selector, therefore it must remain
        # visible while Default is active so users can choose the first room.
        self._settings_menu.room_tab_visible = True
        self._settings_menu_values["room:model"] = (
            selected_room
        )
        self._settings_menu_values["room:seat_index"] = int(
            self._filament_view_pose_index
        )
        self._settings_menu_values["room:seat_height"] = float(
            self._room_seat_height_offset
        )
        self._settings_menu_values["room:exposure"] = float(
            self._filament_scene_exposure
        )
        self._settings_menu_values["room:screen_reflection_enabled"] = bool(
            self._environment_screen_light_enabled
        )
        self._settings_menu_values["glow:transparency"] = min(
            1.0, max(0.0, 1.0 - float(self._veil_alpha))
        )
        if self._filament_screen is not None and self._filament_screen_initial is not None:
            self._settings_menu_values["screen:width"] = (
                float(self._filament_screen[1])
                / max(float(self._filament_screen_initial[1]), 1e-6)
            )
            self._settings_menu_values["screen:height"] = (
                float(self._filament_screen[0][1])
                - float(self._filament_screen_initial[0][1])
            )
            head = np.asarray(
                self._head_position_w if self._head_position_w is not None
                else (0.0, 0.0, 0.0),
                dtype=np.float64,
            )
            initial_position = np.asarray(self._filament_screen_initial[0], dtype=np.float64)
            current_position = np.asarray(self._filament_screen[0], dtype=np.float64)
            self._settings_menu_values["screen:distance"] = float(
                np.linalg.norm(current_position - head)
                / max(float(np.linalg.norm(initial_position - head)), 1e-6)
            )
        self._settings_menu_values["screen:curve"] = bool(self._screen_curved)
        self._settings_menu_values["screen:curve_half_angle"] = float(
            self._screen_curve_half_angle
        )
        self._settings_menu_values["screen:section"] = str(
            self._settings_menu.screen_section
        )
        self._settings_menu_values["screen:toggle_passthrough"] = bool(
            self._passthrough_backdrop
        )
        self._refresh_crop_menu_values()
        self._settings_menu_values["screen_allow_curve"] = bool(self._settings_menu_allow_curve)
        show_glow = bool(self._filament_glow_environment_enabled)
        self._settings_menu_values["show_glow_tab"] = show_glow
        self._settings_menu_values["glow:edge_softening"] = self._screen_edge_softening
        self._settings_menu_values["glow:mode"] = self._normalize_filament_glow_mode(
            self._filament_glow_mode
        )
        if self._settings_menu.tab == "glow" and not show_glow:
            self._settings_menu.set_tab("picture")

    def _read_openxr_media_state(self, state_path: str, session_id: str) -> dict[str, Any]:
        try:
            with open(state_path, "r", encoding="utf-8") as stream:
                candidate = json.load(stream)
        except (OSError, UnicodeError, ValueError):
            return {}
        if isinstance(candidate, dict) and candidate.get("session") == session_id:
            return candidate
        return {}

    def _media_state_worker(self) -> None:
        while not self._media_state_stop.is_set():
            with self._media_state_lock:
                source = self._media_state_source
            state_path, session_id = source
            state = (
                self._read_openxr_media_state(state_path, session_id)
                if state_path and session_id
                else {}
            )
            with self._media_state_lock:
                self._media_state_cached = (source, dict(state))
            self._media_state_wakeup.wait(
                _OPENXR_MEDIA_STATE_POLL_INTERVAL_SECONDS
            )
            self._media_state_wakeup.clear()

    def _start_media_state_worker(self) -> None:
        thread = self._media_state_thread
        if thread is not None and thread.is_alive():
            return
        self._media_state_stop.clear()
        self._media_state_thread = threading.Thread(
            target=self._media_state_worker,
            name="media-state",
            daemon=True,
        )
        self._media_state_thread.start()

    def _refresh_openxr_media_state(self, *, force: bool = False) -> None:
        now = time.monotonic()
        last_poll = float(getattr(self, "_settings_menu_last_media_poll", 0.0))
        if not force and now - last_poll < _OPENXR_MEDIA_STATE_POLL_INTERVAL_SECONDS:
            return
        self._settings_menu_last_media_poll = now

        callback = self._on_controller_shortcut
        owner = getattr(callback, "__self__", None)
        context = getattr(owner, "context", None)
        capture_config = getattr(context, "capture_config", None)
        state_path = str(
            getattr(capture_config, "media_state_path", "") or ""
        ).strip()
        session_id = str(
            getattr(capture_config, "media_session_id", "") or ""
        ).strip()
        if not state_path or not session_id:
            return
        source = (state_path, session_id)
        if self._media_state_async:
            with self._media_state_lock:
                source_changed = self._media_state_source != source
                self._media_state_source = source
                if source_changed:
                    self._media_state_cached = (source, {})
                cached_source, state = self._media_state_cached
            self._start_media_state_worker()
            if force:
                # Menu-open is an explicit user action, not the per-frame hot
                # path; one synchronous refresh avoids showing stale controls.
                state = self._read_openxr_media_state(state_path, session_id)
                with self._media_state_lock:
                    self._media_state_cached = (source, dict(state))
            else:
                if source_changed:
                    self._media_state_wakeup.set()
                state = dict(state) if cached_source == source else {}
        else:
            state = self._read_openxr_media_state(state_path, session_id)

        mode = str(state.get("mode", "")).strip().title()
        media_path = str(state.get("path", "") or "").strip()
        error = str(state.get("error", "") or "").strip()
        audio_error = str(state.get("audio_error", "") or "").strip()
        ready = bool(state.get("ready", not error))
        video = mode == "Video" and bool(media_path) and ready
        image = mode == "Image" and bool(media_path) and ready
        browser = mode == "Browser" and ready and bool(state.get("browser_visible"))
        available = video or image or browser

        def finite_number(name: str, default: float) -> float:
            try:
                value = float(state.get(name, default))
            except (TypeError, ValueError):
                return default
            return value if math.isfinite(value) else default

        duration = max(0.0, finite_number("duration", 0.0)) if video else 0.0
        position = max(0.0, finite_number("position", 0.0)) if video else 0.0
        if duration > 0.0:
            position = min(duration, position)
        volume = max(0.0, min(1.0, finite_number("volume", 1.0)))
        playing = video and bool(state.get("playing", False))
        muted = bool(state.get("muted", False))
        audio_enabled = video and bool(state.get("audio_enabled", False))
        hdr = bool(state.get("hdr", False))
        locale = self._overlay_language()
        def translate(message: str) -> str:
            return gettext_for(locale, message)
        if error:
            status = f"{translate('Media error')}: {error}"
        elif not available:
            status = translate("No media loaded")
        else:
            state_label = (
                translate("Playing") if playing else translate("Paused")
            ) if video else translate("Image") if image else translate("Browser")
            status_parts = [Path(media_path).name or media_path, state_label]
            if video:
                status_parts.append("HDR" if hdr else "SDR")
                if not audio_enabled:
                    status_parts.append(translate("Audio unavailable"))
                elif audio_error:
                    status_parts.append(audio_error)
            status = " · ".join(status_parts)

        updates = {
            "media_available": available,
            "media_mode": mode if available else "",
            "media_status": status,
            "media_position": position,
            "media_seek": position,
            "media_duration": duration,
            "media_playing": playing,
            "media_volume": volume,
            "media_muted": muted,
            "media_audio_enabled": audio_enabled,
            "media_hdr": hdr,
            "media_error": error,
        }
        changed = any(
            self._settings_menu_values.get(key) != value
            for key, value in updates.items()
        )
        self._settings_menu_values.update(updates)
        if state != self._media_overlay_state:
            had_state = bool(self._media_overlay_state)
            was_browser_visible = bool(
                self._media_overlay_state.get("browser_visible")
            )
            self._media_overlay_state = dict(state)
            if (
                not had_state
                or (
                    bool(state.get("browser_visible"))
                    and not was_browser_visible
                )
            ):
                self._media_overlay_last_activity = now
        if changed:
            self._settings_menu.mark_dirty()

    def _ensure_desktop_settings_window(self) -> None:
        previous = self._desktop_settings_window
        if previous is not None:
            if getattr(previous, "is_running", True):
                return
            self._retire_desktop_settings_window()
        from .desktop_settings_menu import (
            DesktopOpenXrSettingsWindow,
            desktop_settings_menu_enabled,
        )

        if not desktop_settings_menu_enabled():
            return
        window = DesktopOpenXrSettingsWindow(
            monitor_rect=self._target_monitor_rect()
        )
        window.start()
        if not window.is_running:
            return
        self._desktop_settings_window = window
        _set_alt_long_press_callback(self._desktop_settings_alt_long_press)
        print(
            "[OpenXRViewer] Desktop settings mirror enabled "
            "(gear icon at 60,48)",
            flush=True,
        )
        self._publish_desktop_settings_snapshot(force=True)

    def _retire_desktop_settings_window(self) -> None:
        window = self._desktop_settings_window
        self._desktop_settings_window = None
        if window is not None:
            threading.Thread(target=window.stop, name="xr-settings-cleanup", daemon=True).start()

    def _desktop_settings_alt_long_press(self) -> None:
        window = self._desktop_settings_window
        if window is not None:
            window.toggle_icon_visibility()

    def _parse_openxr_controls_request(
        self, text: str
    ) -> tuple[int, bool] | None:
        request = str(text or "").split()
        if len(request) not in (2, 3):
            return None
        try:
            requested_pid = int(request[0])
            if len(request) == 3:
                revision = int(request[1])
                visible_value = int(request[2])
            else:
                revision = time.monotonic_ns()
                visible_value = int(request[1])
        except ValueError:
            return None
        if requested_pid != os.getpid() or visible_value not in (0, 1):
            return None
        return revision, bool(visible_value)

    def _openxr_controls_worker(self) -> None:
        while not self._openxr_controls_stop.is_set():
            request_path = str(
                os.environ.get("D2S_OPENXR_CONTROLS_REQUEST_FILE", "") or ""
            ).strip()
            if not request_path:
                self._openxr_controls_stop.wait(0.1)
                continue
            request_file = Path(request_path)
            claimed_path = request_file.with_name(
                f"{request_file.name}.{os.getpid()}.{time.monotonic_ns()}.processing"
            )
            try:
                os.replace(request_file, claimed_path)
            except OSError:
                self._openxr_controls_stop.wait(0.1)
                continue
            try:
                text = claimed_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                text = ""
            finally:
                try:
                    claimed_path.unlink()
                except OSError:
                    pass
            parsed = self._parse_openxr_controls_request(text)
            if parsed is not None:
                with self._openxr_controls_lock:
                    self._openxr_controls_commands.append(parsed)
            self._openxr_controls_stop.wait(0.1)

    def _start_openxr_controls_worker(self) -> None:
        thread = self._openxr_controls_thread
        if thread is not None and thread.is_alive():
            return
        self._openxr_controls_stop.clear()
        self._openxr_controls_thread = threading.Thread(
            target=self._openxr_controls_worker,
            name="openxr-controls",
            daemon=True,
        )
        self._openxr_controls_thread.start()

    def _apply_openxr_controls_request(self, revision: int, visible: bool) -> None:
        last_revision = int(getattr(self, "_openxr_controls_request_revision", 0))
        if revision <= last_revision:
            return
        self._openxr_controls_request_revision = revision
        self._send_openxr_controls_request(revision, visible, attempt=0)

    def _send_openxr_controls_request(self, revision: int, visible: bool, *, attempt: int) -> None:
        if visible:
            self._ensure_desktop_settings_window()
            self._publish_desktop_settings_snapshot(force=True)
        window = self._desktop_settings_window
        queued = window is not None and window.set_panel_visible(visible, revision=revision)
        self._openxr_controls_pending = (
            revision, visible, time.monotonic() + (8.0 if queued else 0.0), attempt,
        )

    def _service_openxr_controls_open(self) -> None:
        pending = self._openxr_controls_pending
        if pending is None:
            return
        revision, visible, deadline, attempt = pending
        window = self._desktop_settings_window
        if window is not None and getattr(window, "is_running", True) and time.monotonic() < deadline:
            return
        self._openxr_controls_pending = None
        if visible and attempt == 0:
            self._retire_desktop_settings_window()
            self._send_openxr_controls_request(revision, visible, attempt=1)
        else:
            print(
                f"[D2S_OPENXR_CONTROLS] status=failed revision={revision} reason=window_unavailable_or_timeout",
                flush=True,
            )

    def _pump_main_gui_openxr_controls_request(self) -> None:
        self._service_openxr_controls_open()
        if self._openxr_controls_async:
            self._start_openxr_controls_worker()
            with self._openxr_controls_lock:
                commands = tuple(self._openxr_controls_commands)
                self._openxr_controls_commands.clear()
            for revision, visible in commands:
                self._apply_openxr_controls_request(revision, visible)
            return
        request_path = str(
            os.environ.get("D2S_OPENXR_CONTROLS_REQUEST_FILE", "") or ""
        ).strip()
        if not request_path:
            return
        now = time.monotonic()
        if now < float(getattr(self, "_openxr_controls_request_poll_at", 0.0)):
            return
        self._openxr_controls_request_poll_at = now + 0.1
        request_file = Path(request_path)
        claimed_path = request_file.with_name(
            f"{request_file.name}.{os.getpid()}.{time.monotonic_ns()}.processing"
        )
        try:
            os.replace(request_file, claimed_path)
        except OSError:
            return
        try:
            text = claimed_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            text = ""
        finally:
            try:
                claimed_path.unlink()
            except OSError:
                pass
        parsed = self._parse_openxr_controls_request(text)
        if parsed is not None:
            self._apply_openxr_controls_request(*parsed)

    def _desktop_settings_snapshot(self) -> dict[str, Any]:
        self._refresh_settings_menu_values()
        layout = self._settings_menu.layout(
            allow_curve=self._settings_menu_allow_curve,
            show_glow=self._filament_glow_environment_enabled,
            lang=self._overlay_language(),
            values=self._settings_menu_values,
        )
        return {
            "tab": str(self._settings_menu.tab),
            "lang": self._overlay_language(),
            "input_monitor_rect": self._target_monitor_rect(),
            "controls": layout.controls,
            "groups": layout.groups,
            "values": dict(self._settings_menu_values),
        }

    def _publish_desktop_settings_snapshot(self, *, force: bool = False) -> None:
        window = self._desktop_settings_window
        if window is None:
            return
        now = time.monotonic()
        if not force and now - self._desktop_settings_last_publish < 0.5:
            return
        self._desktop_settings_last_publish = now
        try:
            window.publish_snapshot(self._desktop_settings_snapshot())
        except Exception:
            pass

    def _pump_desktop_settings_actions(self) -> None:
        window = self._desktop_settings_window
        if window is None:
            return
        pending_actions: list[tuple[str, float | None, bool]] = []
        flush_after_actions = False
        while True:
            try:
                action = window.actions.get_nowait()
            except Exception:
                break
            try:
                key, value = action[:2]
            except (TypeError, ValueError):
                continue
            if key == "__close__":
                window.stop()
                self._desktop_settings_window = None
                return
            if key == "__controls_visibility__":
                pending = self._openxr_controls_pending
                if pending is not None and isinstance(value, int) and value >= pending[0]:
                    self._openxr_controls_pending = None
                continue
            if key == "__settings_menu_closed__":
                flush_after_actions = True
                continue
            persist = bool(action[2]) if len(action) >= 3 else True
            pending_actions.append((str(key), value, persist))
        force_publish = False
        for key, value, persist in _coalesce_desktop_settings_actions(pending_actions):
            try:
                self._apply_desktop_settings_action(key, value, persist=persist)
            except Exception as exc:
                print(
                    "[OpenXRViewer] Desktop settings action failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            force_publish = force_publish or persist
        if flush_after_actions:
            self._flush_openxr_settings_and_screen_state()
        if pending_actions:
            self._publish_desktop_settings_snapshot(force=force_publish)

    def _queue_openxr_setting_persistence(
        self, key: str, value: Any, *, flush: bool = False
    ) -> None:
        if key in {"media_seek", "media_volume"} or key.startswith("media:"):
            return
        environment = str(
            self._filament_screen_state_environment or "Default"
        ).strip() or "Default"
        if key == "glow:transparency":
            self._pending_openxr_setting_persistence[("glow_transparency", environment)] = (
                min(1.0, max(0.0, float(value)))
            )
        elif key.startswith("room:"):
            self._pending_openxr_setting_persistence[("room", environment)] = {
                "seat_index": int(self._settings_menu_values.get(
                    "room:seat_index", self._filament_view_pose_index
                )),
                "seat_height": float(self._room_seat_height_offset),
                "exposure": float(self._filament_scene_exposure),
                "screen_reflection_enabled": bool(
                    self._environment_screen_light_enabled
                ),
            }
        elif key == "openxr_render_scale":
            self._pending_openxr_setting_persistence[("render_scale", "")] = float(value)
        else:
            self._pending_openxr_setting_persistence[("runtime", key)] = value
        self._pending_openxr_settings_persist_at = (
            time.monotonic() + _OPENXR_SETTINGS_SAVE_DEBOUNCE_SECONDS
        )
        if flush:
            self._flush_openxr_setting_persistence()

    def _persist_openxr_settings_if_due(self) -> None:
        if (
            self._pending_openxr_setting_persistence
            and time.monotonic() >= self._pending_openxr_settings_persist_at
        ):
            self._flush_openxr_setting_persistence()

    def _flush_openxr_setting_persistence(self) -> None:
        pending = self._pending_openxr_setting_persistence
        if not pending:
            return
        self._pending_openxr_setting_persistence = {}
        self._pending_openxr_settings_persist_at = 0.0
        runtime_settings = {
            name: value
            for (kind, name), value in pending.items()
            if kind == "runtime"
        }
        if runtime_settings:
            self._dispatch_controller_shortcut(
                "set_runtime_settings", settings=runtime_settings, persist=True
            )
        for (kind, environment), value in pending.items():
            if kind == "glow_transparency":
                self._dispatch_controller_shortcut(
                    "persist_openxr_glow_transparency",
                    environment=environment,
                    transparency=value,
                )
            elif kind == "room":
                self._dispatch_controller_shortcut(
                    "persist_openxr_room_settings",
                    environment=environment,
                    state=value,
                )
            elif kind == "render_scale":
                self._dispatch_controller_shortcut(
                    "persist_openxr_render_scale", value=value
                )

    def _flush_openxr_settings_and_screen_state(self) -> None:
        self._flush_openxr_setting_persistence()
        self._persist_screen_state(force=True)

    def _apply_desktop_settings_action(
        self,
        key: str,
        value: float | None,
        *,
        persist: bool = True,
    ) -> None:
        if key == "glow:edge_softening" and isinstance(value, bool):
            # A Switch sends its actual state, not a blind toggle. A repeated
            # event or a queued event from the previous tab is harmless.
            self._set_screen_edge_softening(value)
            return
        if key == "screen:reset_to_front":
            self._recenter_filament_screen_to_head()
            return
        if key.startswith("tab:"):
            self._settings_menu.set_tab(key.split(":", 1)[1])
            return
        control = next(
            (
                item
                for item in self._settings_menu.controls(
                    allow_curve=self._settings_menu_allow_curve,
                    show_glow=self._filament_glow_environment_enabled,
                    lang=self._overlay_language(),
                )
                if item.key == key
            ),
            None,
        )
        if control is None:
            return
        if control.kind == "slider" and value is not None:
            fraction = (float(value) - float(control.minimum)) / max(
                float(control.maximum) - float(control.minimum), 1e-9
            )
            uv = (
                float(control.rect[0])
                + fraction * (float(control.rect[2]) - float(control.rect[0])),
                (float(control.rect[1]) + float(control.rect[3])) * 0.5,
            )
            self._apply_settings_menu_control(control, uv, persist=persist)
            return
        self._apply_settings_menu_control(control, None, persist=persist)

    def _settings_menu_ray_hit(self, hand: int) -> tuple[float, float] | None:
        if not self._settings_menu.visible or self._settings_menu_pose is None:
            return None
        origin, direction = self._controller_interaction_ray(hand)
        if origin is None or direction is None:
            return None
        position, quaternion = self._settings_menu_pose
        qx, qy, qz, qw = quaternion
        quaternion_value = type(
            "MenuQuaternion", (), {"x": qx, "y": qy, "z": qz, "w": qw}
        )()
        basis4 = _xr_quat_to_mat4(quaternion_value).astype(np.float64)
        normal = basis4[:3, 2]
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-6:
            return None
        distance = float(np.dot(normal, np.asarray(position) - origin) / denominator)
        if distance <= 0.0:
            return None
        world = np.asarray(origin) + np.asarray(direction) * distance
        local = basis4[:3, :3].T @ (world - np.asarray(position))
        u = float(local[0]) / SETTINGS_MENU_WORLD_SIZE[0] + 0.5
        v = 0.5 - float(local[1]) / SETTINGS_MENU_WORLD_SIZE[1]
        if (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0) or (
            not self._tool_quads_disabled() and window_move_handle_at(u, 1.0 - v, _MENU_HANDLE_MARGINS)
        ):
            return u, v
        return None

    def _media_overlay_matrix(self, *, browser: bool = False):
        _position, width, height, _rotation = self._filament_screen or (
            (0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
        )
        width = float(width)
        height = float(height)
        screen_pose = self._filament_screen_pose_mat4()
        if browser:
            max_w = max(0.01, width * MEDIA_BROWSER_XR_MAX_WIDTH_FRACTION)
            max_h = max(0.01, height * MEDIA_BROWSER_XR_MAX_HEIGHT_FRACTION)
            # Fit the browser texture inside the virtual screen instead of
            # independently stretching width and height. The same panel size
            # drives painting and ray hit-testing, so keeping one aspect ratio
            # also keeps the visible controls aligned with controller rays.
            if max_w / max_h > MEDIA_BROWSER_TEXTURE_ASPECT:
                panel_h = max_h
                panel_w = panel_h * MEDIA_BROWSER_TEXTURE_ASPECT
            else:
                panel_w = max_w
                panel_h = panel_w / MEDIA_BROWSER_TEXTURE_ASPECT
            local_y = 0.0
            local_z = 0.028
        else:
            panel_w = max(0.01, width * 0.88)
            panel_h = max(0.08, panel_w / _MEDIA_BAR_TEXTURE_ASPECT)
            local_y = -height * 0.5 + panel_h * 0.5 + max(0.02, height * 0.035)
            local_z = 0.024
        matrix = screen_pose.copy()
        matrix[:3, 3] += screen_pose[:3, :3] @ np.asarray(
            (0.0, local_y, local_z), dtype=np.float64
        )
        return matrix, (panel_w, panel_h)

    def _media_browser_font_scale(self) -> float:
        try:
            eye_width, eye_height = self._projection_eye_extents()[0]
        except (AttributeError, IndexError, TypeError, ValueError):
            return 1.0
        return media_browser_font_scale_for_eye(eye_width, eye_height)

    def _media_overlay_ray_hit(
        self, hand: int, *, browser: bool = False
    ) -> tuple[float, float] | None:
        matrix, size = self._media_overlay_matrix(browser=browser)
        origin, direction = self._controller_interaction_ray(hand)
        if origin is None or direction is None:
            return None
        normal = matrix[:3, 2]
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-6:
            return None
        distance = float(
            np.dot(normal, np.asarray(matrix[:3, 3]) - origin) / denominator
        )
        if distance <= 0.0:
            return None
        world = np.asarray(origin) + np.asarray(direction) * distance
        local = matrix[:3, :3].T @ (world - matrix[:3, 3])
        u = float(local[0]) / float(size[0]) + 0.5
        v = 0.5 - float(local[1]) / float(size[1])
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return u, v
        return None

    def _media_overlay_visible(self) -> bool:
        return bool(self._media_overlay_state)

    def _media_overlay_expanded(self) -> bool:
        state = self._media_overlay_state
        if not state:
            return False
        if bool(state.get("browser_visible")):
            return True
        return time.monotonic() - self._media_overlay_last_activity <= 3.0

    def _dispatch_media_overlay_hit(
        self, hit: str | None, value: Any = None
    ) -> None:
        if not hit:
            return
        if hit == "viewer_stop":
            self._request_runtime_stop()
            return
        if hit in {"browser_view_grid", "browser_view_list"}:
            self._media_overlay_view_mode = (
                "grid" if hit == "browser_view_grid" else "list"
            )
            browser_state = {
                **self._media_overlay_state,
                "browser_view_mode": self._media_overlay_view_mode,
            }
            if self._media_overlay_view_mode == "grid":
                self._media_overlay_scroll = (
                    self._media_overlay_scroll // 3
                ) * 3
            _step, _visible_count, max_offset = media_browser_scroll_metrics(
                browser_state
            )
            self._media_overlay_scroll = min(
                max_offset, max(0, self._media_overlay_scroll)
            )
            self._media_overlay_browser_key = None
            self._media_overlay_last_activity = time.monotonic()
            return
        state = self._media_overlay_state
        if hit == "wake":
            self._media_overlay_last_activity = time.monotonic()
            return
        if hit == "browser_scroll":
            try:
                offset = int(value)
            except (TypeError, ValueError):
                return
            browser_state = {
                **state,
                "browser_view_mode": getattr(self, "_media_overlay_view_mode", "grid"),
            }
            _step, _visible, maximum = media_browser_scroll_metrics(browser_state)
            self._media_overlay_scroll = max(0, min(maximum, offset))
            self._media_overlay_browser_key = None
            self._media_overlay_last_activity = time.monotonic()
            return
        if hit.startswith("seek:"):
            try:
                fraction = max(0.0, min(1.0, float(hit.split(":", 1)[1])))
            except (TypeError, ValueError):
                return
            duration = float(state.get("duration", 0.0) or 0.0)
            if duration > 0.0 and media_control_enabled("seek", state):
                self._dispatch_controller_shortcut(
                    "media_control",
                    media_action="seek",
                    value=fraction * duration,
                )
            return
        if hit.startswith("volume:"):
            try:
                volume = max(0.0, min(1.0, float(hit.split(":", 1)[1])))
            except (TypeError, ValueError):
                return
            if media_control_enabled("volume", state):
                self._dispatch_controller_shortcut(
                    "media_control", media_action="volume", value=volume
                )
            return
        if hit == "seek_relative:-10" or hit == "seek_relative:10":
            if media_control_enabled("seek_relative", state):
                self._dispatch_controller_shortcut(
                    "media_control",
                    media_action="seek_relative",
                    value=-10.0 if hit.endswith("-10") else 10.0,
                )
        elif hit == "browse":
            self._media_overlay_scroll = 0
            self._dispatch_controller_shortcut("media_control", media_action="browse")
        elif hit == "browse_disc":
            self._dispatch_controller_shortcut(
                "media_control", media_action="browse", value={"mode": "disc"}
            )
        elif hit.startswith("mount:"):
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse",
                value=hit.split(":", 1)[1],
            )
        elif hit == "mount" and value:
            self._dispatch_controller_shortcut("media_control", media_action="browse", value=str(value))
        elif hit == "browser_up":
            self._dispatch_controller_shortcut("media_control", media_action="browse_up")
        elif hit == "browser_refresh":
            self._dispatch_controller_shortcut(
                "media_control", media_action="browse_refresh"
            )
        elif hit == "browser_close":
            self._dispatch_controller_shortcut(
                "media_control", media_action="browse_close"
            )
        elif hit == "media_exit":
            self._media_overlay_scroll = 0
            self._media_overlay_scroll_drag_hand = None
            self._dispatch_controller_shortcut(
                "media_control", media_action="media_exit"
            )
        elif hit == "browse_open" and value:
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse_open",
                value={"path": str(value)},
            )
        elif hit.startswith("browse_open:"):
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse_open",
                value={"path": hit.split(":", 1)[1]},
            )
        elif hit == "recent_remove" and value:
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="recent_remove",
                value={"path": str(value)},
            )
        elif hit == "recent" and value:
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse_open",
                value={"path": str(value)},
            )
        elif hit in {"playlist_add", "playlist_remove"} and value:
            self._dispatch_controller_shortcut("media_control", media_action=hit, value={"path": str(value)})
        elif hit in {"playlist_move_up", "playlist_move_down"} and value:
            self._dispatch_controller_shortcut("media_control", media_action="playlist_move",
                value={"path": str(value), "offset": -1 if hit == "playlist_move_up" else 1})
        elif hit == "browser_sort":
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browser_sort",
                value={"descending": state.get("browser_sort_descending") is not True},
            )
        elif hit == "playlist_sort":
            self._dispatch_controller_shortcut("media_control", media_action="playlist_sort",
                value={"descending": state.get("playlist_sort_descending") is False})
        elif hit in {"playlist_page_previous", "playlist_page_next"}:
            self._dispatch_controller_shortcut("media_control", media_action="playlist_page",
                value=-4 if hit == "playlist_page_previous" else 4)
        elif hit == "playlist_previous":
            self._dispatch_controller_shortcut(
                "media_control", media_action="playlist_previous"
            )
        elif hit == "playlist_next":
            self._dispatch_controller_shortcut(
                "media_control", media_action="playlist_next"
            )
        elif hit == "playlist_clear":
            self._dispatch_controller_shortcut(
                "media_control", media_action="playlist_clear"
            )
        elif hit == "entry" and value:
            path = str(value)
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse_open",
                value={"path": path},
            )
        elif hit == "play" and media_control_enabled("play", state):
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="pause" if state.get("playing") else "play",
            )
        elif hit == "mute" and media_control_enabled("mute", state):
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="mute",
                value=not bool(state.get("muted", False)),
            )
        elif hit.startswith("entry:"):
            path = hit.split(":", 1)[1]
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="browse_open",
                value={"path": str(path)},
            )
        elif hit == "playlist_select" and value:
            self._dispatch_controller_shortcut(
                "media_control",
                media_action="playlist_select",
                value={"path": str(value)},
            )

    def _handle_media_overlay_input(self) -> bool:
        if self._settings_menu.visible or not self._media_overlay_state:
            return False
        state = self._media_overlay_state
        browser = bool(state.get("browser_visible"))
        browser_state = {
            **state,
            "browser_view_mode": getattr(self, "_media_overlay_view_mode", "grid"),
        }
        expanded = self._media_overlay_expanded()
        consumed = False
        hover_key: str | None = None
        for hand in (0, 1):
            hit = self._media_overlay_ray_hit(hand, browser=browser)
            action = None
            value = None
            if hit is not None:
                if browser:
                    browser_hit = media_browser_hit(
                        hit[0],
                        hit[1],
                        browser_state,
                        scroll_offset=self._media_overlay_scroll,
                    )
                    self._settings_menu.hover_key = None
                    if browser_hit is not None:
                        action, value = browser_hit
                        if hover_key is None:
                            hover_key = (
                                f"{action}:{value}" if value is not None else action
                            )
                else:
                    action = media_bar_hit(
                        hit[0],
                        hit[1],
                        state,
                        collapsed=not expanded,
                    )
                    if action is not None and hover_key is None:
                        hover_key = action
                if action is not None or hover_key is not None:
                    self._media_overlay_last_activity = time.monotonic()
            trigger = float(self._controller_input(hand).get("trigger", 0.0) or 0.0)
            if not self._media_overlay_trigger_down[hand] and trigger >= 0.7:
                self._media_overlay_trigger_down[hand] = True
                if action in {"entry", "playlist_select"}:
                    self._media_overlay_pending_selection = (hand, action, value)
                    consumed = True
                elif action is not None:
                    if action == "browser_scroll":
                        self._media_overlay_scroll_drag_hand = hand
                    self._dispatch_media_overlay_hit(action, value)
                    consumed = True
            elif self._media_overlay_trigger_down[hand] and trigger <= 0.3:
                self._media_overlay_trigger_down[hand] = False
                if self._media_overlay_scroll_drag_hand == hand:
                    self._media_overlay_scroll_drag_hand = None
                pending = self._media_overlay_pending_selection
                if pending is not None and pending[0] == hand:
                    _pending_hand, pending_action, pending_value = pending
                    self._media_overlay_pending_selection = None
                    # Lock selection to the row hit on trigger-down. XR ray
                    # smoothing can move a few pixels before the release frame;
                    # cancelling the whole click made file rows feel inert.
                    if pending_action == "entry" and isinstance(pending_value, str):
                        selected_state = self._media_overlay_state or state
                        self._media_overlay_state = {
                            **selected_state,
                            "browser_selection": pending_value,
                            "browser_revision": int(
                                selected_state.get("browser_revision", 0) or 0
                            ) + 1,
                        }
                        self._media_overlay_browser_key = None
                    self._dispatch_media_overlay_hit(
                        pending_action, pending_value
                    )
                    consumed = True
            elif (
                self._media_overlay_trigger_down[hand]
                and self._media_overlay_scroll_drag_hand == hand
                and browser
                and hit is not None
            ):
                scroll_offset = media_browser_scrollbar_offset(
                    browser_state,
                    hit[1] * MEDIA_BROWSER_LAYOUT_SIZE[1],
                )
                self._dispatch_media_overlay_hit("browser_scroll", scroll_offset)
                consumed = True
            vertical = float(
                self._controller_input(hand).get("joystick_y", 0.0) or 0.0
            )
            if browser and expanded and hit is not None and abs(vertical) > 0.5:
                now = time.monotonic()
                if now >= self._media_overlay_scroll_next_at:
                    step, _visible_count, max_offset = media_browser_scroll_metrics(
                        browser_state
                    )
                    self._media_overlay_scroll = max(
                        0,
                        min(
                            max_offset,
                            self._media_overlay_scroll
                            + (step if vertical > 0 else -step),
                        ),
                    )
                    delay = 0.35 if self._media_overlay_scroll_next_at <= 0.0 else 0.08
                    self._media_overlay_scroll_next_at = now + delay
            elif abs(vertical) <= 0.5:
                self._media_overlay_scroll_next_at = 0.0
        self._media_overlay_hover = hover_key
        return consumed

    def _laser_beam_texture(self):
        phase = int(((self._frame_now * 0.4) % 1.0) * 24.0) / 24.0
        key = ("legacy_laser_beam", 64, 512, phase)
        rgba = self._tool_quad_texture_cache.get("laser_beam")
        if rgba is None or self._tool_quad_texture_keys.get("laser_beam") != key:
            rgba = build_laser_rgba(64, 512, phase=phase)
            self._tool_quad_texture_cache["laser_beam"] = rgba
            self._tool_quad_texture_keys["laser_beam"] = key
        return rgba

    def _laser_beam_overlay_specs(self, rgba):
        """Return controller beams as quads above screen and menu layers."""
        if self._controller_input_disabled:
            return []
        specs = []
        for hand in (0, 1):
            model = self._projection_laser_model(hand)
            if model is None:
                continue
            right = np.asarray(model[:3, 0], dtype=np.float64)
            forward = np.asarray(model[:3, 1], dtype=np.float64)
            normal = np.asarray(model[:3, 2], dtype=np.float64)
            width_half = float(np.linalg.norm(right))
            length = float(np.linalg.norm(forward))
            normal_len = float(np.linalg.norm(normal))
            if min(width_half, length, normal_len) <= 1e-8:
                continue
            right /= width_half
            forward /= length
            normal /= normal_len
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, 0] = right
            matrix[:3, 1] = forward
            matrix[:3, 2] = normal
            matrix[:3, 3] = (
                np.asarray(model[:3, 3], dtype=np.float64)
                + forward * (length * 0.5)
            )
            position, rotation = self._overlay_pose_from_matrix(matrix)
            specs.append((
                f"laser_beam_{hand}",
                rgba,
                position,
                (width_half * 2.0, length),
                rotation,
            ))
        return specs

    def _settings_menu_cursor_overlay_specs(self, rgba, head):
        """Place the standard screen cursor rings on the settings panel."""
        if (
            self._controller_input_disabled
            or not self._settings_menu.visible
            or self._settings_menu_pose is None
        ):
            return []
        menu_matrix = self._settings_menu_matrix()
        if menu_matrix is None:
            return []
        normal = menu_matrix[:3, 2]
        specs = []
        cursor_hits = (
            tuple(self._settings_menu_ray_hit(hand) for hand in (0, 1))
            if self._physical_input_override
            else self._settings_menu_cursor_hits
        )
        for hand, local_uv in enumerate(cursor_hits):
            if local_uv is None:
                continue
            if hand == self._settings_menu_grab_hand:
                hit_world = self._settings_menu_grab_anchor_w
            else:
                hit_world = self._settings_menu_point_world(local_uv)
            if hit_world is None:
                continue
            matrix = menu_matrix.copy()
            matrix[:3, 3] = hit_world + normal * 0.003
            specs.append(self._laser_cursor_spec(hand, rgba, matrix, head))
        return specs

    def _request_runtime_stop(self) -> None:
        if self._runtime_stop_requested:
            return
        self._reset_settings_menu_grab()
        self._runtime_stop_requested = True
        self._settings_menu.set_stopping(True)
        self._accept_output = False
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    def _set_screen_edge_softening(self, enabled: bool) -> None:
        changed = self._screen_edge_softening != enabled
        self._screen_edge_softening = enabled
        self._settings_menu_values["glow:edge_softening"] = enabled
        if changed:
            self._dispatch_controller_shortcut("persist_openxr_edge_softening", enabled=enabled)
            self._settings_menu.mark_dirty()

    def _apply_settings_menu_control(self, control, uv, *, persist: bool = False) -> None:
        key = control.key
        if key == "runtime:stop":
            self._request_runtime_stop()
            return
        if key.startswith("tab:"):
            self._settings_menu.set_tab(key[4:])
            return
        if key.startswith("screen:section:"):
            self._settings_menu.set_screen_section(key.rsplit(":", 1)[1])
            self._refresh_settings_menu_values()
            return
        if key == "screen:toggle_passthrough":
            self._dispatch_controller_shortcut("toggle_passthrough")
            self._settings_menu_values[key] = bool(self._passthrough_backdrop)
            self._settings_menu.mark_dirty()
            return
        if key in {"media:play_pause", "media:rewind", "media:forward"}:
            if not self._settings_menu_values.get("media_available"):
                return
            if key == "media:rewind":
                self._dispatch_controller_shortcut(
                    "media_control", media_action="seek_relative", value=-10.0
                )
            elif key == "media:forward":
                self._dispatch_controller_shortcut(
                    "media_control", media_action="seek_relative", value=10.0
                )
            else:
                playing = bool(
                    self._settings_menu_values.get("media_playing", False)
                )
                self._dispatch_controller_shortcut(
                    "media_control", media_action="pause" if playing else "play"
                )
                self._settings_menu_values["media_playing"] = not playing
            self._settings_menu_last_media_poll = time.monotonic()
            self._settings_menu.mark_dirty()
            return
        if key == "media:toggle_mute":
            if not self._settings_menu_values.get("media_audio_enabled"):
                return
            muted = not bool(self._settings_menu_values.get("media_muted", False))
            self._dispatch_controller_shortcut(
                "media_control", media_action="mute", value=muted
            )
            self._settings_menu_values["media_muted"] = muted
            self._settings_menu_last_media_poll = time.monotonic()
            self._settings_menu.mark_dirty()
            return
        if key.startswith("step:"):
            _prefix, operation, target_key = key.split(":", 2)
            target = next(
                (
                    item for item in self._settings_menu.controls(
                        allow_curve=self._settings_menu_allow_curve,
                        show_glow=self._filament_glow_environment_enabled,
                        lang=self._overlay_language(),
                    )
                    if item.key == target_key and item.kind == "slider"
                ),
                None,
            )
            if target is None:
                return
            current = float(
                self._settings_menu_values.get(
                    target_key, 0.0 if target.minimum <= 0.0 <= target.maximum
                    else target.minimum
                )
            )
            direction = -1.0 if operation == "minus" else 1.0
            value = max(
                target.minimum,
                min(target.maximum, current + direction * target.step),
            )
            value = round(value / target.step) * target.step
            fraction = (value - target.minimum) / max(
                target.maximum - target.minimum, 1e-9
            )
            slider_u = target.rect[0] + fraction * (
                target.rect[2] - target.rect[0]
            )
            self._apply_settings_menu_control(
                target, (slider_u, uv[1]), persist=True
            )
            return
        if key == "close":
            self._reset_settings_menu_grab()
            self._flush_openxr_settings_and_screen_state()
            self._close_settings_menu()
            return
        if key.startswith("reset:"):
            self._reset_settings_menu_card(key)
            return
        if key == "openxr:render_auto":
            self._flush_openxr_settings_and_screen_state()
            self._openxr_render_scale_auto = True
            value = self._recommended_openxr_render_scale()
            self._settings_menu_values["openxr_render_auto"] = True
            self._settings_menu_values["openxr_render_scale"] = value
            self._pending_openxr_render_scale = value
            self._dispatch_controller_shortcut(
                "persist_openxr_render_auto", value=value
            )
            self._settings_menu.mark_dirty()
            return
        if key == "section:reset_defaults" and self._settings_menu.tab == "picture":
            self._settings_menu_values.update(PICTURE_DEFAULTS)
            self._pending_openxr_render_scale = float(
                PICTURE_DEFAULTS["openxr_render_scale"]
            )
            self._dispatch_controller_shortcut(
                "set_runtime_settings",
                settings={
                    name: value for name, value in PICTURE_DEFAULTS.items()
                    if name != "openxr_render_scale"
                },
                persist=True,
            )
            self._dispatch_controller_shortcut(
                "persist_openxr_render_scale",
                value=self._pending_openxr_render_scale,
            )
            self._settings_menu.mark_dirty()
            return
        if key == "depth:toggle_stereo":
            self._dispatch_controller_shortcut("toggle_stereo")
            callback_depth = self._controller_callback_depth_strength()
            if callback_depth is not None:
                self._settings_menu_values["depth_strength"] = callback_depth
            self._settings_menu.mark_dirty()
            return
        if key == "depth:toggle_cross_eyed":
            value = not bool(self._settings_menu_values.get("cross_eyed", False))
            self._settings_menu_values["cross_eyed"] = value
            self._dispatch_controller_shortcut(
                "set_runtime_setting", name="cross_eyed", value=value, persist=True
            )
            self._settings_menu.mark_dirty()
            return
        if key == "section:reset_defaults" and self._settings_menu.tab == "depth":
            self._settings_menu_values.update({
                "depth_strength": 0.25,
                "cross_eyed": False,
            })
            self._dispatch_controller_shortcut(
                "set_runtime_settings",
                settings={"depth_strength": 0.25, "cross_eyed": False},
                persist=True,
            )
            self._settings_menu.mark_dirty()
            return
        if key == "glow:edge_softening":
            self._set_screen_edge_softening(not self._screen_edge_softening)
            return
        if key in {"glow:surround", "glow:glow", "glow:veil", "glow:off"}:
            if not self._filament_glow_environment_enabled:
                return
            self._set_filament_glow_mode(
                key.split(":", 1)[1],
                persist=True,
            )
            self._settings_menu_values["glow:mode"] = self._filament_glow_mode
            self._settings_menu.mark_dirty()
            return
        if key.startswith("room:model:"):
            model = key.split(":", 2)[2]
            self._reset_settings_menu_grab()
            # Environment reload replaces profile state, so flush adjustments
            # for the current room before switching environments.
            self._flush_openxr_settings_and_screen_state()
            self._hot_switch_environment(model)
            return
        if key.startswith("room:seat:"):
            indices = {"front": 0, "middle": 1, "back": 2}
            self._reset_settings_menu_grab()
            self._apply_settings_menu_seat(indices[key.rsplit(":", 1)[1]])
            self._queue_openxr_setting_persistence(
                "room:seat_index", self._settings_menu_values.get("room:seat_index", 0),
                flush=True,
            )
            return
        if key == "room:toggle_screen_reflection":
            enabled = not bool(self._environment_screen_light_enabled)
            self._environment_screen_light_enabled = enabled
            self._settings_menu_values[
                "room:screen_reflection_enabled"
            ] = enabled
            if not enabled and self.filament_bridge is not None:
                self._update_environment_screen_lights(
                    None, self.filament_bridge
                )
            self._queue_openxr_setting_persistence(
                "room:screen_reflection_enabled", enabled, flush=True
            )
            self._settings_menu.mark_dirty()
            return
        if key == "section:reset_defaults" and self._settings_menu.tab == "screen":
            if self._filament_screen_initial is not None:
                initial_position, initial_width, initial_height, _initial_rotation = (
                    self._filament_screen_initial
                )
                if self._filament_screen is not None:
                    _position, _width, _height, rotation = self._filament_screen
                    self._filament_screen = (
                        initial_position, initial_width, initial_height, rotation
                    )
            # Screen Reset intentionally changes only the base position and
            # size. Crop, rotation and curvature belong to their own controls.
            self._persist_screen_state(force=True)
            self._refresh_settings_menu_values()
            self._settings_menu.mark_dirty()
            return
        if key == "screen:edit_crop":
            self._set_screen_crop_editing(not self._screen_crop_editing)
            return
        if key == "screen:auto_crop":
            self._screen_dynamic_crop = False
            self._screen_auto_crop_pending = True
            self._screen_crop_detector_inflight = False
            self._screen_crop_detector_next = 0.0
            self._reset_screen_crop_hysteresis()
            self._settings_menu_values["screen:dynamic_crop"] = False
            self._persist_screen_state(force=True)
            self._settings_menu.mark_dirty()
            return
        if key == "screen:dynamic_crop":
            self._screen_dynamic_crop = not bool(self._screen_dynamic_crop)
            self._screen_auto_crop_pending = False
            self._screen_crop_detector_inflight = False
            self._screen_crop_detector_next = 0.0
            self._reset_screen_crop_hysteresis()
            self._settings_menu_values["screen:dynamic_crop"] = bool(
                self._screen_dynamic_crop
            )
            self._persist_screen_state(force=True)
            self._settings_menu.mark_dirty()
            return
        if key == "screen:reset_crop":
            if self._crop_drag is not None:
                self._crop_drag = None
                self._crop_wait_for_release = True
            self._screen_crop_width_percent = 0.0
            self._screen_crop_height_percent = 0.0
            self._screen_crop_edges = None
            self._screen_dynamic_crop = False
            self._screen_auto_crop_pending = False
            self._screen_crop_detector_inflight = False
            self._reset_screen_crop_hysteresis()
            self._persist_screen_state(force=True)
            self._refresh_settings_menu_values()
            self._settings_menu.mark_dirty()
            return
        if key.startswith("screen:rotate:"):
            if self._filament_screen is None:
                return
            delta = -90.0 if key.endswith("-90") else 90.0
            position, width, height, rotation = self._filament_screen
            self._filament_screen = (
                position, width, height,
                (float(rotation[0]), float(rotation[1]), float(rotation[2]) + delta),
            )
            self._persist_screen_state(force=True)
            self._settings_menu.mark_dirty()
            return
        if control.kind == "slider":
            value = control.value_from_u(float(uv[0]))
            if key in {"media_seek", "media_volume"}:
                self._settings_menu_values[key] = value
                if key == "media_seek":
                    if persist:
                        self._dispatch_controller_shortcut(
                            "media_control", media_action="seek", value=value
                        )
                else:
                    now = time.monotonic()
                    last_dispatch = float(getattr(
                        self, "_settings_menu_last_media_volume_dispatch", 0.0
                    ))
                    if persist or now - last_dispatch >= _OPENXR_MEDIA_VOLUME_UPDATE_INTERVAL_SECONDS:
                        self._dispatch_controller_shortcut(
                            "media_control", media_action="volume", value=value
                        )
                        self._settings_menu_last_media_volume_dispatch = now
                self._settings_menu.mark_dirty()
                return
            if key.startswith("screen:"):
                crop_side = key.removeprefix("screen:crop_")
                if crop_side in CROP_SIDES:
                    if self._crop_drag is not None:
                        self._crop_drag = None
                        self._crop_wait_for_release = True
                    edge = CROP_SIDES.index(crop_side)
                    edges = list(self._screen_crop_sides())
                    edges[edge] = crop_percent(value, edges[(edge + 2) % 4])
                    self._set_manual_crop_edges(tuple(edges), persist=persist)
                    return
                if key in {"screen:crop_width", "screen:crop_height"}:
                    self._screen_crop_edges = None
                    if key == "screen:crop_width":
                        self._screen_crop_width_percent = self._clamp_screen_crop_percent(value)
                    else:
                        self._screen_crop_height_percent = self._clamp_screen_crop_percent(value)
                    # A manual adjustment must remain visible instead of being
                    # immediately replaced by the next dynamic result.
                    self._screen_dynamic_crop = False
                    self._screen_auto_crop_pending = False
                    self._screen_crop_detector_inflight = False
                    self._reset_screen_crop_hysteresis()
                    self._settings_menu_values["screen:dynamic_crop"] = False
                    if persist:
                        self._persist_screen_state(force=True)
                    self._settings_menu_values[key] = value
                    self._settings_menu.mark_dirty()
                    return
                if self._filament_screen is None or self._filament_screen_initial is None:
                    return
                position, width, height, rotation = self._filament_screen
                initial_position, initial_width, initial_height, _initial_rotation = self._filament_screen_initial
                if key == "screen:width":
                    width = float(initial_width) * value
                    height = float(initial_height) * value
                elif key == "screen:height":
                    position = (position[0], float(initial_position[1]) + value, position[2])
                elif key == "screen:distance":
                    head = np.asarray(
                        self._head_position_w if self._head_position_w is not None
                        else (0.0, 0.0, 0.0),
                        dtype=np.float64,
                    )
                    initial_vector = np.asarray(initial_position, dtype=np.float64) - head
                    initial_length = max(float(np.linalg.norm(initial_vector)), 1e-6)
                    position = tuple(
                        float(component) for component in (
                            head + initial_vector / initial_length * initial_length * value
                        )
                    )
                self._filament_screen = (position, width, height, rotation)
                if persist:
                    self._persist_screen_state(force=True)
            elif key == "room:seat_height":
                self._apply_settings_menu_seat_height(value)
                self._queue_openxr_setting_persistence(
                    key, value, flush=persist
                )
            elif key == "room:exposure":
                self._filament_scene_exposure = float(value)
                self._apply_filament_scene_exposure_to_bridge()
                self._queue_openxr_setting_persistence(
                    key, value, flush=persist
                )
            elif key == "glow:transparency":
                transparency = min(1.0, max(0.0, float(value)))
                self._veil_alpha = 1.0 - transparency
                self._queue_openxr_setting_persistence(
                    key, transparency, flush=persist
                )
            elif not key.startswith("room:"):
                if key == "openxr_render_scale":
                    self._openxr_render_scale_auto = False
                    self._settings_menu_values["openxr_render_auto"] = False
                    self._pending_openxr_render_scale = float(value)
                if key == "vulkan_projection_min_lod":
                    value = min(value, float(self._settings_menu_values.get("vulkan_projection_max_lod", 2.0)))
                elif key == "vulkan_projection_max_lod":
                    value = max(value, float(self._settings_menu_values.get("vulkan_projection_min_lod", 0.0)))
                if key != "openxr_render_scale":
                    self._dispatch_controller_shortcut(
                        "set_runtime_setting", name=key, value=value, persist=False
                    )
                self._queue_openxr_setting_persistence(
                    key, value, flush=persist
                )
            self._settings_menu_values[key] = value
            self._settings_menu.mark_dirty()
        elif key.startswith("screen:type:"):
            levels = {
                "screen:type:flat": 0.0,
                "screen:type:subtle": math.radians(20.0),
                "screen:type:medium": math.radians(30.0),
                "screen:type:deep": 0.72,
            }
            half_angle = levels[key]
            if half_angle > 0.0 and not self._settings_menu_allow_curve:
                return
            self._screen_curve_half_angle = half_angle
            self._screen_curved = half_angle > 0.0
            self._settings_menu_values["screen:curve_half_angle"] = half_angle
            self._settings_menu_values["screen:curve"] = self._screen_curved
            self._persist_screen_state(force=True)
            self._settings_menu.mark_dirty()

    def _apply_settings_menu_seat(self, index: int) -> None:
        if not self._filament_view_poses:
            return
        previous_head_transform = (
            None if self._profile_head_transform is None
            else np.asarray(self._profile_head_transform, dtype=np.float64).copy()
        )
        index = int(index) % min(3, len(self._filament_view_poses))
        self._filament_view_pose_index = index
        pose = self._filament_view_poses[index]
        self._set_profile_head_transform_from_view_pose(
            pose, self._filament_profile_data
        )
        self._move_settings_menu_with_profile_head(previous_head_transform)
        self._room_seat_height_offset = 0.0
        self._profile_space_applied = False
        self._profile_space_calibration_pass = 0
        self._profile_space_preserve_anchor = bool(
            self._profile_reference_head_anchor is not None
        )
        self._settings_menu_values["room:seat_index"] = index
        self._settings_menu_values["room:seat_height"] = 0.0
        self._settings_menu.mark_dirty()

    def _apply_settings_menu_seat_height(self, offset: float) -> None:
        if self._profile_head_transform is None:
            return
        previous_head_transform = np.asarray(
            self._profile_head_transform, dtype=np.float64
        ).copy()
        delta = float(offset) - float(self._room_seat_height_offset)
        self._profile_head_transform[1, 3] += delta
        self._move_settings_menu_with_profile_head(previous_head_transform)
        self._room_seat_height_offset = float(offset)
        self._profile_space_applied = False
        self._profile_space_calibration_pass = 0
        self._profile_space_preserve_anchor = bool(
            self._profile_reference_head_anchor is not None
        )

    def _set_profile_head_transform_from_view_pose(
        self, view_pose: dict[str, Any], profile: dict[str, Any]
    ) -> None:
        model_position = profile.get("model_position", [0.0, 0.0, 0.0])
        model_rotation_deg = profile.get("model_rotation_deg", [0.0, 0.0, 0.0])
        model_scale = profile.get("model_scale", [1.0, 1.0, 1.0])
        world = np.asarray(
            [float(view_pose[key]) for key in ("x", "y", "z")],
            dtype=np.float32,
        )
        rotation_deg = view_pose.get("rotation_deg")
        if not isinstance(rotation_deg, (list, tuple)) or len(rotation_deg) < 3:
            rotation_deg = [float(view_pose.get("angle", 0.0)), 0.0, 0.0]
        pose_space = str(view_pose.get(
            "view_pose_space", view_pose.get(
                "pose_space", profile.get("view_pose_space", "world")
            )
        )).strip().lower()
        if pose_space in {"scene", "glb", "local"}:
            position = world
        else:
            model = euler_to_mat4(*(
                math.radians(float(value)) for value in model_rotation_deg[:3]
            )).astype(np.float32)
            model[:3, 3] = np.asarray(model_position[:3], dtype=np.float32)
            model[:3, :3] = model[:3, :3] @ np.diag(
                np.asarray(model_scale[:3], dtype=np.float32)
            )
            position = (np.linalg.inv(model) @ np.append(world, 1.0))[:3]
        transform = euler_to_mat4(*(
            math.radians(float(value)) for value in rotation_deg[:3]
        )).astype(np.float32)
        transform[:3, 3] = position
        self._profile_head_transform = transform
        self._profile_view_name = str(view_pose.get("name", "profile"))

    def _handle_settings_menu_input(self) -> bool:
        inputs = (self._controller_input(0), self._controller_input(1))
        if not self._settings_menu.visible:
            for hand in (0, 1):
                trigger = float(inputs[hand].get("trigger", 0.0) or 0.0)
                if self._settings_menu_trigger_down[hand]:
                    if trigger <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD:
                        self._settings_menu_trigger_down[hand] = False
                    continue
                origin, direction = self._controller_interaction_ray(hand)
                keyboard_hit = (
                    self._keyboard_visible and origin is not None
                    and self._keyboard_plane_hit(origin, direction) != (None, None)
                )
                outside = self._screen_ray_hit_for_hand(hand) is None and not keyboard_hit
                if self._settings_menu.sample_trigger(
                    hand, trigger,
                    outside_targets=outside,
                ):
                    self._open_settings_menu()
                    return True
            return False

        media_slider_active = (
            self._settings_menu.active_hand is not None
            and self._settings_menu.active_key in {"media_seek", "media_volume"}
        )
        if not media_slider_active:
            self._refresh_openxr_media_state()

        if self._settings_menu_grab_hand is None:
            grip_hits = (self._settings_menu_ray_hit(0), self._settings_menu_ray_hit(1))
        else:
            grip_hits = (None, None)
        self._handle_settings_menu_grip_drag(inputs, grip_hits)
        grab_hand = self._settings_menu_grab_hand
        hits = tuple(
            self._settings_menu_grab_local_uv
            if hand == grab_hand
            else self._settings_menu_ray_hit(hand)
            for hand in (0, 1)
        )
        self._settings_menu_cursor_hits = hits
        if any(hit is not None and hit[1] >= 0.94 and abs(hit[0] - 0.5) <= 0.16 for hit in hits):
            self._settings_menu_handle_until = self._frame_now + HIDE_DELAY_S
        controls_by_hand = tuple(
            None if hand == grab_hand or hits[hand] is None or hits[hand][1] > 1.0
            else self._settings_menu.hit_test(
                hits[hand], allow_curve=self._settings_menu_allow_curve,
                show_glow=self._filament_glow_environment_enabled,
                lang=self._overlay_language(),
                values=self._settings_menu_values,
            )
            for hand in (0, 1)
        )
        hover = next((control for control in controls_by_hand if control is not None), None)
        next_hover = None if hover is None else hover.key
        next_cursor = next((hit for hit in hits if hit is not None), None)
        if next_cursor != self._settings_menu_cursor_uv:
            self._settings_menu_cursor_uv = next_cursor
        if next_hover != self._settings_menu.hover_key:
            self._settings_menu.hover_key = next_hover
            self._settings_menu.mark_dirty()
        for hand in (0, 1):
            trigger = float(inputs[hand].get("trigger", 0.0) or 0.0)
            if grab_hand == hand:
                if trigger >= SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD:
                    self._settings_menu_trigger_down[hand] = True
                elif trigger <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD:
                    self._settings_menu_trigger_down[hand] = False
                if self._settings_menu.active_hand == hand:
                    self._settings_menu.active_hand = None
                    self._settings_menu.active_key = None
                continue
            control_for_hand = controls_by_hand[hand]
            if (
                not self._settings_menu_trigger_down[hand]
                and trigger >= SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD
            ):
                if self._settings_menu.active_hand is None:
                    self._settings_menu.active_hand = hand
                    self._settings_menu.active_key = (
                        None if control_for_hand is None else control_for_hand.key
                    )
                    self._settings_menu_trigger_down[hand] = True
                    if hits[hand] is None:
                        self._reset_settings_menu_grab()
                        self._flush_openxr_settings_and_screen_state()
                        self._close_settings_menu()
                    elif control_for_hand is not None:
                        self._apply_settings_menu_control(control_for_hand, hits[hand])
            elif (
                self._settings_menu_trigger_down[hand]
                and trigger <= SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD
            ):
                self._settings_menu_trigger_down[hand] = False
                if self._settings_menu.active_hand == hand:
                    active_key = self._settings_menu.active_key
                    if active_key:
                        active_control = next(
                            (item for item in self._settings_menu.controls(
                                allow_curve=self._settings_menu_allow_curve,
                                show_glow=self._filament_glow_environment_enabled,
                                lang=self._overlay_language(),
                            ) if item.key == active_key),
                            None,
                        )
                        if active_control is not None and active_control.kind == "slider":
                            if active_key == "media_seek":
                                self._dispatch_controller_shortcut(
                                    "media_control", media_action="seek",
                                    value=self._settings_menu_values.get(active_key, 0.0),
                                )
                            elif active_key == "media_volume":
                                self._dispatch_controller_shortcut(
                                    "media_control", media_action="volume",
                                    value=self._settings_menu_values.get(active_key, 1.0),
                                )
                                self._settings_menu_last_media_volume_dispatch = time.monotonic()
                            elif active_key.startswith("screen:"):
                                self._persist_screen_state(force=True)
                            else:
                                value = self._settings_menu_values.get(active_key)
                                if active_key == "openxr_render_scale":
                                    self._pending_openxr_render_scale = float(value)
                                self._queue_openxr_setting_persistence(
                                    active_key, value
                                )
                                self._flush_openxr_settings_and_screen_state()
                    self._settings_menu.active_hand = None
                    self._settings_menu.active_key = None
            elif (
                self._settings_menu_trigger_down[hand]
                and self._settings_menu.active_hand == hand
                and hits[hand] is not None
            ):
                control = control_for_hand
                if control is not None and control.kind == "slider" and control.key == self._settings_menu.active_key:
                    now = time.perf_counter()
                    if (
                        now - self._settings_menu_last_adjust
                        >= _OPENXR_SLIDER_UPDATE_INTERVAL_SECONDS
                    ):
                        self._apply_settings_menu_control(control, hits[hand])
                        self._settings_menu_last_adjust = now
        return True

    def run(self, frame_limit: int | None = None) -> int:
        self.initialize()
        while frame_limit is None or self.frame_count < frame_limit:
            if not self.run_frame():
                break
        return self.frame_count

    def run_until(self, shutdown_event: Any) -> int:
        """Run the XR frame loop until the application shutdown event is set."""
        self._shutdown_event = shutdown_event
        retry_count = 0
        runtime_recovery_delay = 0.0
        try:
            while not shutdown_event.is_set() and not self.exit_requested:
                # close() clears the owner during headset-unavailable retries.
                # Rebind it before each initialization so worker output stays
                # queued for this thread after a late headset connection.
                self._presenter_thread_id = threading.get_ident()
                try:
                    if not self._initialized:
                        try:
                            self.initialize()
                        except Exception as exc:
                            if type(exc).__name__ in {
                                "LimitReachedError",
                                "InstanceLostError",
                            }:
                                # The previous session's XrInstance may still
                                # be releasing inside the runtime; back off
                                # hard instead of hammering xrCreateInstance
                                # into a dead retry loop.
                                self.close()
                                retry_count += 1
                                if retry_count >= 4:
                                    raise RuntimeError(
                                        "OpenXR runtime cannot create a new "
                                        "instance after repeated session "
                                        "reconnects; restart the app (or the "
                                        "Virtual Desktop streamer) to recover"
                                    ) from exc
                                time.sleep(2.0 * retry_count)
                                self._notify_headset_waiting()
                                continue
                            raise
                    retry_count = 0
                    runtime_recovery_delay = 0.0
                    self._ensure_desktop_settings_window()
                    while not shutdown_event.is_set() and not self.exit_requested:
                        if not self.run_frame():
                            break
                        if self._session_requires_reconnect():
                            self.close()
                            self.exit_requested = False
                            self._notify_headset_waiting()
                            break
                    if self._session_requires_reconnect():
                        self.close()
                        self.exit_requested = False
                        self._notify_headset_waiting()
                except Exception as exc:
                    if self._vulkan_device_is_lost():
                        self._request_fatal_device_loss()
                        shutdown_event.set()
                        break
                    if self._is_no_headset_error(exc):
                        print(
                            "[OpenXRViewer] OpenXR HMD form factor unavailable; "
                            "Vulkan/Filament initialization deferred until headset wake-up",
                            flush=True,
                        )
                        self.close()
                        self._notify_headset_waiting()
                    elif type(exc).__name__ == "RuntimeFailureError":
                        # VDXR rejects frames/composition while its client is
                        # on an OS interstitial (app-launch loading loop on
                        # the headset). The failure is transient: tear the
                        # session down, wait, and re-create it when the
                        # client stream is back. Killing the presenter thread
                        # here would leave the headset stuck on the last
                        # frame ("all dark") until manual restart.
                        error = f"{type(exc).__name__}: {exc}"
                        if error != getattr(self, "_last_transient_runtime_error", None):
                            self._last_transient_runtime_error = error
                            print(
                                "[OpenXRViewer] Runtime rejected a frame "
                                f"(client interstitial?): {error}; "
                                "session will be re-created",
                                flush=True,
                            )
                            print(
                                "[OpenXRViewer] Runtime failure traceback:",
                                traceback.format_exc().rstrip(),
                                sep="\n",
                                flush=True,
                            )
                        self.close()
                        self._notify_headset_waiting()
                        # VDXR can complete xrDestroySession/xrDestroyInstance
                        # asynchronously after rejecting xrEndFrame.  Give
                        # the runtime time to release its client resources
                        # before trying xrCreateInstance again; otherwise the
                        # next attempt reports "device or resource busy".
                        runtime_recovery_delay = max(
                            runtime_recovery_delay,
                            6.0,
                        )
                    else:
                        raise

                if shutdown_event.is_set() or self.exit_requested:
                    break
                retry_count += 1
                delay = self._retry_delay(retry_count)
                waiting_for_runtime_release = runtime_recovery_delay > 0.0
                if runtime_recovery_delay > 0.0:
                    delay = max(delay, runtime_recovery_delay)
                    runtime_recovery_delay = 0.0
                if waiting_for_runtime_release:
                    message = (
                        "[OpenXRViewer] Waiting for OpenXR runtime to release "
                        f"the previous session... (retry in {delay:.1f}s)"
                    )
                else:
                    message = (
                        "[OpenXRViewer] Waiting for VR headset connect... "
                        f"(retry in {delay:.1f}s)"
                    )
                print(message, flush=True)
                shutdown_event.wait(delay)
            return self.frame_count
        finally:
            if self._vulkan_device_is_lost():
                self._request_fatal_device_loss()
            if self.fatal_device_loss:
                shutdown_event.set()
            self.close()

    def _vulkan_device_is_lost(self) -> bool:
        return bool(
            self.vulkan is not None
            and getattr(self.vulkan, "device_lost", False)
        )

    def _request_fatal_device_loss(self) -> None:
        """Latch device loss and stop all producer output immediately."""
        if self._runtime_stop_requested:
            self._accept_output = False
            if self._shutdown_event is not None:
                self._shutdown_event.set()
            return
        self.fatal_device_loss = True
        self.exit_requested = True
        self._accept_output = False
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    @staticmethod
    def _is_no_headset_error(exc: BaseException) -> bool:
        return type(exc).__name__ == "FormFactorUnavailableError"

    def _session_requires_reconnect(self) -> bool:
        state = self.session_state
        state_name = str(getattr(state, "name", state)).upper()
        return state_name in {"STOPPING", "LOSS_PENDING"}

    def _retry_delay(self, retry_count: int) -> float:
        base = max(0.1, float(self.config.openxr_standby_retry_interval))
        maximum = max(base, float(self.config.openxr_standby_retry_max_interval))
        if self.session_state is None:
            base = max(0.1, float(self.config.openxr_no_headset_retry_interval))
        return min(maximum, base * (2 ** max(0, retry_count - 1)))

    def _notify_headset_state(self, state: str) -> None:
        callback = self._on_headset_state
        if callback is None:
            return
        try:
            callback(state)
        except Exception as exc:
            print(
                f"[OpenXRViewer] Headset state callback failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def _notify_headset_waiting(self) -> None:
        # Do not let a frame produced before standby cross the recovery boundary.
        self._accept_output = False
        self._drop_output_frames()
        now = time.perf_counter()
        if self._headset_wait_started <= 0.0:
            self._headset_wait_started = now
            self._headset_hard_idle_notified = False
            self._headset_active_notified = False
            self._headset_wait_logged = False
            self._notify_headset_state("waiting")
        if not self._headset_wait_logged:
            self._headset_wait_logged = True
            print(
                "[OpenXRViewer] Headset not detected or in standby; "
                "waiting for headset wake-up",
                flush=True,
            )
        timeout = max(0.0, float(self.config.headset_wait_inference_timeout))
        if (
            not self._headset_hard_idle_notified
            and now - self._headset_wait_started >= timeout
        ):
            self._headset_hard_idle_notified = True
            self._notify_headset_state("hard_idle")
            print(
                f"[OpenXRViewer] No headset detected for {timeout:.0f}s; "
                "stopping source inference",
                flush=True,
            )

    def _notify_headset_active(self) -> None:
        if self._headset_active_notified:
            return
        self._headset_wait_started = 0.0
        self._headset_hard_idle_notified = False
        self._headset_active_notified = True
        self._headset_wait_logged = False
        self._source_frame_wait_logged = False
        self._accept_output = True
        self._notify_headset_state("active")
        print("[OpenXRViewer] Headset detected; source inference resumed", flush=True)

    def _stop_session_for_close(self) -> None:
        """Give the runtime a chance to enter STOPPING before destroying it."""
        if not self._initialized or not self.session_running or self.session is None:
            return
        xr = self.xr
        try:
            if self.session_state in (xr.SessionState.EXITING, xr.SessionState.LOSS_PENDING):
                return
            if self.session_state != xr.SessionState.STOPPING:
                xr.request_exit_session(self.session)
            deadline = time.monotonic() + 0.75
            while self.session_running and time.monotonic() < deadline:
                if self.session_state == xr.SessionState.STOPPING:
                    xr.end_session(self.session)
                    self.session_running = False
                    break
                self.poll_events(allow_begin=False)
                if not self.session_running or self.session_state in (
                    xr.SessionState.EXITING, xr.SessionState.LOSS_PENDING
                ):
                    break
                time.sleep(0.01)
        except Exception as exc:
            print(f"[OpenXRViewer] Session exit request failed: {type(exc).__name__}: {exc}", flush=True)

    def close(self) -> None:
        # This must be the first operation.  Output conversion runs on a
        # worker thread and can otherwise enqueue another Vulkan submission
        # while teardown is destroying the adapter/device.
        self._accept_output = False
        self._clear_screen_window_handles()
        for stop_event, thread in (
            (self._openxr_controls_stop, self._openxr_controls_thread),
            (self._media_state_stop, self._media_state_thread),
        ):
            stop_event.set()
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
        self._openxr_controls_thread = None
        self._media_state_thread = None
        self._media_state_wakeup.set()
        thumbnail_cache = getattr(self, "_media_browser_thumbnail_cache", None)
        if thumbnail_cache is not None:
            thumbnail_cache.close()
        self._flush_openxr_settings_and_screen_state()
        self._persist_panel_layout()
        self._reset_settings_menu_grab()
        if _TOUCH_AVAILABLE and _touch_injector is not None:
            try:
                _touch_injector.cancel_all()
            except Exception:
                pass
        desktop_window = self._desktop_settings_window
        if desktop_window is not None:
            desktop_window.stop()
            self._desktop_settings_window = None
        _clear_alt_long_press_callback()
        xr = self.xr
        vulkan_device_lost = bool(
            self.vulkan is not None
            and getattr(self.vulkan, "device_lost", False)
        )
        if self.vulkan is not None and not vulkan_device_lost:
            try:
                self.vulkan.wait_idle()
            except Exception:
                pass
            # wait_idle() can be the first API call that observes device
            # loss. Re-read the state before destroying Filament, swapchains,
            # and OpenXR objects; the pre-wait snapshot is stale in that case.
            vulkan_device_lost = bool(getattr(self.vulkan, "device_lost", False))

        if not vulkan_device_lost:
            self._stop_session_for_close()

        self._close_sbs_sequence_capture()
        self._close_gpu_preview_target()

        # Release output-frame leases while their adapters and synchronization
        # objects are still alive.
        self._drop_output_frames()

        if self.vulkan is not None and not vulkan_device_lost:
            try:
                self.vulkan.wait_idle()
            except Exception:
                pass

        # Destroy Filament's external-texture wrappers before the adapters
        # destroy the borrowed screen and Glow VkImages.
        if self.filament_bridge is not None:
            try:
                self.filament_bridge.close()
            except Exception:
                pass
            self.filament_bridge = None
        if self._controller_composition_swapchain is not None:
            try:
                self._destroy_projection_swapchain(
                    self._controller_composition_swapchain
                )
            except Exception:
                pass
            self._controller_composition_swapchain = None
        for eye in reversed(self._vulkan_controller_proxy_swapchains):
            try:
                self._destroy_projection_swapchain(eye)
            except Exception:
                pass
        self._vulkan_controller_proxy_swapchains.clear()
        for attachment in self._filament_depth_attachments:
            try:
                attachment.close()
            except Exception:
                pass
        self._filament_depth_attachments.clear()

        if self._output_adapter is not None:
            try:
                self._output_adapter.close()
            except Exception:
                pass
            self._output_adapter = None

        # ROCm prewarm starts a worker before an output adapter exists. If
        # session startup fails, it still must stop before its VkDevice closes.
        prewarmed_glow = getattr(self, "_prewarmed_glow_backend", None)
        if prewarmed_glow is not None:
            self._prewarmed_glow_backend = None
            try:
                prewarmed_glow.close()
            except Exception:
                pass

        if self._vulkan_msdf_quad_renderer is not None:
            try:
                self._vulkan_msdf_quad_renderer.close()
            except Exception:
                pass
            self._vulkan_msdf_quad_renderer = None

        if self._vulkan_projection_screen_pass is not None:
            try:
                self._vulkan_projection_screen_pass.close()
            except Exception:
                pass
            self._vulkan_projection_screen_pass = None
        if self._vulkan_multiview_diagnostic_pass is not None:
            try:
                self._vulkan_multiview_diagnostic_pass.close()
            except Exception:
                pass
            self._vulkan_multiview_diagnostic_pass = None

        for image in self._filament_multiview_hdr_images:
            try:
                image.close()
            except Exception:
                pass
        self._filament_multiview_hdr_images.clear()
        if self.vulkan is not None and getattr(self.vulkan, "device", None) is not None:
            for semaphore in self._filament_multiview_ready_semaphores:
                try:
                    self.vulkan.vk.vkDestroySemaphore(
                        self.vulkan.device, semaphore, None
                    )
                except Exception:
                    pass
        self._filament_multiview_ready_semaphores.clear()
        self._filament_multiview_slot_timelines.clear()
        self._filament_multiview_current = None
        self._filament_multiview_current_slot = None
        self._filament_multiview_finished_consumed = False

        if xr is not None:
            if self._panorama_staging is not None:
                try:
                    self._panorama_staging.close()
                except Exception:
                    pass
                self._panorama_staging = None
            if self._panorama_swapchain is not None:
                try:
                    self._destroy_projection_swapchain(self._panorama_swapchain)
                except Exception:
                    pass
                self._panorama_swapchain = None
            for image in (self._vulkan_panorama_image, self._vulkan_panorama_staging):
                if image is not None:
                    try:
                        image.close()
                    except Exception:
                        pass
            self._vulkan_panorama_image = None
            self._vulkan_panorama_staging = None
            self._panorama_layer = None
            self._destroy_tool_quad_layers()
            self._destroy_quad_swapchains()
            for eye in reversed(self.swapchains):
                for resource in reversed(eye.resources):
                    try:
                        if self.vulkan is not None:
                            self.vulkan.unregister_external_image(resource)
                    except Exception:
                        pass
                try:
                    xr.destroy_swapchain(eye.handle)
                except Exception:
                    pass
            self.swapchains.clear()
            self._multiview_active = False

            for attr in (
                "_aim_space_l",
                "_aim_space_r",
                "_grip_space_l",
                "_grip_space_r",
            ):
                action_space = getattr(self, attr, None)
                if action_space is None:
                    continue
                try:
                    xr.destroy_space(action_space)
                except Exception:
                    pass
                setattr(self, attr, None)

            if self.reference_space is not None:
                try:
                    xr.destroy_space(self.reference_space)
                except Exception:
                    pass
                self.reference_space = None

            if self.session is not None:
                try:
                    xr.destroy_session(self.session)
                except Exception:
                    pass
                self.session = None
                self.session_running = False

        if xr is not None and self.instance is not None:
            if not vulkan_device_lost:
                # The XR instance still references the Vulkan device through
                # its graphics binding, so release it before closing Vulkan.
                # After device loss, skip xrDestroyInstance: VDXR can access
                # freed loader state and turn a recoverable error into an AV.
                try:
                    xr.destroy_instance(self.instance)
                except Exception:
                    pass
            self.instance = None

        # These diagnostic images own Vulkan allocations and must be released
        # while their device is still alive.
        for host_image in tuple(
            self._visual_regression_source_host_images.values()
        ) + tuple(self._visual_regression_projection_host_images.values()):
            try:
                host_image.close()
            except Exception:
                pass
        self._visual_regression_source_host_images.clear()
        self._visual_regression_projection_host_images.clear()
        self._visual_regression_capture_eyes.clear()
        self._visual_regression_capture_failed = False

        if self.vulkan is not None:
            try:
                self.vulkan.close()
            except Exception:
                pass
            self.vulkan = None
        elif self._provisional_vk_instance is not None:
            try:
                import vulkan as vk

                if self._provisional_vk_device is not None:
                    vk.vkDestroyDevice(self._provisional_vk_device, None)
                vk.vkDestroyInstance(self._provisional_vk_instance, None)
            except Exception:
                pass
        self._provisional_vk_device = None
        self._provisional_vk_instance = None

        self.system_id = None
        self.swapchain_format = None
        self._tool_quad_swapchain_format = None
        self._tool_quads_dead = False
        self._graphics_binding = None
        self._initialized = False
        self._last_screen_resolution_status = None
        self._pending_screen_resolution_log = False
        self._last_screen_resolution_log_t = 0.0
        self._last_screen_sampling_status = None
        self._pending_screen_sampling_plan = None
        self._last_screen_sampling_log_t = 0.0
        self._active_screen_sampling_plan = None
        self._last_runtime_output_conversion_error = None
        self._clear_presenter_commands()
        self._drop_output_frames()
        self._has_presented_frame = False
        self._last_quad_layers = []
        self._last_screen_quad_layers = []
        self._screen_quad_reprojection_active = False
        self._screen_quad_reprojection_frame_id = None
        self._screen_quad_reprojection_unavailable = False
        self._filament_semaphore_mismatch_logged = False
        self._source_frame_wait_logged = False
        self._accept_output = False
        self._filament_animation_origin = None
        self._profile_initial_head = None
        self._profile_space_applied = False
        self._profile_space_calibration_pass = 0
        self._profile_space_pose_in_reference = np.eye(4, dtype=np.float32)
        self._profile_reference_head_anchor = None
        self._profile_space_preserve_anchor = False
        self._profile_reference_space_change_ignored_logged = False
        self._profile_alignment_logged = False
        self._reference_space_type = None
        self._presenter_thread_id = None
        self._next_output_frame_id = 0

    def __enter__(self) -> "OpenXrVulkanPresenter":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _create_vulkan_objects(self, api_version: int) -> None:
        xr = self.xr
        import vulkan as vk

        self._vulkan_loader, self._vk_get_instance_proc_addr = _load_vulkan_proc_addr(xr)
        platform = _openxr_platform_module(xr)

        app_info = vk.VkApplicationInfo(
            sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=self.config.application_name,
            applicationVersion=1,
            pEngineName="D2S",
            engineVersion=1,
            apiVersion=int(api_version),
        )
        instance_create_info = vk.VkInstanceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pApplicationInfo=app_info,
        )
        xr_instance, vulkan_result = xr.create_vulkan_instance_khr(
            self.instance,
            xr.VulkanInstanceCreateInfoKHR(
                system_id=self.system_id,
                pfn_get_instance_proc_addr=self._vk_get_instance_proc_addr,
                vulkan_create_info=_cffi_struct_pointer(
                    vk, instance_create_info, platform.VkInstanceCreateInfo
                ),
            ),
        )
        _check_vulkan_result(vulkan_result, "xrCreateVulkanInstanceKHR")
        vk_instance = _ctypes_handle_to_cffi(vk, "VkInstance", xr_instance)
        self._provisional_vk_instance = vk_instance

        xr_physical_device = xr.get_vulkan_graphics_device2_khr(
            self.instance,
            xr.VulkanGraphicsDeviceGetInfoKHR(
                system_id=self.system_id,
                vulkan_instance=xr_instance,
            ),
        )
        vk_physical_device = _ctypes_handle_to_cffi(
            vk, "VkPhysicalDevice", xr_physical_device
        )
        queue_family_index = find_graphics_queue_family(vk, vk_physical_device)
        try:
            timeline_features, synchronization2_enabled = _require_timeline_semaphore_features(
                vk, vk_physical_device, require_multiview=True
            )
        except VulkanCapabilityError as exc:
            raise OpenXrVulkanUnavailableError(str(exc)) from exc
        queue_family_properties = vk.vkGetPhysicalDeviceQueueFamilyProperties(
            vk_physical_device
        )
        available_queue_count = int(
            queue_family_properties[queue_family_index].queueCount
        )
        requested_queue_count = 2 if available_queue_count >= 2 else 1
        queue_info = vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=queue_family_index,
            queueCount=requested_queue_count,
            pQueuePriorities=[1.0, 0.5][:requested_queue_count],
        )
        # XR_KHR_vulkan_enable2 does not expose xrGetVulkanDeviceExtensionsKHR.
        # Device extensions are selected from the application's Vulkan resource
        # requirements and validated against the runtime-selected physical device.
        external_extensions = VulkanExportableImage.required_device_extensions()
        available_extensions = {
            _decode_name(item.extensionName)
            for item in vk.vkEnumerateDeviceExtensionProperties(vk_physical_device, None)
        }
        missing_extensions = [
            name for name in external_extensions if name not in available_extensions
        ]
        if missing_extensions:
            raise OpenXrVulkanUnavailableError(
                "Vulkan external-memory extensions are unavailable: "
                + ", ".join(missing_extensions)
            )
        optional_external_semaphore = (
            VulkanExportableImage.optional_external_semaphore_extensions()
        )
        enabled_optional = (
            optional_external_semaphore
            if optional_external_semaphore
            and all(name in available_extensions for name in optional_external_semaphore)
            else ()
        )
        device_extensions = tuple(
            dict.fromkeys((*external_extensions, *enabled_optional))
        )
        sampler_anisotropy_enabled = physical_device_supports_sampler_anisotropy(
            vk, vk_physical_device
        )
        enabled_core_features = None
        if sampler_anisotropy_enabled:
            enabled_core_features = vk.VkPhysicalDeviceFeatures(
                samplerAnisotropy=vk.VK_TRUE
            )
        device_create_info = vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext=timeline_features,
            pEnabledFeatures=enabled_core_features,
            queueCreateInfoCount=1,
            pQueueCreateInfos=[queue_info],
            enabledExtensionCount=len(device_extensions),
            ppEnabledExtensionNames=list(device_extensions),
        )
        xr_device, vulkan_result = xr.create_vulkan_device_khr(
            self.instance,
            xr.VulkanDeviceCreateInfoKHR(
                system_id=self.system_id,
                pfn_get_instance_proc_addr=self._vk_get_instance_proc_addr,
                vulkan_physical_device=xr_physical_device,
                vulkan_create_info=_cffi_struct_pointer(
                    vk, device_create_info, platform.VkDeviceCreateInfo
                ),
            ),
        )
        _check_vulkan_result(vulkan_result, "xrCreateVulkanDeviceKHR")
        vk_device = _ctypes_handle_to_cffi(vk, "VkDevice", xr_device)
        self._provisional_vk_device = vk_device
        frame_context_count = int(
            _env_number("D2S_OPENXR_VULKAN_FRAME_CONTEXTS", 9, minimum=3.0)
        )
        self.vulkan = VulkanContext.adopt(
            instance=vk_instance,
            physical_device=vk_physical_device,
            device=vk_device,
            queue_family_index=queue_family_index,
            owns_instance=True,
            owns_device=True,
            timeline_semaphore_enabled=True,
            synchronization2_enabled=synchronization2_enabled,
            sampler_anisotropy_enabled=sampler_anisotropy_enabled,
            compute_queue_index=1 if requested_queue_count >= 2 else 0,
            # Projection may submit screen, Glow and controller-depth work in
            # one XR frame. Keep enough command slots for all three swapchain
            # images so a later pass does not immediately wait on an earlier
            # pass from the preceding frame.
            frame_context_count=frame_context_count,
        )
        print(
            "[OpenXRViewer] Vulkan queue topology: "
            f"graphics=family{queue_family_index}/queue0 "
            f"glow_compute=family{queue_family_index}/queue"
            f"{1 if requested_queue_count >= 2 else 0} "
            f"async={requested_queue_count >= 2} "
            f"frame_contexts={frame_context_count}",
            flush=True,
        )
        self._provisional_vk_device = None
        self._provisional_vk_instance = None
        self._graphics_binding = xr.GraphicsBindingVulkan2KHR(
            instance=xr_instance,
            physical_device=xr_physical_device,
            device=xr_device,
            queue_family_index=queue_family_index,
            queue_index=0,
        )
    def _prewarm_vulkan_glow_source(self) -> None:
        """Warm ROCm Glow after the XR session exists and only when enabled."""
        self._prewarmed_glow_backend = None
        vulkan_compute_glow = bool(
            os.environ.get("D2S_ROCM_GLOW_VULKAN_COMPUTE", "1").strip().lower()
            not in {"0", "false", "off", "no", "disabled"}
            and int(getattr(self.vulkan, "compute_queue_index", 0) or 0) != 0
        )
        if not vulkan_compute_glow:
            return
        if self._configured_filament_glow_mode() == "off":
            print(
                "[OpenXRViewer] ROCm Vulkan compute glow pre-warm skipped: "
                "configured mode off",
                flush=True,
            )
            return
        try:
            import torch

            if getattr(torch.version, "hip", None):
                from stereo_runtime.vulkan_glow_source import (
                    VulkanGlowSourceComputeBackend,
                )

                prewarm_backend = VulkanGlowSourceComputeBackend(self.vulkan)
                self._prewarmed_glow_backend = prewarm_backend
                warm = torch.zeros(
                    (1, 3, 288, 512), dtype=torch.float32, device="cuda"
                )
                prewarm_backend.submit(
                    warm,
                    mode="glow",
                    screen_light_only=False,
                    temporal_smoothing_seconds=1.0,
                )
                prewarm_backend.acquire(0)
                prewarm_backend.release_frame(0)
                # Prewarming only initializes the GPU producer. It must
                # not change the user's visual effect state: HDR and
                # Default both start with Glow Off unless the profile,
                # environment override, or user explicitly enables it.
                print(
                    "[OpenXRViewer] ROCm Vulkan compute glow pre-warmed; "
                    "Filament glow state preserved",
                    flush=True,
                )
        except Exception as exc:
            prewarm_backend = self._prewarmed_glow_backend
            if prewarm_backend is not None:
                try:
                    prewarm_backend.close()
                except Exception:
                    pass
            self._prewarmed_glow_backend = None
            print(
                "[OpenXRViewer] ROCm Vulkan glow pre-warm skipped: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def _create_session_and_swapchains(self) -> None:
        xr = self.xr
        vk = self.vulkan.vk
        self._view_configuration_type = xr.ViewConfigurationType.PRIMARY_STEREO
        self._environment_blend_mode = xr.EnvironmentBlendMode.OPAQUE
        self.session = xr.create_session(
            self.instance,
            xr.SessionCreateInfo(
                system_id=self.system_id,
                next=ctypes.cast(
                    ctypes.pointer(self._graphics_binding), ctypes.c_void_p
                ),
            ),
        )
        available_spaces = xr.enumerate_reference_spaces(self.session)
        self._reference_space_type = (
            xr.ReferenceSpaceType.STAGE
            if xr.ReferenceSpaceType.STAGE in available_spaces
            else xr.ReferenceSpaceType.LOCAL
        )
        self.reference_space = xr.create_reference_space(
            self.session,
            xr.ReferenceSpaceCreateInfo(
                reference_space_type=self._reference_space_type
            ),
        )
        print(
            f"[OpenXRViewer] Reference space selected: "
            f"{getattr(self._reference_space_type, 'name', self._reference_space_type)}",
            flush=True,
        )
        formats = list(xr.enumerate_swapchain_formats(self.session))
        self.swapchain_format = _select_swapchain_format(
            vk, formats, self.config.swapchain_color_mode
        )
        print(
            "OpenXR swapchain color mode: "
            f"requested={self.config.swapchain_color_mode} "
            f"selected={_vulkan_format_name(vk, self.swapchain_format)} "
            f"format={self.swapchain_format}",
            flush=True,
        )
        view_configs = xr.enumerate_view_configuration_views(
            self.instance, self.system_id, self._view_configuration_type
        )
        if len(view_configs) < 2:
            raise OpenXrVulkanUnavailableError(
                f"PRIMARY_STEREO returned {len(view_configs)} view(s)"
            )

        self._view_configuration_views = tuple(view_configs[:2])
        self._create_projection_swapchains_for_scale(self._openxr_render_scale)

    def _ensure_vulkan_projection_screen_pass(self, *, enable_panorama: bool) -> None:
        """Keep projection pipeline creation outside the active XR frame."""
        panorama_required = bool(enable_panorama and self._is_rocm_backend())
        if self._vulkan_projection_screen_pass is not None:
            if enable_panorama and not getattr(
                self._vulkan_projection_screen_pass, "panorama_enabled", False
            ):
                if self.vulkan is None or self.swapchain_format is None:
                    return
                replacement = VulkanProjectionScreenPass(
                    self.vulkan,
                    int(self.swapchain_format),
                    enable_panorama=True,
                    panorama_required=panorama_required,
                )
                previous = self._vulkan_projection_screen_pass
                self._vulkan_projection_screen_pass = replacement
                previous.close()
            return
        if self.vulkan is None or self.swapchain_format is None:
            return
        self._vulkan_projection_screen_pass = VulkanProjectionScreenPass(
            self.vulkan,
            int(self.swapchain_format),
            enable_panorama=bool(enable_panorama),
            panorama_required=panorama_required,
        )

    def _create_projection_swapchains_for_scale(self, render_scale: float) -> None:
        view_configs = self._view_configuration_views
        if len(view_configs) < 2:
            raise OpenXrVulkanUnavailableError(
                "PRIMARY_STEREO view configuration is unavailable"
            )
        eye_extents = []
        for view_config in view_configs[:2]:
            width = _scaled_dimension(
                view_config.recommended_image_rect_width,
                view_config.max_image_rect_width,
                render_scale,
            )
            height = _scaled_dimension(
                view_config.recommended_image_rect_height,
                view_config.max_image_rect_height,
                render_scale,
            )
            eye_extents.append((width, height))
        self._openxr_runtime_capped = any(
            int(round(float(view_config.recommended_image_rect_width) * float(render_scale)))
            > int(view_config.max_image_rect_width)
            or int(round(float(view_config.recommended_image_rect_height) * float(render_scale)))
            > int(view_config.max_image_rect_height)
            for view_config in view_configs[:2]
        )
        self._single_sbs_eye_extents = (eye_extents[0], eye_extents[1])
        single_sbs = bool(
            self._single_sbs_projection_requested
            and not self._projection_array_eye_diagnostic
            and not self._vulkan_multiview_eye_diagnostic
            and eye_extents[0] == eye_extents[1]
        )
        if self._single_sbs_projection_requested and not single_sbs:
            self._single_sbs_projection_fallback_reason = (
                "eye extents differ or a Projection diagnostic is active"
            )
        if (
            self._projection_array_eye_diagnostic
            or self._vulkan_multiview_eye_diagnostic
        ):
            if eye_extents[0] != eye_extents[1]:
                raise OpenXrVulkanUnavailableError(
                    "Projection array diagnostic requires equal eye extents: "
                    f"left={eye_extents[0]} right={eye_extents[1]}"
                )
            width, height = eye_extents[0]
            self.swapchains.append(
                self._create_projection_swapchain(width, height, array_size=2)
            )
            if self._vulkan_multiview_eye_diagnostic:
                self._multiview_active = True
            print(
                "[OpenXRViewer] Layered Projection diagnostic created: "
                f"array_size=2 extent={width}x{height}",
                flush=True,
            )
        elif single_sbs:
            width, height = eye_extents[0]
            try:
                swapchain = self._create_projection_swapchain(
                    width * 2, height, array_size=1
                )
                swapchain.sbs_split = True
                self.swapchains.append(swapchain)
                self._single_sbs_projection_active = True
                # Filament's controller overlay renders one full swapchain
                # extent. In the single-SBS layout that would stretch one eye's
                # controllers across both halves. Use the independent Vulkan
                # controller proxy, which has a real per-eye composition layer.
                self._vulkan_controller_proxy_enabled = True
                print(
                    "[OpenXRViewer] Single-SBS Projection created: "
                    f"array_size=1 extent={width * 2}x{height} eye={width}x{height}",
                    flush=True,
                )
                print(
                    "[OpenXRViewer] Single-SBS controller isolation active: "
                    "Vulkan controller proxy",
                    flush=True,
                )
            except Exception as exc:
                self._single_sbs_projection_active = False
                self._single_sbs_projection_fallback_reason = (
                    f"swapchain creation failed: {type(exc).__name__}"
                )
                print(
                    "[OpenXRViewer] Single-SBS Projection fallback: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                for width, height in eye_extents:
                    self.swapchains.append(
                        self._create_projection_swapchain(width, height)
                    )
        else:
            for width, height in eye_extents:
                self.swapchains.append(
                    self._create_projection_swapchain(width, height)
                )
        if self._vulkan_controller_proxy_enabled:
            try:
                self._vulkan_controller_proxy_swapchains = [
                    self._create_projection_swapchain(width, height)
                    for width, height in eye_extents
                ]
            except Exception as exc:
                for eye in reversed(self._vulkan_controller_proxy_swapchains):
                    self._destroy_projection_swapchain(eye)
                self._vulkan_controller_proxy_swapchains.clear()
                if self._single_sbs_projection_active and self._fallback_single_sbs_projection(
                    "Vulkan controller proxy swapchains unavailable: "
                    f"{type(exc).__name__}"
                ):
                    self._vulkan_controller_proxy_enabled = False
                else:
                    raise
        # Only create the optional panorama pipeline for a selected panorama.
        # ROCm still requires the Vulkan implementation even when the runtime
        # advertises native equirect support; Default has no panorama asset.
        self._ensure_vulkan_projection_screen_pass(
            enable_panorama=(
                bool(self.config.filament_panorama_path)
                and (
                    self._is_rocm_backend()
                    or not self._openxr_equirect_supported
                )
            )
        )
        self._publish_projection_layout_metrics()

    def _publish_projection_layout_metrics(self) -> None:
        if self._on_breakdown_set_latest is None:
            return
        self._on_breakdown_set_latest(
            "openxr_projection_layout",
            "single_sbs" if self._single_sbs_projection_active else "per_eye",
        )
        self._on_breakdown_set_latest(
            "openxr_projection_swapchain_count", len(self.swapchains)
        )
        self._on_breakdown_set_latest(
            "openxr_projection_array_size",
            int(self.swapchains[0].array_size) if len(self.swapchains) == 1 else 1,
        )
        self._on_breakdown_set_latest(
            "openxr_projection_single_sbs_requested",
            self._single_sbs_projection_requested,
        )
        self._on_breakdown_set_latest(
            "openxr_projection_single_sbs_fallback_reason",
            self._single_sbs_projection_fallback_reason,
        )

    def _fallback_single_sbs_projection(self, reason: str) -> bool:
        """Replace the experimental single-SBS target before the first frame."""
        if not self._single_sbs_projection_active:
            return False
        eye_extents = self._single_sbs_eye_extents
        if eye_extents is None or len(self.swapchains) != 1:
            return False
        if self.vulkan is not None:
            self.vulkan.wait_idle()
        for eye in reversed(self.swapchains):
            self._destroy_projection_swapchain(eye)
        self.swapchains.clear()
        self._single_sbs_projection_active = False
        self._single_sbs_projection_fallback_reason = reason
        for width, height in eye_extents:
            self.swapchains.append(
                self._create_projection_swapchain(width, height)
            )
        print(
            "[OpenXRViewer] Single-SBS Projection fallback before first frame: "
            f"{reason}; using per-eye swapchains",
            flush=True,
        )
        self._publish_projection_layout_metrics()
        return True

    def _tool_quad_pool_size(self) -> tuple[int, int]:
        """Return the fixed canvas used by pre-created tool quads."""
        try:
            width = int(os.environ.get("D2S_OPENXR_TOOL_QUAD_POOL_WIDTH", 1024))
            height = int(os.environ.get("D2S_OPENXR_TOOL_QUAD_POOL_HEIGHT", 1024))
        except (TypeError, ValueError):
            width, height = 1024, 1024
        return max(256, width), max(256, height)

    @staticmethod
    def _tool_quad_precreate_size(
        key: str, pool_size: tuple[int, int]
    ) -> tuple[int, int]:
        """Return a VDXR-safe startup canvas for each known overlay."""
        if key == "screen_crop_handles":
            atlas_height, atlas_width = crop_handles_rgba().shape[:2]
            return atlas_width, atlas_height
        if key in _WINDOW_CURSOR_QUAD_KEYS:
            return 64, 64
        minimum_sizes = {
            # The proxy callout is a 2048x1536 RGBA texture and is used when
            # ROCm isolation replaces the Filament controller model with
            # Vulkan cubes.
            "controller_proxy_callout": (2048, 1536),
            # These two MSDF panels are taller/wider than the legacy 1K pool
            # for the complete Chinese and English operation rows.
            "screen_help": (1280, 1536),
            "hand_help": (2048, 768),
            "media_bar": MEDIA_BAR_TEXTURE_SIZE,
            "media_browser": MEDIA_BROWSER_TEXTURE_SIZE,
        }
        minimum = minimum_sizes.get(key, pool_size)
        return max(pool_size[0], minimum[0]), max(pool_size[1], minimum[1])

    def _precreate_tool_quad_swapchains(
        self, *, keys_override: tuple[str, ...] | None = None
    ) -> None:
        """Create reusable tool-quad swapchains before the frame loop starts."""
        if self.xr is None or self.session is None or self.vulkan is None:
            return
        if _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS"):
            return
        if keys_override is not None:
            keys = list(keys_override)
        elif self._tool_quads_disabled():
            # VDXR rejects mid-frame swapchain creation. Reserve only the
            # controller help layers it is safe to expose in its isolated
            # ROCm path; explicit full isolation above still creates none.
            keys = ["hand_help", "screen_crop_handles"]
            if self._vulkan_controller_proxy_enabled or self._controller_guide_quad_fallback:
                keys.append("controller_proxy_callout")
        else:
            keys = [
                "screen_osd",
                "screen_crop_handles",
                "depth_osd",
                "screen_fps",
                "hand_fps",
                "hand_help",
                "screen_help",
                "aperture",
                "keyboard",
                "settings_menu",
                "media_bar",
                "media_browser",
                "controller_proxy_callout",
                "laser_cursor_0",
                "laser_cursor_1",
            ]
        pool_size = self._tool_quad_pool_size()
        format_value = self._tool_quad_format()
        created = 0
        for key in keys:
            if key in self._overlay_quad_entries:
                continue
            swapchain_size = self._tool_quad_precreate_size(key, pool_size)
            swapchain = None
            try:
                swapchain = self.xr.create_swapchain(
                    self.session,
                    self.xr.SwapchainCreateInfo(
                        # SAMPLED_BIT required: the compositor samples quad-layer
                        # images (OpenXR usage contract).
                        usage_flags=(
                            self.xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
                            | self.xr.SwapchainUsageFlags.SAMPLED_BIT
                            | self.xr.SwapchainUsageFlags.TRANSFER_DST_BIT
                        ),
                        format=format_value,
                        sample_count=1,
                        width=swapchain_size[0],
                        height=swapchain_size[1],
                        face_count=1,
                        array_size=1,
                        mip_count=1,
                    ),
                )
                images = list(
                    self.xr.enumerate_swapchain_images(
                        swapchain, self.xr.SwapchainImageVulkan2KHR
                    )
                )
                self._overlay_quad_entries[key] = {
                    "swapchain": swapchain,
                    "size": swapchain_size,
                    "swap_size": swapchain_size,
                    "format": format_value,
                    "resources": self._register_swapchain_images(
                        images, swapchain_size[0], swapchain_size[1], format_value
                    ),
                    "staging": None,
                    "image_index": None,
                    "content": None,
                    "pooled": True,
                    "content_size": None,
                }
                created += 1
            except Exception as exc:
                if swapchain is not None:
                    try:
                        self.xr.destroy_swapchain(swapchain)
                    except Exception:
                        pass
                print(
                    f"[OpenXRViewer] pooled tool-quad swapchain '{key}' failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                self._tool_quads_dead = True
                break
        print(
            "[OpenXRViewer] pooled tool-quad swapchains: "
            f"created={created} size={pool_size[0]}x{pool_size[1]} "
            f"fmt={format_value} dead={self._tool_quads_dead}",
            flush=True,
        )


    def _release_projection_render_targets(self) -> None:
        if self.vulkan is None:
            return
        self.vulkan.wait_idle()
        # Cached composition layers retain raw OpenXR swapchain handles. A
        # render-scale rebuild destroys those handles, so invalidate the
        # cached layers before the next frame can submit them.
        self._invalidate_cached_composition_layers()
        self._single_sbs_projection_active = False
        self._destroy_quad_swapchains()
        if self.filament_bridge is not None:
            self.filament_bridge.close()
            self.filament_bridge = None
        if self._controller_composition_swapchain is not None:
            self._destroy_projection_swapchain(
                self._controller_composition_swapchain
            )
            self._controller_composition_swapchain = None
        for eye in reversed(self._vulkan_controller_proxy_swapchains):
            self._destroy_projection_swapchain(eye)
        self._vulkan_controller_proxy_swapchains.clear()
        for attachment in self._filament_depth_attachments:
            attachment.close()
        self._filament_depth_attachments.clear()
        self._filament_depth_attachments_bound = False
        for image in self._filament_multiview_hdr_images:
            image.close()
        self._filament_multiview_hdr_images.clear()
        for semaphore in self._filament_multiview_ready_semaphores:
            self.vulkan.vk.vkDestroySemaphore(self.vulkan.device, semaphore, None)
        self._filament_multiview_ready_semaphores.clear()
        self._filament_multiview_slot_timelines.clear()
        self._filament_multiview_current = None
        self._filament_multiview_current_slot = None
        self._filament_multiview_finished_consumed = False
        self._multiview_active = False
        if self._vulkan_projection_screen_pass is not None:
            self._vulkan_projection_screen_pass.close()
            self._vulkan_projection_screen_pass = None
        if self._vulkan_multiview_diagnostic_pass is not None:
            self._vulkan_multiview_diagnostic_pass.close()
            self._vulkan_multiview_diagnostic_pass = None
        for eye in reversed(self.swapchains):
            self._destroy_projection_swapchain(eye)
        self.swapchains.clear()

    def _apply_pending_openxr_render_scale(self) -> None:
        requested = self._pending_openxr_render_scale
        if requested is None:
            return
        requested = max(
            OPENXR_RENDER_SCALE_MIN,
            min(OPENXR_RENDER_SCALE_MAX, float(requested)),
        )
        if self._openxr_render_scale_auto:
            requested = min(requested, self._recommended_openxr_render_scale())
        self._pending_openxr_render_scale = None
        if abs(requested - self._openxr_render_scale) < 1e-6:
            return
        previous = self._openxr_render_scale
        try:
            self._release_projection_render_targets()
            self._create_projection_swapchains_for_scale(requested)
            self._openxr_render_scale = requested
            self._settings_menu_values["openxr_render_scale"] = requested
            self._last_vulkan_projection_composer_status = None
            self._initialize_filament_bridges()
            extents = self._projection_eye_extents()
            print(
                "[OpenXRViewer] Projection render scale rebuilt: "
                f"scale={requested:.2f} extents={extents} "
                f"runtime_capped={self._openxr_runtime_capped}",
                flush=True,
            )
        except Exception as exc:
            print(
                "[OpenXRViewer] Projection render scale rebuild failed: "
                f"requested={requested:.2f} {type(exc).__name__}: {exc}",
                flush=True,
            )
            self._release_projection_render_targets()
            self._create_projection_swapchains_for_scale(previous)
            self._openxr_render_scale = previous
            self._settings_menu_values["openxr_render_scale"] = previous
            self._initialize_filament_bridges()

    def _create_projection_swapchain(
        self, width: int, height: int, *, array_size: int = 1,
        sampled: bool = False,
    ) -> _EyeSwapchain:
        xr = self.xr
        usage_flags = (
            xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
            | xr.SwapchainUsageFlags.TRANSFER_DST_BIT
        )
        if sampled:
            usage_flags |= xr.SwapchainUsageFlags.SAMPLED_BIT
        if self._preview_queue is not None or (self._filament_multiview_layer_readback_requested and array_size >= 2):
            usage_flags |= xr.SwapchainUsageFlags.TRANSFER_SRC_BIT
        create_info = xr.SwapchainCreateInfo(
            usage_flags=usage_flags,
            format=self.swapchain_format,
            sample_count=1,
            width=width,
            height=height,
            face_count=1,
            array_size=array_size,
            mip_count=1,
        )
        try:
            handle = xr.create_swapchain(self.session, create_info)
        except xr.exception.RuntimeFailureError as exc:
            print(
                "[OpenXRViewer] xrCreateSwapchain failed once; retrying: "
                f"{exc}",
                flush=True,
            )
            handle = xr.create_swapchain(self.session, create_info)
        images = list(
            xr.enumerate_swapchain_images(handle, xr.SwapchainImageVulkan2KHR)
        )
        if not images:
            xr.destroy_swapchain(handle)
            raise OpenXrVulkanUnavailableError(
                "OpenXR runtime returned an empty Vulkan swapchain"
            )
        return _EyeSwapchain(
            handle=handle,
            images=images,
            width=width,
            height=height,
            resources=self._register_swapchain_images(images, width, height),
            array_size=array_size,
        )

    def _prepare_panorama_layer(self) -> Any | None:
        """Upload the selected equirectangular environment once and expose it as a background layer."""
        if (
            not self.config.filament_panorama_path
            or self._panorama_failed
            or not self._openxr_equirect_supported
        ):
            if (
                self.config.filament_panorama_path
                and not self._openxr_equirect_supported
                and not self._panorama_skip_logged
            ):
                print(
                    "[OpenXRViewer] HDR panorama deferred: runtime lacks "
                    "XR_KHR_composition_layer_equirect2; Vulkan projection "
                    "equirect pass required",
                    flush=True,
                )
                self._panorama_skip_logged = True
            return None
        if self._panorama_layer is not None:
            return self._panorama_layer
        path = Path(self.config.filament_panorama_path)
        try:
            import imageio.v2 as imageio
            # Keep startup bounded: the packaged 10k HDRs are reduced before
            # any Vulkan allocation, avoiding a multi-hundred-MB upload on the
            # XR presenter thread.
            raw_image = np.asarray(imageio.imread(path))
            raw_dtype = raw_image.dtype
            is_float_image = raw_image.dtype.kind == "f"
            image = np.asarray(raw_image, dtype=np.float32)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            if image.shape[-1] > 3:
                image = image[..., :3]
            if is_float_image:
                image = np.maximum(image, 0.0)
                image = image / (1.0 + image)
                image = np.power(np.clip(image, 0.0, 1.0), 1.0 / 2.2)
            elif raw_image.dtype.itemsize > 1:
                image = image / float(np.iinfo(raw_image.dtype).max)
            if raw_dtype.kind == "u" and raw_dtype.itemsize == 1:
                image = np.asarray(np.clip(image, 0.0, 255.0), dtype=np.uint8)
            else:
                image = np.asarray(np.clip(image * 255.0, 0.0, 255.0), dtype=np.uint8)
            image = np.concatenate(
                (image, np.full((*image.shape[:2], 1), 255, dtype=np.uint8)), axis=2
            )
            height, width = image.shape[:2]
            if max(width, height) > 1024:
                scale = 1024.0 / max(width, height)
                width = max(1, int(round(width * scale)))
                height = max(1, int(round(height * scale)))
                from PIL import Image
                image = np.asarray(
                    Image.fromarray(image, "RGBA").resize((width, height), Image.Resampling.BILINEAR)
                )
            if self._panorama_layer is not None and self._panorama_size == (width, height):
                return self._panorama_layer
            if self._panorama_swapchain is not None:
                self._destroy_projection_swapchain(self._panorama_swapchain)
            self._panorama_staging = VulkanHostImage(
                self.vulkan, width, height, format=int(self.swapchain_format),
                label="openxr-panorama-hdr",
            )
            self._panorama_staging.upload(image)
            self._panorama_swapchain = self._create_projection_swapchain(width, height)
            with _acquired_swapchain_image(self.xr, self._panorama_swapchain) as index:
                upload_timeline = self.vulkan.copy_image(
                    self._panorama_staging.resource,
                    self._panorama_swapchain.resources[index],
                )
                self.vulkan.wait_for_timeline(upload_timeline)
            self._panorama_size = (width, height)
            sub_image = self.xr.SwapchainSubImage(
                swapchain=self._panorama_swapchain.handle,
                image_rect=self.xr.Rect2Di(
                    offset=self.xr.Offset2Di(x=0, y=0),
                    extent=self.xr.Extent2Di(width=width, height=height),
                ),
                image_array_index=0,
            )
            if self._openxr_equirect_supported:
                self._panorama_layer = self.xr.CompositionLayerEquirect2KHR(
                    space=self.reference_space, sub_image=sub_image,
                    pose=self.xr.Posef(), radius=0.0,
                    central_horizontal_angle=float(math.tau),
                    upper_vertical_angle=float(math.pi * 0.5),
                    lower_vertical_angle=float(-math.pi * 0.5),
                )
            else:
                # A flat Quad is not a valid panorama fallback: it is not
                # head-locked, can occlude the SBS screen, and caused expensive
                # per-session uploads without producing a visible HDR room.
                # Leave the projection path untouched until the Vulkan
                # equirect pass is available.
                self._panorama_failed = True
                if not self._panorama_skip_logged:
                    print(
                        "[OpenXRViewer] HDR panorama deferred: runtime lacks "
                        "XR_KHR_composition_layer_equirect2; Vulkan projection "
                        "equirect pass required",
                        flush=True,
                    )
                    self._panorama_skip_logged = True
                return None
            print(
                f"[OpenXRViewer] HDR panorama background active: {path} ({width}x{height})",
                flush=True,
            )
            return self._panorama_layer
        except Exception as exc:
            self._panorama_failed = True
            print(f"[OpenXRViewer] HDR panorama background unavailable: {type(exc).__name__}: {exc}", flush=True)
            return None

    def _ensure_vulkan_panorama_source(self):
        """Upload the selected panorama once for the Vulkan Projection background pass."""
        projection_pass = self._vulkan_projection_screen_pass
        if self._vulkan_panorama_image is not None:
            return self._vulkan_panorama_image.resource
        path_value = self.config.filament_panorama_path
        if (
            not path_value
            or self.vulkan is None
            or projection_pass is None
            or getattr(projection_pass, "panorama_pipeline", None) is None
        ):
            return None
        try:
            import imageio.v2 as imageio
            raw = np.asarray(imageio.imread(path_value))
            if raw.ndim == 2:
                raw = np.repeat(raw[..., None], 3, axis=2)
            raw = raw[..., :3]
            if raw.dtype.kind == "f":
                raw = np.clip(raw / (1.0 + np.maximum(raw, 0.0)), 0.0, 1.0) * 255.0
            elif raw.dtype.itemsize > 1:
                raw = raw.astype(np.float32) / float(np.iinfo(raw.dtype).max) * 255.0
            rgba = np.concatenate((np.asarray(np.clip(raw, 0, 255), dtype=np.uint8),
                                   np.full((*raw.shape[:2], 1), 255, dtype=np.uint8)), axis=2)
            source_h, source_w = rgba.shape[:2]
            h, w = source_h, source_w
            device_limit = int(
                self.vulkan.vk.vkGetPhysicalDeviceProperties(
                    self.vulkan.physical_device
                ).limits.maxImageDimension2D
            )
            if w > device_limit or h > device_limit:
                raise RuntimeError(
                    "panorama source exceeds Vulkan maxImageDimension2D: "
                    f"source={w}x{h} device_limit={device_limit}"
                )
            if max(w, h) > _VULKAN_PANORAMA_MAX_SIDE:
                scale = _VULKAN_PANORAMA_MAX_SIDE / float(max(w, h))
                w = max(1, int(round(w * scale)))
                h = max(1, int(round(h * scale)))
                from PIL import Image

                rgba = np.asarray(
                    Image.fromarray(rgba, "RGBA").resize(
                        (w, h), Image.Resampling.BILINEAR
                    ),
                    dtype=np.uint8,
                )
            fmt = int(self.swapchain_format)
            self._vulkan_panorama_staging = VulkanHostImage(self.vulkan, w, h, format=fmt, label="panorama-staging")
            self._vulkan_panorama_staging.upload(rgba)
            self._vulkan_panorama_image = VulkanTransientImage(self.vulkan, w, h, format=fmt, label="panorama-source")
            timeline = self.vulkan.copy_image(self._vulkan_panorama_staging.resource, self._vulkan_panorama_image.resource)
            self.vulkan.wait_for_timeline(timeline)
            # The copy is complete before this point; keeping the full upload
            # staging image alive needlessly doubles the HDR allocation.
            self._vulkan_panorama_staging.close()
            self._vulkan_panorama_staging = None
            print(
                "[OpenXRViewer] Vulkan HDR panorama source uploaded: "
                f"source={source_w}x{source_h} uploaded={w}x{h} "
                f"scale={w / source_w:.2f}",
                flush=True,
            )
            return self._vulkan_panorama_image.resource
        except Exception as exc:
            self._panorama_failed = True
            print(f"[OpenXRViewer] Vulkan HDR panorama upload failed: {type(exc).__name__}: {exc}", flush=True)
            return None

    def _panorama_push_constants(self, view: Any) -> bytes:
        # Pass the OpenXR orientation and FOV directly. This avoids all CPU /
        # GLSL matrix-major and projection-sign conventions: the vertex shader
        # builds a view ray and rotates it into the stable reference space.
        orientation = np.asarray((
            float(view.pose.orientation.x),
            float(view.pose.orientation.y),
            float(view.pose.orientation.z),
            float(view.pose.orientation.w),
        ), dtype=np.float64)
        length = float(np.linalg.norm(orientation))
        if not math.isfinite(length) or length <= 1e-8:
            orientation = np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
        else:
            orientation /= length
        initial = getattr(self, "_panorama_initial_orientation", None)
        if initial is None:
            self._panorama_initial_orientation = orientation.copy()
            self._panorama_initial_center_uv = self._panorama_center_uv(
                view.fov, orientation
            )
            initial_uv = self._panorama_initial_center_uv
            print(
                "[OpenXRViewer] Vulkan panorama initial tracking: "
                f"q=({orientation[0]:+.4f},{orientation[1]:+.4f},"
                f"{orientation[2]:+.4f},{orientation[3]:+.4f}) "
                f"center_uv=({initial_uv[0]:.4f},{initial_uv[1]:.4f})",
                flush=True,
            )
        elif not getattr(self, "_panorama_live_rotation_logged", False):
            dot = min(1.0, max(-1.0, abs(float(np.dot(initial, orientation)))))
            delta_degrees = math.degrees(2.0 * math.acos(dot))
            if delta_degrees >= 3.0:
                self._panorama_live_rotation_logged = True
                center_uv = self._panorama_center_uv(view.fov, orientation)
                initial_uv = self._panorama_initial_center_uv
                delta_u = ((center_uv[0] - initial_uv[0] + 0.5) % 1.0) - 0.5
                print(
                    "[OpenXRViewer] Vulkan panorama live head rotation: "
                    f"delta={delta_degrees:.1f}deg "
                    f"q=({orientation[0]:+.4f},{orientation[1]:+.4f},"
                    f"{orientation[2]:+.4f},{orientation[3]:+.4f}) "
                    f"center_uv=({center_uv[0]:.4f},{center_uv[1]:.4f}) "
                    f"uv_delta=({delta_u:+.4f},"
                    f"{center_uv[1] - initial_uv[1]:+.4f})",
                    flush=True,
                )
        values = np.asarray((
            math.tan(float(view.fov.angle_left)),
            math.tan(float(view.fov.angle_right)),
            math.tan(float(view.fov.angle_down)),
            math.tan(float(view.fov.angle_up)),
            *orientation,
        ), dtype="<f4")
        if not getattr(self, "_panorama_rotation_only_logged", False):
            self._panorama_rotation_only_logged = True
            print(
                "[OpenXRViewer] Vulkan panorama mode: world-locked "
                "direct-fov + OpenXR-orientation",
                flush=True,
            )
        return values.tobytes()

    @staticmethod
    def _panorama_center_uv(fov: Any, orientation: np.ndarray) -> tuple[float, float]:
        view_direction = np.asarray((
            0.5 * (
                math.tan(float(fov.angle_left))
                + math.tan(float(fov.angle_right))
            ),
            0.5 * (
                math.tan(float(fov.angle_down))
                + math.tan(float(fov.angle_up))
            ),
            -1.0,
        ), dtype=np.float64)
        x, y, z, w = (float(value) for value in orientation)
        q = np.asarray((x, y, z), dtype=np.float64)
        world_direction = view_direction + 2.0 * np.cross(
            q, np.cross(q, view_direction) + w * view_direction
        )
        world_direction /= max(float(np.linalg.norm(world_direction)), 1e-8)
        u = math.atan2(float(world_direction[0]), -float(world_direction[2]))
        u = (u / math.tau + 0.5) % 1.0
        v = 0.5 - math.asin(min(1.0, max(-1.0, float(world_direction[1])))) / math.pi
        return float(u), float(v)

    def _destroy_projection_swapchain(self, eye: _EyeSwapchain) -> None:
        for resource in reversed(eye.resources):
            self.vulkan.unregister_external_image(resource)
        self.xr.destroy_swapchain(eye.handle)

    def _projection_eye_extents(self) -> tuple[tuple[int, int], ...]:
        if self._single_sbs_projection_active and len(self.swapchains) == 1:
            eye = self.swapchains[0]
            extent = (int(eye.width) // 2, int(eye.height))
            return (extent, extent)
        if len(self.swapchains) == 1 and self.swapchains[0].array_size >= 2:
            extent = (self.swapchains[0].width, self.swapchains[0].height)
            return (extent, extent)
        return tuple((eye.width, eye.height) for eye in self.swapchains[:2])

    def _register_swapchain_images(
        self, images: list[Any], width: int, height: int,
        format_value: int | None = None,
    ) -> list[VulkanImageResource]:
        resources: list[VulkanImageResource] = []
        try:
            for index, item in enumerate(images):
                image = self.vulkan.image_handle_from_address(
                    _ctypes_handle_address(item.image)
                )
                resource = VulkanImageResource(
                    context=self.vulkan,
                    image=image,
                    view=None,
                    width=width,
                    height=height,
                    format=int(format_value if format_value is not None else self.swapchain_format),
                    layout=self.vulkan.vk.VK_IMAGE_LAYOUT_UNDEFINED,
                    access_mask=0,
                    stage_mask=0,
                    queue_family_index=self.vulkan.queue_family_index,
                    external=True,
                    label=f"openxr-swapchain-{index}",
                )
                self.vulkan.register_external_image(resource)
                resources.append(resource)
        except Exception:
            for resource in reversed(resources):
                try:
                    self.vulkan.unregister_external_image(resource)
                except Exception:
                    pass
            raise
        return resources

    def submit_output(self, frame: VulkanStereoOutputFrame) -> None:
        """Queue the newest Vulkan left/right frame for the next XR frame."""

        if not self._accept_output or not self.session_running:
            raise RuntimeError("OpenXR presenter is waiting for headset rendering")

        if not isinstance(frame.left_eye, VulkanImageResource) or not isinstance(
            frame.right_eye, VulkanImageResource
        ):
            raise TypeError("OpenXR Vulkan output requires VulkanImageResource eyes")
        if frame.left_eye.context is not self.vulkan or frame.right_eye.context is not self.vulkan:
            raise ValueError("OpenXR output images belong to a different Vulkan context")
        if (
            self._presenter_thread_id is not None
            and threading.get_ident() != self._presenter_thread_id
        ):
            self._enqueue_presenter_command("submit_output", frame)
            return
        self._submit_output_on_presenter(frame)

    def submit_runtime_result(self, runtime_result: Any, timestamp: float) -> None:
        """Marshal raw inference output to the Presenter-owned Vulkan path."""

        if not self._accept_output or not self.session_running:
            return
        payload = (runtime_result, float(timestamp))
        if (
            self._presenter_thread_id is not None
            and threading.get_ident() != self._presenter_thread_id
        ):
            self._enqueue_presenter_command("submit_runtime_result", payload)
            return
        self._submit_runtime_result_on_presenter(*payload)

    def _submit_runtime_result_on_presenter(
        self, runtime_result: Any, timestamp: float
    ) -> None:
        """Convert and publish inference output while owning the Vulkan context."""

        # A queued worker command can race with the fatal boundary.  Never
        # touch a dead context again, even if it was queued before close()
        # flipped _accept_output.
        if self.fatal_device_loss or self._vulkan_device_is_lost():
            self._request_fatal_device_loss()
            return

        debug_info = dict(getattr(runtime_result, "debug_info", None) or {})
        identity = self._output_source_identity(runtime_result)
        if identity is not None and not media_result_has_complete_depth(runtime_result):
            # Never convert or present a media result without its own depth.
            # The media clock continues independently so playback keeps 1.0x.
            _release_item(runtime_result)
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc("media_depth_incomplete_drop", 1)
            return
        owner = getattr(self._on_controller_shortcut, "__self__", None)
        clock_provider = getattr(owner, "media_presentation_clock", None)
        clock = clock_provider() if callable(clock_provider) else {}
        if identity is not None and clock.get("generation") is not None and clock["generation"] != identity[0]:
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc("openxr_output_stale_generation_drop", 1)
            return  # Seek/open invalidates old outputs before they can claim a GPU ring slot.
        previous = self._last_output_source_identity
        if identity is not None and previous is not None and identity[0] == previous[0]:
            newer = identity[1] > previous[1] or (
                identity[1] == previous[1] and identity[2] > previous[2] + 1e-6
            )
            if not newer:
                # Conversion claims a ring slot and can release the displayed
                # image before duplicate rejection. A paused/repeated frame must
                # never touch that ring: retain the last completed eye images.
                self._accept_output_source_order(runtime_result)
                return
        requested_backend = (
            "vulkan_zero_copy"
            if getattr(runtime_result, "vulkan_compute_request", None) is not None
            else (
                "vulkan_host"
                if str(debug_info.get("stereo_compute_backend", "")).strip().lower()
                == "vulkan"
                else None
            )
        )
        if (
            self._output_adapter is not None
            and requested_backend is not None
            and getattr(self._output_adapter, "backend_name", None) != requested_backend
        ):
            close = getattr(self._output_adapter, "close", None)
            if callable(close):
                close()
            self._output_adapter = None
        if self._output_adapter is None:
            from app_runtime.gpu_producer import create_gpu_producer_adapter

            try:
                self._output_adapter = create_gpu_producer_adapter(
                    self,
                    backend=requested_backend,
                )
                self._output_adapter_error = None
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if self._vulkan_device_is_lost():
                    self._request_fatal_device_loss()
                if message != self._output_adapter_error:
                    print(
                        f"[OpenXRViewer] GPU producer adapter unavailable: {message}; "
                        "waiting for a compatible GPU interop adapter",
                        flush=True,
                    )
                    self._output_adapter_error = message
                return
        try:
            conversion_started = time.perf_counter()
            left_eye = getattr(runtime_result, "left_eye", None)
            right_eye = getattr(runtime_result, "right_eye", None)
            if not isinstance(left_eye, VulkanImageResource) or not isinstance(
                right_eye, VulkanImageResource
            ):
                frame = self._output_adapter.convert(
                    runtime_result,
                    frame_id=self._next_output_frame_id,
                    timestamp=timestamp,
                )
            else:
                debug_info = dict(getattr(runtime_result, "debug_info", None) or {})
                frame = VulkanStereoOutputFrame(
                    frame_id=self._next_output_frame_id,
                    timestamp=timestamp,
                    left_eye=left_eye,
                    right_eye=right_eye,
                    sbs=getattr(runtime_result, "sbs", None),
                    ready_timeline=getattr(runtime_result, "ready_timeline", None),
                    metadata=debug_info,
                    color_space=str(debug_info.get("output_color_space", "srgb")),
                    image_origin=str(debug_info.get("output_image_origin", "top_left")),
                )
            callback = self._on_breakdown_add_time
            if callback is not None:
                callback(
                    "openxr_vulkan_output_convert",
                    max(0.0, time.perf_counter() - conversion_started),
                )
                metadata = dict(getattr(frame, "metadata", None) or {})
                callback(
                    "openxr_vulkan_input_slot_wait",
                    max(
                        0.0,
                        float(metadata.get("vulkan_input_slot_wait_ms", 0.0))
                        / 1000.0,
                    ),
                )
                callback(
                    "openxr_vulkan_input_upload",
                    max(
                        0.0,
                        float(metadata.get("vulkan_input_upload_ms", 0.0))
                        / 1000.0,
                    ),
                )
            self._next_output_frame_id += 1
            self._last_runtime_output_conversion_error = None
        except Exception as exc:
            if self._vulkan_device_is_lost():
                self._request_fatal_device_loss()
            error = f"{type(exc).__name__}: {exc}"
            if is_vulkan_timeout_error(exc) and not self._vulkan_device_is_lost():
                callback = self._on_breakdown_inc
                if callback is not None:
                    callback("openxr_vulkan_sync_timeout", 1)
            if error != self._last_runtime_output_conversion_error:
                self._last_runtime_output_conversion_error = error
                print(
                    f"[OpenXRViewer] Runtime output conversion failed: {error}",
                    flush=True,
                )
            return
        if self._vulkan_device_is_lost():
            self._request_fatal_device_loss()
            self._release_output_frame(frame)
            return
        self._submit_output_on_presenter(frame)

    @staticmethod
    def _output_source_identity(
        frame: Any,
    ) -> tuple[int, int, float] | None:
        metadata = getattr(frame, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = getattr(frame, "debug_info", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        if bool(metadata.get("replayed_static_frame", False)):
            return None
        generation = metadata.get("media_generation")
        frame_index = metadata.get("source_frame_index")
        source_pts = metadata.get("source_pts")
        if generation is None or frame_index is None or source_pts is None:
            return None
        try:
            generation = int(generation)
            frame_index = int(frame_index)
            source_pts = float(source_pts)
        except (TypeError, ValueError):
            return None
        if generation < 0 or frame_index < 0 or not math.isfinite(source_pts):
            return None
        return generation, frame_index, source_pts

    @staticmethod
    def _openxr_float(value: Any) -> float:
        """Coerce pyopenxr scalar wrappers (ctypes.c_float) to Python float."""
        raw = getattr(value, "value", value)
        return float(raw)

    def _enumerate_display_refresh_rates(self) -> tuple[float, ...]:
        if (
            not self._display_refresh_rate_supported
            or self.session is None
            or self.xr is None
        ):
            return ()
        now = time.monotonic()
        if self._display_refresh_rates and now - self._display_refresh_rates_at < 5.0:
            return self._display_refresh_rates
        try:
            rates = tuple(
                self._openxr_float(rate)
                for rate in self.xr.enumerate_display_refresh_rates_fb(
                    self.session
                )
                if self._openxr_float(rate) > 0.0
            )
        except Exception as exc:
            if not self._display_refresh_rate_error:
                self._display_refresh_rate_error = (
                    f"enumerate: {type(exc).__name__}: {exc}"
                )
                print(
                    "[OpenXRViewer] Display refresh-rate enumeration failed: "
                    f"{self._display_refresh_rate_error}",
                    flush=True,
                )
            return ()
        self._display_refresh_rates = rates
        self._display_refresh_rates_at = now
        return rates

    @staticmethod
    def _display_rate_near(
        rates: tuple[float, ...], target: float, *, tolerance: float = 0.5
    ) -> float | None:
        return next(
            (rate for rate in rates if abs(rate - target) <= tolerance),
            None,
        )

    def _select_display_refresh_rate(
        self, source_fps: float, rates: tuple[float, ...]
    ) -> float | None:
        mode = str(self.config.display_refresh_mode or "auto").strip().lower()
        explicit = {
            "60": 60.0,
            "60hz": 60.0,
            "60 hz": 60.0,
            "72": 72.0,
            "72hz": 72.0,
            "72 hz": 72.0,
            "90": 90.0,
            "90hz": 90.0,
            "90 hz": 90.0,
        }
        if mode in explicit:
            return self._display_rate_near(rates, explicit[mode])
        if mode not in {"", "auto", "automatic"} or not math.isfinite(source_fps):
            return None
        if source_fps >= 100.0:
            exact = self._display_rate_near(rates, 120.0)
            if exact is not None:
                return exact
            candidates = [rate for rate in rates if rate <= 120.0]
            return max(candidates) if candidates else None
        if source_fps >= 60.0:
            return self._display_rate_near(rates, 90.0)
        return None

    def _request_display_refresh_rate_for_source(self, source_fps: float) -> None:
        """Select a supported panel mode without requesting a literal enum value."""
        if (
            not self._display_refresh_rate_supported
            or self.session is None
            or not math.isfinite(source_fps)
            or source_fps <= 0.0
        ):
            return
        rates = self._enumerate_display_refresh_rates()
        if not rates:
            return
        desired = self._select_display_refresh_rate(source_fps, rates)
        if desired is None:
            mode = str(self.config.display_refresh_mode or "auto").strip().lower()
            key = (mode, float(source_fps))
            if mode not in {"", "auto", "automatic"} and key not in self._display_refresh_unsupported_logged:
                self._display_refresh_unsupported_logged.add(key)
                print(
                    "[OpenXRViewer] Requested display refresh mode is not "
                    f"supported: mode={mode} rates={rates}",
                    flush=True,
                )
            return
        if abs(self._display_refresh_rate_requested - desired) < 0.01:
            return
        xr = self.xr
        try:
            previous = self._openxr_float(xr.get_display_refresh_rate_fb(self.session))
        except Exception:
            previous = 0.0
        try:
            xr.request_display_refresh_rate_fb(self.session, desired)
            actual = self._openxr_float(xr.get_display_refresh_rate_fb(self.session))
        except Exception as exc:
            self._display_refresh_rate_requested = desired
            self._display_refresh_rate_error = f"request: {type(exc).__name__}: {exc}"
            print(
                "[OpenXRViewer] Display refresh-rate request failed; "
                f"requested={desired:.1f} error={self._display_refresh_rate_error}",
                flush=True,
            )
            return
        self._display_refresh_rate_requested = desired
        self._display_refresh_rate_actual = actual
        if math.isfinite(actual) and actual > 0.0:
            self._display_period_s = 1.0 / float(actual)
        self._display_refresh_rate_error = ""
        print(
            "[OpenXRViewer] Display refresh rate: "
            f"mode={self.config.display_refresh_mode} source={source_fps:.2f}fps "
            f"previous={previous:.1f} requested={desired:.1f} "
            f"actual={actual:.1f} supported={rates}",
            flush=True,
        )

    def _request_media_display_refresh_rate(self, source_period_s: float) -> None:
        if source_period_s <= 0.0:
            return
        self._request_display_refresh_rate_for_source(1.0 / source_period_s)

    def _accept_output_source_order(self, frame: VulkanStereoOutputFrame) -> bool:
        """Discard duplicate or out-of-order media results before presentation."""
        identity = self._output_source_identity(frame)
        if identity is None:
            return True
        previous = self._last_output_source_identity
        generation, frame_index, source_pts = identity
        if previous is None or generation != previous[0]:
            self._last_output_source_identity = identity
            self._media_source_period_s = 0.0
            self._media_playback_period_s = 0.0
            return True
        _, previous_index, previous_pts = previous
        newer = frame_index > previous_index or (
            frame_index == previous_index and source_pts > previous_pts + 1e-6
        )
        if newer:
            index_delta = frame_index - previous_index
            pts_delta = source_pts - previous_pts
            if index_delta > 0 and pts_delta > 0.0:
                source_fps = float((frame.metadata or {}).get("media_source_fps") or 0.0)
                period = 1.0 / source_fps if math.isfinite(source_fps) and source_fps > 0.0 else pts_delta / index_delta
                if 0.001 <= period <= 1.0:
                    self._media_source_period_s = period
                    try:
                        playback_fps = float(
                            (frame.metadata or {}).get("media_playback_fps")
                        )
                    except (TypeError, ValueError):
                        playback_fps = 0.0
                    content_fps = (
                        playback_fps
                        if playback_fps > 0.0
                        else 1.0 / max(1e-6, pts_delta)
                    )
                    if math.isfinite(content_fps) and content_fps > 0.0:
                        self._media_playback_period_s = 1.0 / content_fps
                    self._request_media_display_refresh_rate(period)
            self._last_output_source_identity = identity
            return True
        kind = "duplicate" if frame_index == previous_index else "regression"
        callback = self._on_breakdown_inc
        if callback is not None:
            callback(f"openxr_output_source_{kind}_drop", 1)
        now = time.perf_counter()
        if now - self._last_output_source_order_log_t >= 2.0:
            self._last_output_source_order_log_t = now
            print(
                "[OpenXRViewer] Dropped non-monotonic media frame "
                f"kind={kind} generation={generation} "
                f"source_index={frame_index}/{previous_index} "
                f"source_pts={source_pts:.6f}/{previous_pts:.6f}",
                flush=True,
            )
        return False

    def _submit_output_on_presenter(self, frame: VulkanStereoOutputFrame) -> None:
        if not media_result_has_complete_depth(frame):
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc("media_depth_incomplete_drop", 1)
            self._release_output_frame(frame)
            return
        if not self._accept_output_source_order(frame):
            self._release_output_frame(frame)
            return
        identity = self._output_source_identity(frame)
        released = []
        if identity is None:
            with self._output_lock:
                released.extend(self._media_output_queue)
                self._media_output_queue.clear()
                self._media_output_queue_arrivals.clear()
                self._media_output_generation = None
                self._media_next_present_at = 0.0
                self._media_present_generation = None
                self._media_source_period_s = 0.0
                self._media_playback_period_s = 0.0
                previous = self._pending_output
                self._pending_output = frame
            if previous is not None and previous is not frame:
                released.append(previous)
            for stale in released:
                if stale is not frame:
                    self._release_output_frame(stale)
            return
        generation = identity[0]
        now = time.perf_counter()
        with self._output_lock:
            if self._media_output_generation != generation:
                self._media_output_generation = generation
                self._media_next_present_at = 0.0
                self._media_scheduled_playback_period_s = 0.0
                released.extend(self._media_output_queue)
                self._media_output_queue.clear()
                self._media_output_queue_arrivals.clear()
            pending = self._pending_output
            if (
                isinstance(pending, VulkanStereoOutputFrame)
                and self._output_source_identity(pending) is None
            ):
                released.append(pending)
                self._pending_output = None
            if len(self._media_output_queue) >= self._media_output_queue.maxlen:
                dropped = self._media_output_queue.popleft()
                released.append(dropped)
                self._media_output_queue_arrivals.popleft()
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc(
                        "openxr_media_output_queue_overflow_drop", 1
                    )
                if _SCREEN_INTERVAL_TRACE:
                    dropped_identity = self._output_source_identity(dropped)
                    print(
                        "[OpenXRViewer] Media output queue overflow drop "
                        f"source_index={dropped_identity[1] if dropped_identity else '-'}",
                        flush=True,
                    )
            self._media_output_queue.append(frame)
            self._media_output_queue_arrivals.append(now)
            if _SCREEN_INTERVAL_TRACE:
                print(
                    "[OpenXRViewer] Media output accepted "
                    f"source_index={identity[1]} queue={len(self._media_output_queue)}",
                    flush=True,
                )
        for stale in released:
            if stale is not frame:
                self._release_output_frame(stale)

    def _select_presentable_output_frame(
        self, now: float
    ) -> VulkanStereoOutputFrame | None:
        """Release one selected frame on the nearest predicted source-time deadline."""
        owner = getattr(self._on_controller_shortcut, "__self__", None)
        provider = getattr(owner, "media_presentation_clock", None)
        clock = provider() if callable(provider) else {}
        with self._output_lock:
            candidate = self._pending_output or (self._media_output_queue[0] if self._media_output_queue else None)
            identity = self._output_source_identity(candidate) if candidate is not None else None
            if identity is not None and clock.get("generation") == identity[0]:
                if clock.get("playing") is False:
                    return None  # Render the retained image; never consume selected media while paused.
                anchor_at, anchor_pts = clock.get("anchor_at"), clock.get("anchor_pts")
                if anchor_at is not None:
                    # Keep the source-time deadline for metrics and A/V
                    # synchronization, but do not use it to choose a display
                    # tick. Source-frame steps may alternate (60 -> 24 uses
                    # 2/3 source frames); that would turn into a 2/4-tick
                    # presentation pattern and visible judder. The output
                    # playback period owns the display phase below.
                    deadline = float(anchor_at) + float(identity[2]) - float(anchor_pts)
                    candidate.metadata["media_presentation_deadline"] = deadline
                    # The first frame after a generation change has no
                    # output phase yet; do not present it before its source
                    # deadline. Once committed, the output cadence phase owns
                    # subsequent display ticks and the deadline remains
                    # telemetry for A/V sync.
                    if self._media_next_present_at <= 0.0:
                        display_at = self._media_predicted_perf_time
                        display_at = float(display_at) if display_at is not None else now
                        xr_period = max(
                            0.001, float(self._display_period_s or self._last_frame_dt)
                        )
                        if display_at + 0.5 * xr_period < deadline:
                            return None
                else:
                    candidate.metadata["media_presentation_deadline"] = None
                if self._pending_output is None:
                    self._pending_output = self._media_output_queue.popleft()
                    self._media_output_queue_arrivals.popleft()
                return self._pending_output
            if self._pending_output is not None:
                # A render tick can legitimately leave the selected frame
                # pending (for example while the quad reprojection path owns
                # presentation). Never replace it with the next queued media
                # frame: doing so advances presentation without rendering or
                # releasing the skipped source frame.
                return self._pending_output
            if not self._media_output_queue:
                return None
            if self._media_next_present_at <= 0.0:
                if (
                    len(self._media_output_queue) < 2
                    and self._media_output_queue_arrivals
                    and now - self._media_output_queue_arrivals[0] < 0.10
                ):
                    return None
            else:
                # Consume on the nearest compositor tick. Waiting until the
                # nominal source timestamp has just passed biases 24 fps on a
                # 90 Hz panel to four ticks per frame (22.5 fps), which makes
                # the bounded queue overflow and look like skipped frames.
                # Allowing at most half a tick early produces the required
                # 3/4/4/4 pulldown while keeping source-time average exact.
                xr_period = max(0.001, float(self._display_period_s or self._last_frame_dt))
                if now + 0.5 * xr_period < self._media_next_present_at:
                    return None
            frame = self._media_output_queue.popleft()
            self._media_output_queue_arrivals.popleft()
            self._pending_output = frame
            return frame

    def _enqueue_presenter_command(self, kind: str, payload: Any) -> None:
        command = (str(kind), payload)
        media_command = (
            kind == "submit_output" and self._output_source_identity(payload) is not None
        ) or (
            kind == "submit_runtime_result"
            and (getattr(payload[0], "debug_info", None) or {}).get("media_generation") is not None
        )
        if media_command:
            while self._accept_output:
                try:
                    self._presenter_commands.put(command, timeout=0.01)
                    return
                except queue.Full:
                    pass
            if kind == "submit_output":
                self._release_output_frame(payload)
            return
        while True:
            try:
                self._presenter_commands.put_nowait(command)
                return
            except queue.Full:
                try:
                    old_kind, old_payload = self._presenter_commands.get_nowait()
                except queue.Empty:
                    continue
                if old_kind == "submit_output":
                    self._release_output_frame(old_payload)

    def _drain_presenter_commands(self) -> None:
        latest_runtime_result = None
        while True:
            # Leave ordered media commands upstream until a presentation slot
            # is free; draining the whole batch into a two-frame deque skips.
            with self._output_lock:
                if len(self._media_output_queue) >= self._media_output_queue.maxlen:
                    break
            try:
                kind, payload = self._presenter_commands.get_nowait()
            except queue.Empty:
                break
            if kind == "submit_output":
                self._submit_output_on_presenter(payload)
            elif kind == "submit_runtime_result":
                if (getattr(payload[0], "debug_info", None) or {}).get("media_generation") is not None:
                    # Native media reaches this raw-result path, not submit_output.
                    # Never coalesce its source identities as if it were live capture.
                    self._submit_runtime_result_on_presenter(*payload)
                    break
                # Convert at most one raw result per XR tick. Processing a
                # burst here can exhaust the output ring before the previous
                # frame reaches commit/release, causing the owner thread to
                # wait on its own slot lease indefinitely.
                latest_runtime_result = payload
        if latest_runtime_result is not None:
            self._submit_runtime_result_on_presenter(*latest_runtime_result)

    def _clear_presenter_commands(self) -> None:
        while True:
            try:
                kind, payload = self._presenter_commands.get_nowait()
            except queue.Empty:
                return
            if kind == "submit_output":
                self._release_output_frame(payload)
            elif kind == "submit_runtime_result":
                continue

    @staticmethod
    def _release_output_frame(frame: VulkanStereoOutputFrame | None) -> None:
        if frame is None:
            return
        metadata = frame.metadata or {}
        if metadata.get("_vulkan_release_attempted"):
            return
        # A frame can appear in displayed/rendering/pending bookkeeping while
        # unwinding an exception.  Its callbacks own idempotent CPU cleanup,
        # but Vulkan submissions must never be attempted twice—especially
        # after VK_ERROR_DEVICE_LOST made every handle terminal.
        metadata["_vulkan_release_attempted"] = True
        consumer_release = metadata.get("_vulkan_source_consumer_release")
        consumer_semaphores = metadata.get(
            "_vulkan_consumer_release_semaphores"
        )
        consumer_timeline = metadata.get("_vulkan_consumer_release_timeline")
        try:
            if callable(consumer_release):
                if consumer_timeline is not None:
                    consumer_release(
                        frame.frame_id,
                        wait_for_timeline=int(consumer_timeline),
                    )
                elif consumer_semaphores is not None:
                    consumer_release(frame.frame_id, tuple(consumer_semaphores))
                else:
                    # Synchronized GPU-copy paths have no consumer semaphore,
                    # but they still need the release transition from
                    # SHADER_READ_ONLY_OPTIMAL back to GENERAL.
                    consumer_release(frame.frame_id)
            else:
                callback = metadata.get("_vulkan_output_release")
                if callable(callback):
                    fallback_timeline = metadata.get("_vulkan_fallback_copy_timeline")
                    if fallback_timeline is not None:
                        try:
                            callback(
                                frame.frame_id,
                                wait_for_timeline=int(fallback_timeline),
                            )
                        except TypeError:
                            callback(frame.frame_id)
                    else:
                        callback(frame.frame_id)
        finally:
            glow_release = metadata.get("_vulkan_glow_release")
            if callable(glow_release):
                glow_release(frame.frame_id)

    def release_displayed_output_for_reuse(self, slot_index: int) -> bool:
        """Release a displayed source slot before a producer ring wrap blocks."""

        with self._output_lock:
            displayed = self._displayed_output
            if displayed is None:
                return False
            metadata = displayed.metadata or {}
            if metadata.get("vulkan_output_ring_slot") != int(slot_index):
                return False
            self._displayed_output = None
        self._release_output_frame(displayed)
        return True

    def _drop_output_frames(self) -> None:
        with self._output_lock:
            pending = self._pending_output
            displayed = self._displayed_output
            rendering = self._rendering_output
            self._pending_output = None
            self._displayed_output = None
            self._rendering_output = None
            self._media_next_present_at = 0.0
            self._media_present_generation = None
        self._release_output_frame(pending)
        if displayed is not pending and displayed is not rendering:
            self._release_output_frame(displayed)
        if rendering is not pending and rendering is not displayed:
            self._release_output_frame(rendering)

    def _commit_output_frame(self, frame: VulkanStereoOutputFrame) -> None:
        self._sync_screen_aspect_to_frame(frame)
        now = time.perf_counter()
        with self._output_lock:
            previous = self._displayed_output
            if self._pending_output is frame:
                self._pending_output = None
            if self._rendering_output is frame:
                self._rendering_output = None
            self._displayed_output = frame
            identity = self._output_source_identity(frame)
            if _SCREEN_INTERVAL_TRACE and identity is not None:
                print(
                    "[OpenXRViewer] Media output committed "
                    f"frame_id={frame.frame_id} source_index={identity[1]}",
                    flush=True,
                )
            if identity is None:
                self._media_next_present_at = 0.0
                self._media_scheduled_playback_period_s = 0.0
                self._media_present_generation = None
            else:
                generation = identity[0]
                # Pace selected media frames by the presentation cadence, not
                # the original source cadence. A 120 FPS source decimated to
                # 24 FPS must advance one selected frame every 1/24 s; using
                # the 1/120 source period here creates a needless catch-up
                # burst when a display tick is missed.
                playback_period = max(0.0, float(self._media_playback_period_s))
                source_period = max(0.0, float(self._media_source_period_s))
                content_period = playback_period if playback_period > 0.0 else source_period
                xr_period = max(0.001, float(self._display_period_s or self._last_frame_dt))
                present_period = max(content_period, xr_period)
                period_changed = (
                    abs(
                        float(self._media_scheduled_playback_period_s)
                        - float(playback_period)
                    )
                    > 1e-4
                )
                if (
                    self._media_present_generation != generation
                    or self._media_next_present_at <= 0.0
                    or period_changed
                ):
                    next_present_at = now + present_period
                else:
                    next_present_at = self._media_next_present_at + present_period
                    if next_present_at < now - 0.5 * xr_period:
                        # A producer stall must not create a catch-up burst.
                        next_present_at = now + present_period
                self._media_next_present_at = next_present_at
                self._media_scheduled_playback_period_s = playback_period
                self._media_present_generation = generation
        if previous is not None and previous is not frame:
            release_started = time.perf_counter()
            self._release_output_frame(previous)
            if self._on_breakdown_add_time is not None:
                self._on_breakdown_add_time(
                    "openxr_output_release",
                    time.perf_counter() - release_started,
                )

    def _abort_output_frame(self, frame: VulkanStereoOutputFrame) -> None:
        with self._output_lock:
            if self._rendering_output is frame:
                self._rendering_output = None
            if self._pending_output is frame:
                self._pending_output = None
        self._release_output_frame(frame)

    def _initialize_filament_bridges(self) -> None:
        if self._vulkan_controller_proxy_enabled and not self.config.filament_glb_path:
            print(
                "[OpenXRViewer] Vulkan controller proxy active: "
                "controller GLB and unused Filament engine are bypassed",
                flush=True,
            )
            return
        if self._vulkan_controller_proxy_enabled:
            print(
                "[OpenXRViewer] Vulkan controller proxy active: "
                "controller GLB bypassed; Filament environment remains enabled",
                flush=True,
            )
        if self._vulkan_multiview_eye_diagnostic:
            print(
                "[OpenXRViewer] Pure Vulkan multiview diagnostic: "
                "Filament initialization bypassed",
                flush=True,
            )
            return
        bridge_path = self.config.filament_bridge_path or os.environ.get(
            "D2S_FILAMENT_BRIDGE"
        )
        if not bridge_path:
            if self._single_sbs_projection_active and self.config.filament_glb_path:
                self._fallback_single_sbs_projection(
                    "GLB background requires Filament, but the bridge is unavailable"
                )
            return

        single_sbs_multiview_background = bool(
            self._single_sbs_projection_active and self.config.filament_glb_path
        )
        if single_sbs_multiview_background:
            # Direct Filament rendering clears a whole target. Resolve the
            # private per-eye HDR pair into the left/right SBS rectangles.
            self._filament_multiview_requested = True

        from .filament_vulkan_bridge import FilamentVulkanBridge

        bridge = FilamentVulkanBridge(bridge_path)
        file_reader, asset_reads = self._start_filament_file_reads()
        try:
            bridge.create(
                instance=self.vulkan.instance,
                physical_device=self.vulkan.physical_device,
                device=self.vulkan.device,
                queue_family_index=self.vulkan.queue_family_index,
                queue_index=0,
            )
            # Use the layered Filament producer only when explicitly enabled.
            # The default uses per-eye Filament plus the Vulkan Projection
            # Composer, so the SBS screen remains visible without the
            # NVIDIA/VDXR multiview device-loss path.
            self._multiview_active = bool(
                self._filament_multiview_requested
                and self._try_enable_filament_multiview(bridge)
            )
            if single_sbs_multiview_background and not self._multiview_active:
                self._fallback_single_sbs_projection(
                    "Filament multiview/HDR background is unavailable"
                )
            if (
                not self._multiview_active
            ):
                print(
                    "[OpenXRViewer] Filament multiview unavailable; "
                    "using per-eye swapchains",
                    flush=True,
                )
            elif self._multiview_active:
                mode = (
                    "diagnostic, SBS/Glow disabled"
                    if self._filament_multiview_projection_diagnostic
                    else "formal Projection Composer path"
                )
                print(f"[OpenXRViewer] Filament multiview active: {mode}", flush=True)
            if not self._multiview_active:
                depth_create_abi = bool(
                    getattr(bridge, "depth_swapchain_abi_available", False)
                )
                depth_output_abi = bool(
                    getattr(bridge, "depth_output_abi_available", False)
                )
                depth_query_abi = callable(
                    getattr(bridge, "get_depth_attachment", None)
                )
                print(
                    "[OpenXRViewer] Filament depth capability: "
                    f"create={int(depth_create_abi)} "
                    f"query={int(depth_query_abi)} "
                    f"output={int(depth_output_abi)} "
                    f"requested={int(_env_flag('D2S_FILAMENT_DEPTH_SWAPCHAIN', default=False))}",
                    flush=True,
                )
                use_depth_swapchain = bool(
                    _env_flag("D2S_FILAMENT_DEPTH_SWAPCHAIN", default=False)
                    and depth_create_abi
                    and depth_query_abi
                    and depth_output_abi
                )
                if (
                    getattr(bridge, "depth_swapchain_abi_available", False)
                    and not use_depth_swapchain
                ):
                    print(
                        "[OpenXRViewer] Filament depth swapchain injection disabled: "
                        "set D2S_FILAMENT_DEPTH_SWAPCHAIN=1 to test",
                        flush=True,
                    )
                if use_depth_swapchain:
                    try:
                        self._filament_depth_attachments = [
                            VulkanDepthAttachment(
                                self.vulkan,
                                eye.width,
                                eye.height,
                                label=f"filament-depth-eye{eye_index}",
                            )
                            for eye_index, eye in enumerate(self.swapchains)
                        ]
                    except Exception as exc:
                        for attachment in self._filament_depth_attachments:
                            attachment.close()
                        self._filament_depth_attachments.clear()
                        use_depth_swapchain = False
                        print(
                            "[OpenXRViewer] Filament depth attachments disabled: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                depth_query_mismatch = False
                for eye_index, eye in enumerate(self.swapchains):
                    if use_depth_swapchain:
                        depth = self._filament_depth_attachments[eye_index]
                        bridge.create_eye_swapchain_with_depth(
                            eye_index,
                            (image.image for image in eye.images),
                            format=self.swapchain_format,
                            width=eye.width,
                            height=eye.height,
                            depth_image=depth.image,
                            depth_format=depth.format,
                        )
                        query_depth = getattr(bridge, "get_depth_attachment", None)
                        if callable(query_depth):
                            native_depth = query_depth(eye_index)
                            expected_image_address = int(
                                depth.vk.ffi.cast("uintptr_t", depth.image)
                            )
                            if (
                                not native_depth
                                or int(native_depth[1]) != int(depth.format)
                            ):
                                depth_query_mismatch = True
                                print(
                                    "[OpenXRViewer] Filament depth attachment query mismatch: "
                                    f"eye={eye_index} native={native_depth} "
                                    f"expected_image=0x{expected_image_address:x} "
                                    f"expected_format={int(depth.format)}; continuing with "
                    "the created depth swapchain",
                                    flush=True,
                                )
                    else:
                        bridge.create_eye_swapchain(
                            eye_index,
                            (image.image for image in eye.images),
                            format=self.swapchain_format,
                            width=eye.width,
                            height=eye.height,
                        )
                if use_depth_swapchain and depth_query_mismatch:
                    print(
                        "[OpenXRViewer] Filament depth swapchain rejected by native "
                        "image query; falling back to color-only swapchains",
                        flush=True,
                    )
                    for attachment in self._filament_depth_attachments:
                        attachment.close()
                    self._filament_depth_attachments.clear()
                    for eye_index, eye in enumerate(self.swapchains):
                        bridge.create_eye_swapchain(
                            eye_index,
                            (image.image for image in eye.images),
                            format=self.swapchain_format,
                            width=eye.width,
                            height=eye.height,
                        )
                    use_depth_swapchain = False
                self._filament_depth_attachments_bound = bool(use_depth_swapchain)
                if self._filament_depth_attachments_bound:
                    print(
                        "[OpenXRViewer] Filament depth attachments bound: "
                        f"eyes={len(self._filament_depth_attachments)}",
                        flush=True,
                    )
            glb_path = self.config.filament_glb_path
            if glb_path:
                bridge.load_glb(asset_reads["environment"].result())
            if (
                self._controller_brand is not None
                and self._controller_brand.left_glb is not None
                and self._controller_brand.right_glb is not None
                and getattr(bridge, "controller_abi_available", True)
                and hasattr(bridge, "load_controller")
            ):
                bridge.load_controller(0, asset_reads["controller_left"].result())
                bridge.load_controller(1, asset_reads["controller_right"].result())
                self._apply_controller_material_profile(
                    bridge, self._controller_brand
                )
                print(
                    "Filament controllers loaded: "
                    f"brand={self._controller_brand.name} "
                    f"abi={bridge.controller_abi_available} "
                    f"visibility_abi={getattr(bridge, 'controller_visibility_abi_available', False)} "
                    f"laser_abi={getattr(bridge, 'laser_abi_available', False)}",
                    flush=True,
                )
            if (
                not self._vulkan_controller_proxy_enabled
                and self._controller_brand is not None
                and getattr(self._controller_brand, "left_glb", True) is not None
                and getattr(self._controller_brand, "right_glb", True) is not None
                and getattr(bridge, "controller_guide_abi_available", False)
                and hasattr(bridge, "set_controller_guide_texture")
            ):
                language = self._overlay_language()
                self._controller_callout_rgba = build_controller_callout_rgba(
                    lang=language
                )
                bridge.set_controller_guide_texture(self._controller_callout_rgba)
                self._controller_guide_texture_locale = language
                self._report_controller_guide_state(
                    "texture", "uploaded", f"path=Filament layer 2 locale={language}"
                )
                print(
                    "Filament controller guide loaded: projection_layer=True "
                    f"texture={self._controller_callout_rgba.shape[1]}x"
                    f"{self._controller_callout_rgba.shape[0]} locale={language}",
                    flush=True,
                )
            self._apply_filament_scene_exposure_to_bridge(bridge)
            bridge.set_skybox_brightness(self._filament_skybox_brightness)
            self._apply_filament_bridge_lighting(bridge)
            self.filament_bridge = bridge
            self._filament_background_frame_count = 0
        except Exception:
            bridge.close()
            self.filament_bridge = None
            raise
        finally:
            file_reader.shutdown(wait=True)

    def _report_projection_composer_boundary(self) -> None:
        print(
            "[OpenXRViewer] Vulkan projection composer boundary: "
            f"requested={self._vulkan_projection_composer_requested} "
            "active=False fallback=existing_projection_path",
            flush=True,
        )

    def _projection_screen_push_constants(
        self, view: Any, sampling_constants: bytes | None = None
    ) -> bytes:
        screen = self._effective_filament_screen()
        if screen is None:
            raise RuntimeError("Vulkan Projection Composer screen is unavailable")
        position, width, height, rotation = screen
        screen_rotation = euler_to_mat4(
            *(math.radians(float(value)) for value in rotation[:3])
        ).astype(np.float32)
        view_projection = (
            _fov_to_proj_mat4_d3d(
                view.fov,
                near=self._profile_near_plane,
                far=self._profile_far_plane,
            )
            @ _pose_to_view_mat4(view.pose)
        ).astype(np.float32)
        # Vulkan's positive-height viewport maps positive NDC Y downward.
        view_projection[1, :] *= -1.0
        if sampling_constants is None:
            sampling_values = np.zeros(4, dtype=np.float32)
        else:
            sampling_values = np.frombuffer(sampling_constants, dtype="<f4")
            if sampling_values.size != 4 or not np.all(np.isfinite(sampling_values)):
                raise ValueError("Vulkan Projection Composer sampling constants are invalid")
        values = np.concatenate((
            view_projection.reshape(-1, order="F"),
            np.asarray((*position, sampling_values[0]), dtype=np.float32),
            np.asarray((*screen_rotation[:3, 0], sampling_values[1]), dtype=np.float32),
            np.asarray((*screen_rotation[:3, 1], sampling_values[2]), dtype=np.float32),
            np.asarray((
                float(width) * 0.5,
                float(height) * 0.5,
                self._effective_screen_curve_half_angle(),
                sampling_values[3],
            ), dtype=np.float32),
        )).astype("<f4", copy=False)
        if values.size != 32 or not np.all(np.isfinite(values)):
            raise ValueError("Vulkan Projection Composer screen transform is invalid")
        return values.tobytes()

    def _projection_screen_sampling_constants(
        self, source: Any, target: Any, *, use_lanczos: bool = False
    ) -> bytes:
        width = int(getattr(source, "width", 0))
        height = int(getattr(source, "height", 0))
        if width <= 0 or height <= 0:
            raise ValueError("Vulkan Projection Composer source size is invalid")
        target_width = int(getattr(target, "width", 0))
        target_height = int(getattr(target, "height", 0))
        if target_width <= 0 or target_height <= 0:
            raise ValueError("Vulkan Projection Composer target size is invalid")
        plan = self._active_screen_sampling_plan
        mode = str(getattr(plan, "mode", "") or "")
        quality_size = getattr(plan, "quality_size", None)
        # The quality chain runs before world-space projection. In the direct
        # path, use EASU for magnification and footprint integration for
        # minification; bilinear magnification was visibly soft and caused
        # fine structures to crawl on the virtual screen.
        if use_lanczos and mode == "upscale_easu" and quality_size is not None:
            quality_width, quality_height = quality_size
            values = (
                -1.0 / float(width),
                1.0 / float(height),
                float(quality_width),
                float(quality_height),
            )
        elif use_lanczos:
            values = (
                1.0 / float(width),
                1.0 / float(height),
                1.0,
                1.0 if mode == "downsample_lanczos_rcas" else 0.0,
            )
        else:
            values = (1.0 / float(width), 1.0 / float(height), 1.0, 0.0)
        return np.asarray(values, dtype="<f4").tobytes()

    def _projection_glow_state(self) -> tuple[int, bytes] | None:
        """Encode the legacy Filament Glow state for Vulkan shaders."""
        mode = self._normalize_filament_glow_mode(self._filament_glow_mode)
        if (
            mode == "off"
            or not self._filament_glow_environment_enabled
            or self._passthrough_backdrop
            or self._filament_screen is None
        ):
            return None
        mode_value = {
            "glow": 1,
            "veil": 2,
            "surround": 3,
        }.get(mode)
        if mode_value is None:
            return None
        glow_multiplier = max(0.0, float(self._filament_glow_intensity_multiplier))
        shell_multiplier = max(
            0.0, float(self._filament_glow_shell_intensity_multiplier)
        )
        if (mode_value == 3 and shell_multiplier <= 0.0) or (
            mode_value != 3 and glow_multiplier <= 0.0
        ):
            return None
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        screen_center, screen_width, screen_height, _rotation = screen
        head = np.asarray(
            self._head_position_w
            if self._head_position_w is not None
            else (0.0, 0.0, 0.0),
            dtype=np.float64,
        )
        screen_long = max(float(screen_width), float(screen_height), 2.4)
        distance = max(
            float(np.linalg.norm(head - np.asarray(screen_center, dtype=np.float64))),
            0.5,
        )
        glow_range = (
            max(float(self._filament_glow_width), 0.75)
            * (screen_long / 2.4)
            * (distance / 2.0)
            * 20.0
        )
        glow_size = (
            float(screen_width) + glow_range * 2.0,
            float(screen_height) + glow_range * 2.0,
        )
        values = np.asarray(
            (
                float(head[0]), float(head[1]), float(head[2]), float(mode_value),
                max(0.0, float(self._filament_glow_intensity)),
                max(0.0, float(self._filament_glow_width)),
                glow_multiplier,
                shell_multiplier,
                float(glow_size[0]),
                float(glow_size[1]),
                float(screen_width) * 0.5,
                float(screen_height) * 0.5,
                max(0.0, float(self._veil_intensity)),
                min(1.0, max(0.0, float(self._veil_alpha))),
                0.0,
                0.0,
                float(self._screen_edge_softening),
                0.0,
                0.0,
                0.0,
                max(0.0, float(self._filament_glow_shell_radius)),
                max(0.0, float(self._filament_glow_shell_height)),
                screen_long,
                distance,
            ),
            dtype="<f4",
        )
        return int(mode_value), values.tobytes()

    def _projection_laser_params(self, hand: int) -> bytes | None:
        """Pack the legacy controller laser transform for Vulkan overlay draw."""
        laser_matrix = self._projection_laser_model(hand)
        if laser_matrix is None:
            return None
        values = np.zeros(20, dtype=np.float32)
        values[:16] = laser_matrix.reshape(-1, order="F")
        values[16] = float(math.fmod(self._frame_now, 1024.0))
        return values.astype("<f4", copy=False).tobytes()

    def _projection_laser_model(self, hand: int) -> np.ndarray | None:
        """Build the legacy beam transform without depending on Filament."""
        hand = int(hand)
        if hand not in (0, 1):
            return None
        grip_matrix = self._grip_mat_l if hand == 0 else self._grip_mat_r
        aim_matrix = self._aim_mat_l if hand == 0 else self._aim_mat_r
        last_move = self._laser_last_move_l if hand == 0 else self._laser_last_move_r
        if (
            grip_matrix is None
            or aim_matrix is None
            or (
                not self._physical_input_override
                and self._frame_now - float(last_move) > self._LASER_HIDE_AFTER
            )
        ):
            return None
        origin, direction = self._controller_visual_ray(hand)
        if origin is None or direction is None:
            return None
        right_axis = aim_matrix[:3, 0].astype(np.float64)
        right_axis /= max(float(np.linalg.norm(right_axis)), 1e-8)
        beam_origin = origin.astype(np.float64) + direction * 0.11
        normal_axis = np.cross(right_axis, direction)
        normal_axis /= max(float(np.linalg.norm(normal_axis)), 1e-8)
        right_axis = np.cross(direction, normal_axis)
        right_axis /= max(float(np.linalg.norm(right_axis)), 1e-8)
        laser_matrix = np.eye(4, dtype=np.float32)
        laser_matrix[:3, 0] = (right_axis * 0.006).astype(np.float32)
        laser_matrix[:3, 1] = (direction * 0.4).astype(np.float32)
        laser_matrix[:3, 2] = (normal_axis * 0.006).astype(np.float32)
        laser_matrix[:3, 3] = beam_origin.astype(np.float32)
        return laser_matrix

    def _projection_controller_proxy_params(self) -> bytes | None:
        """Pack both profile-calibrated OpenXR grip poses for the Vulkan proxy."""
        if not self._vulkan_controller_proxy_enabled:
            return None
        offset = np.eye(4, dtype=np.float32)
        offset[:3, 3] = np.asarray(
            self._controller_calibration_offset, dtype=np.float32
        )
        rotation = euler_to_mat4(
            0.0, math.radians(self._controller_calibration_rotation_deg), 0.0
        ).astype(np.float32)
        values = np.zeros(72, dtype=np.float32)
        visible_count = 0
        for hand, grip_matrix in enumerate((self._grip_mat_l, self._grip_mat_r)):
            last_move = (
                self._laser_last_move_l if hand == 0 else self._laser_last_move_r
            )
            if (
                grip_matrix is None
                or (
                    not self._physical_input_override
                    and self._frame_now - float(last_move) > self._LASER_HIDE_AFTER
                )
            ):
                continue
            matrix = np.asarray(grip_matrix, dtype=np.float32)
            if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
                continue
            matrix = matrix @ rotation @ offset
            values[hand * 16 : (hand + 1) * 16] = matrix.reshape(-1, order="F")
            values[64 + hand] = 1.0
            visible_count += 1
            laser_matrix = self._projection_laser_model(hand)
            if laser_matrix is not None:
                start = 32 + hand * 16
                values[start : start + 16] = laser_matrix.reshape(-1, order="F")
                values[69 + hand] = 1.0
        if visible_count == 0:
            return None
        values[68] = float(math.fmod(self._frame_now, 1024.0))
        return values.astype("<f4", copy=False).tobytes()

    def _apply_vulkan_projection_sampling(
        self,
        frame: VulkanStereoOutputFrame,
        *,
        quality_chain_enabled: bool = True,
    ) -> None:
        screen_pass = self._vulkan_projection_screen_pass
        if screen_pass is None:
            return
        metadata = frame.metadata or {}
        try:
            if not quality_chain_enabled:
                screen_pass.set_sampling_config(
                    min_lod=0.0,
                    max_lod=0.0,
                    mip_lod_bias=0.0,
                    rcas_sharpness=0.0,
                )
                return
            max_lod = metadata.get("vulkan_projection_max_lod", 0.35)
            plan = self._active_screen_sampling_plan
            if (
                plan is not None
                and plan.mode == "native_mip"
                and not self._rocm_backend
            ):
                # The source mip chain must expose the levels needed to filter
                # this screen's actual projected footprint.
                max_lod = max(
                    float(max_lod),
                    math.log2(max(1.0, float(plan.filter_scale))),
                )
            screen_pass.set_sampling_config(
                min_lod=metadata.get("vulkan_projection_min_lod", 0.0),
                max_lod=max_lod,
                mip_lod_bias=metadata.get("vulkan_projection_mip_lod_bias", -0.35),
                rcas_sharpness=metadata.get("vulkan_projection_rcas_sharpness", 0.5),
            )
        except (TypeError, ValueError):
            return

    def _resolve_filament_multiview_hdr(
        self,
        acquired_images: list[tuple[_EyeSwapchain, int]],
        wait_semaphores: list[Any] | tuple[Any, ...],
        *,
        projection_draws: list[dict[str, Any]] | None = None,
        load_target: bool = False,
    ) -> int:
        if (
            self.vulkan is None
            or self._filament_multiview_current is None
            or len(acquired_images) not in {1, 2}
        ):
            raise RuntimeError("Filament multiview HDR resolve has no valid targets")
        layered = len(acquired_images) == 1 and acquired_images[0][0].array_size >= 2
        single_sbs = bool(
            len(acquired_images) == 1
            and self._single_sbs_projection_active
            and acquired_images[0][0].sbs_split
        )
        if self._vulkan_projection_screen_pass is None:
            raise RuntimeError("Vulkan projection pass is unavailable")
        if projection_draws is None:
            projection_draws = []
            for eye_index in range(2):
                target_eye, image_index, array_layer, target_rect = (
                    self._projection_target_for_eye(
                        acquired_images,
                        eye_index,
                        layered=layered,
                        single_sbs=single_sbs,
                    )
                )
                projection_draws.append({
                    "target": target_eye.resources[image_index],
                    "array_layer": array_layer,
                    "target_rect": target_rect,
                    "frame_slot": int(self.frame_count) % 3,
                })
        timeline = self._vulkan_projection_screen_pass.submit_filament_hdr(
            projection_draws,
            tuple(self._filament_multiview_current.layer_resources),
            exposure_ev=float(self._filament_scene_exposure),
            wait_semaphores=wait_semaphores,
            load_target=bool(load_target),
        )
        self._filament_multiview_finished_consumed = True
        if self._filament_multiview_current_slot is not None:
            self._filament_multiview_slot_timelines[
                self._filament_multiview_current_slot
            ] = int(timeline)
        if not getattr(self, "_filament_multiview_hdr_resolve_logged", False):
            self._filament_multiview_hdr_resolve_logged = True
            print(
                "[OpenXRViewer] Filament multiview HDR resolve active: "
                f"exposure_ev={self._filament_scene_exposure:.2f} "
                "tone_mapper=LINEAR targets=per_eye_projection",
                flush=True,
            )
        return int(timeline)

    @staticmethod
    def _is_rocm_backend() -> bool:
        """Return whether the torch compute backend is ROCm/HIP."""
        try:
            import torch

            return bool(getattr(torch.version, "hip", None))
        except Exception:
            return False

    def _recommended_openxr_render_scale(self) -> float:
        """Resolve the selected headset's panel-to-eye-buffer scale.

        Auto mode must not collapse every headset to the runtime's 1.0x eye
        buffer. Pico 4, for example, needs 1.44x to match its panel sampling;
        otherwise the virtual screen is visibly soft and fine patterns crawl.
        Swapchain creation still clamps the result to the runtime recommended
        and maximum extents.
        """
        return max(
            OPENXR_RENDER_SCALE_MIN,
            min(
                OPENXR_RENDER_SCALE_MAX,
                float(self._headset_preset.recommended_render_scale),
            ),
        )

    def _activate_rocm_openxr_stable_path(self) -> None:
        """Apply the validated AMD/VDXR overlay isolation after XR starts."""
        if not self._rocm_openxr_stable_path:
            return
        self._rocm_openxr_runtime_active = True
        self._vulkan_controller_proxy_enabled = True
        none_brand = select_controller_brand(self._controller_brands, "None")
        if none_brand is not None:
            self._controller_brand = none_brand
            self._controller_calibration_offset = np.asarray(
                none_brand.offset, dtype=np.float64
            )
            self._controller_calibration_rotation_deg = float(
                none_brand.rotation_deg
            )
        print(
            "[OpenXRViewer] ROCm stable path: Vulkan controller proxy active; "
            "Filament controller GLBs and tool quads disabled "
            "(set D2S_ROCM_DISABLE_OPENXR_OVERLAYS=0 or "
            "D2S_ROCM_ENABLE_OPENXR_OVERLAYS=1 to restore overlays)",
            flush=True,
        )

    def _projection_target_for_eye(
        self,
        acquired_images: list[tuple[_EyeSwapchain, int]],
        eye_index: int,
        *,
        layered: bool,
        single_sbs: bool,
    ) -> tuple[_EyeSwapchain, int, int, tuple[int, int, int, int]]:
        if single_sbs:
            eye, image_index = acquired_images[0]
            eye_width = int(eye.width) // 2
            return (
                eye,
                image_index,
                0,
                (eye_width * int(eye_index), 0, eye_width, int(eye.height)),
            )
        if layered:
            eye, image_index = acquired_images[0]
            return (
                eye,
                image_index,
                int(eye_index),
                (0, 0, int(eye.width), int(eye.height)),
            )
        eye, image_index = acquired_images[eye_index]
        return (
            eye,
            image_index,
            0,
            (0, 0, int(eye.width), int(eye.height)),
        )

    def _render_vulkan_projection_composer(
        self,
        frame: VulkanStereoOutputFrame,
        acquired_images: list[tuple[_EyeSwapchain, int]],
        views: list[Any],
        filament_wait_semaphores: list[Any] | tuple[Any, ...] = (),
        filament_hdr_sources: list[Any] | tuple[Any, ...] = (),
        controller_underlay: bool = False,
        skip_screen: bool = False,
        clear_glow_target: bool = False,
    ) -> int:
        if self.vulkan is None or len(acquired_images) not in {1, 2}:
            raise RuntimeError("Vulkan Projection Composer has no valid targets")
        diagnostic = _env_flag("D2S_VULKAN_PROJECTION_COMPOSER_EYE_DIAGNOSTIC")
        layered = len(acquired_images) == 1 and acquired_images[0][0].array_size >= 2
        single_sbs = bool(
            len(acquired_images) == 1
            and self._single_sbs_projection_active
            and acquired_images[0][0].sbs_split
        )
        if diagnostic:
            target_eye, image_index = acquired_images[0]
            colors = ((1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0))
            timelines = []
            for eye_index, color in enumerate(colors):
                eye_target, target_index = (
                    (target_eye, image_index)
                    if layered
                    else acquired_images[eye_index]
                )
                timelines.append(
                    self.vulkan.clear_color_image(
                        eye_target.resources[target_index].image,
                        color,
                        base_array_layer=eye_index if layered else 0,
                    )
                )
            print(
                "[OpenXRViewer] Vulkan projection composer eye diagnostic: "
                f"left=red layer={0 if layered else 'eye0'} "
                f"right=green layer={1 if layered else 'eye1'}",
                flush=True,
            )
            self._vulkan_projection_composer_frame_id = int(frame.frame_id)
            self._vulkan_projection_composer_active = True
            return max(timelines)
        if len(views) < 2:
            raise RuntimeError("Vulkan Projection Composer requires two views")
        prepare_source = (frame.metadata or {}).get(
            "_vulkan_source_prepare_for_sampling"
        )
        if not callable(prepare_source):
            raise RuntimeError(
                "Vulkan Projection Composer source preparation is unavailable"
            )
        source_inputs = (frame.left_eye, frame.right_eye)
        source_ready_timeline = int(getattr(frame, "ready_timeline", None) or 0)
        status = (
            layered,
            int(source_inputs[0].width),
            int(source_inputs[0].height),
            int(acquired_images[0][0].width),
            int(acquired_images[0][0].height),
            bool(self._screen_curved),
        )
        if status != self._last_vulkan_projection_composer_status:
            self._last_vulkan_projection_composer_status = status
            print(
                "[OpenXRViewer] Vulkan projection composer active: "
                f"mode=graphics_triangle_strip layered={layered} "
                f"source={status[1]}x{status[2]} "
                f"target={status[3]}x{status[4]} curved={status[5]}",
                flush=True,
            )
        if self._vulkan_projection_screen_pass is None:
            raise RuntimeError("Vulkan projection pass is unavailable")
        depth_sampling_timeline = 0
        depth_sampling_active = False
        self._vulkan_projection_laser_depth_available = False
        # Filament remains the owner of controller laser rendering.  The
        # Vulkan depth-laser experiment is intentionally disabled while the
        # producer output contract is being migrated.
        if self._vulkan_projection_laser_depth_available and (
            not self._multiview_active
            and self._filament_depth_attachments_bound
            and len(filament_wait_semaphores) == 2
        ):
            try:
                depth_sampling_active = bool(
                    self._vulkan_projection_screen_pass.set_laser_depth_attachments(
                        self._filament_depth_attachments
                    )
                )
                prepare_depth = getattr(
                    self.vulkan, "prepare_external_depth_for_sampling", None
                )
                if depth_sampling_active and callable(prepare_depth):
                    for eye_index, semaphore in enumerate(filament_wait_semaphores):
                        depth_sampling_timeline = max(
                            int(depth_sampling_timeline),
                            int(
                                prepare_depth(
                                    self._filament_depth_attachments[eye_index].resource,
                                    wait_semaphore=semaphore,
                                )
                            ),
                        )
                    self._vulkan_projection_laser_depth_available = True
                    filament_wait_semaphores = ()
                else:
                    depth_sampling_active = False
            except Exception as exc:
                depth_sampling_active = False
                self._vulkan_projection_laser_depth_available = False
                print(
                    "[OpenXRViewer] Vulkan projection depth sampling skipped: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        self._apply_vulkan_projection_sampling(
            frame,
            quality_chain_enabled=(
                self._vulkan_projection_quality_chain_requested
                and self._rocm_projection_quality_chain_enabled
                and not bool((frame.metadata or {}).get("output_quality_applied", 0))
            ),
        )
        plan = self._active_screen_sampling_plan
        use_quality_mip = bool(
            self._vulkan_projection_quality_chain_requested
            and self._rocm_projection_quality_chain_enabled
            and plan is not None
            and not skip_screen
            and not bool((frame.metadata or {}).get("output_quality_applied", 0))
        )
        projection_draws = []
        source_crop_uv = self._screen_crop_uv()
        glow_source = (frame.metadata or {}).get("glow_vulkan_image")
        glow_state = (
            None if skip_screen and self._quad_glow_active else self._projection_glow_state()
        )
        if glow_source is not None:
            self._last_vulkan_glow_source = glow_source
        elif self._last_vulkan_glow_source is not None:
            # A cached frame can be resubmitted without metadata from the
            # producer. The current Glow slot is still valid until the next
            # compute publish; reuse it instead of dropping Glow for one frame.
            glow_source = self._last_vulkan_glow_source
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc(
                    "openxr_vulkan_composer_glow_source_fallback", 1
                )
        if self._on_breakdown_inc is not None:
            if glow_source is None:
                self._on_breakdown_inc("openxr_vulkan_composer_glow_source_missing", 1)
            if glow_state is None:
                self._on_breakdown_inc("openxr_vulkan_composer_glow_state_missing", 1)
        controller_proxy_params = self._projection_controller_proxy_params()
        for eye_index, source in enumerate(source_inputs):
            # The screen Quad copy already owns the source image. Re-preparing
            # it here would signal the same external semaphore twice.
            wait_semaphore = None if skip_screen else prepare_source(frame.frame_id, eye_index)
            draw_prepare_started = time.perf_counter()
            target_eye, image_index, array_layer, target_rect = (
                self._projection_target_for_eye(
                    acquired_images,
                    eye_index,
                    layered=layered,
                    single_sbs=single_sbs,
                )
            )
            sampling_constants = self._projection_screen_sampling_constants(
                source,
                target_eye.resources[image_index],
                use_lanczos=not use_quality_mip,
            )
            screen_push_constants = self._projection_screen_push_constants(
                views[eye_index], sampling_constants
            )
            projection_draw = {
                "source": source,
                "target": target_eye.resources[image_index],
                "array_layer": array_layer,
                "target_rect": target_rect,
                "eye_index": eye_index,
                "frame_slot": int(self.frame_count) % 3,
                "push_constants": screen_push_constants,
                "source_crop_uv": source_crop_uv,
                "edge_softening": self._screen_edge_softening,
                "clear_color": self.config.clear_color,
                "wait_semaphore": wait_semaphore,
                "screen_underlay": controller_underlay,
            }
            laser_params = (
                self._projection_laser_params(eye_index)
                if self._vulkan_projection_laser_depth_available
                else None
            )
            if laser_params is not None:
                projection_draw["laser_params"] = laser_params
                projection_draw["laser_push_constants"] = screen_push_constants[:64]
            if controller_proxy_params is not None:
                projection_draw["controller_proxy_params"] = controller_proxy_params
                projection_draw["controller_proxy_push_constants"] = (
                    screen_push_constants[:64]
                )
            if glow_source is not None and glow_state is not None:
                projection_draw["glow_source"] = glow_source
                projection_draw["glow_push_constants"] = screen_push_constants
                projection_draw["glow_mode"] = glow_state[0]
                projection_draw["glow_params"] = glow_state[1]
                projection_draw["glow_curved"] = bool(self._screen_curved)
            projection_draws.append(projection_draw)
            if self._on_breakdown_add_time is not None:
                self._on_breakdown_add_time(
                    "openxr_vulkan_composer_draw_prepare",
                    time.perf_counter() - draw_prepare_started,
                )
        panorama_source = self._ensure_vulkan_panorama_source()
        panorama_timeline = 0
        if panorama_source is not None:
            for eye_index, draw in enumerate(projection_draws):
                draw["panorama_push_constants"] = self._panorama_push_constants(views[eye_index])
                draw["panorama_source_ready"] = True
            panorama_timeline = self._vulkan_projection_screen_pass.submit_panorama(
                projection_draws, panorama_source, wait_for_timeline=0
            )
        filament_hdr_timeline = 0
        # AMD/ROCm: the deferred (LOAD) resolve overwrites the composed SBS
        # screen with an empty/black Filament slot pass -> all-black picture
        # (bisected: glow off = resolve-first = picture OK; glow on +
        # resolve-first needs to be tested). NVIDIA keeps the formal
        # controller/env -> glow -> SBS order; ROCm resolves first and draws
        # glow+SBS over it.
        rocm_resolve_first = bool(self._is_rocm_backend())
        defer_filament_resolve = bool(
            filament_hdr_sources
            and all("glow_source" in draw for draw in projection_draws)
            and not self._filament_projection_only
            and not rocm_resolve_first
        )
        if filament_hdr_sources and not defer_filament_resolve:
            # A live GLB -> panorama switch keeps the Filament engine for
            # controllers.  Preserve the panorama that was rendered into the
            # Projection target before resolving that transparent foreground;
            # the clear resolve is only valid when Filament is the first pass.
            filament_hdr_timeline = self._resolve_filament_multiview_hdr(
                acquired_images,
                filament_wait_semaphores,
                projection_draws=projection_draws,
                load_target=bool(panorama_timeline),
            )
            filament_wait_semaphores = ()
        if self._filament_projection_only and filament_hdr_timeline:
            if not getattr(self, "_filament_projection_only_logged", False):
                self._filament_projection_only_logged = True
                print(
                    "[OpenXRViewer] Filament projection-only diagnostic active: "
                    "SBS/Glow Vulkan overlays skipped",
                    flush=True,
                )
            self._vulkan_projection_composer_frame_id = int(frame.frame_id)
            self._vulkan_projection_composer_active = True
            return int(filament_hdr_timeline)
        laser_prepare_status = (
            "owner=filament "
            f"vulkan_depth={int(self._vulkan_projection_laser_depth_available)} "
            f"draws={sum(1 for draw in projection_draws if 'laser_params' in draw)} "
            f"aim_l={int(self._aim_mat_l is not None)} aim_r={int(self._aim_mat_r is not None)} "
            f"grip_l={int(self._grip_mat_l is not None)} grip_r={int(self._grip_mat_r is not None)}"
        )
        if laser_prepare_status != self._last_vulkan_projection_laser_prepare_status:
            self._last_vulkan_projection_laser_prepare_status = laser_prepare_status
            print(
                "[OpenXRViewer] Vulkan projection laser prepare: "
                f"{laser_prepare_status}",
                flush=True,
            )
        submit_started = time.perf_counter()
        timeline = None
        surround_timeline = 0
        surround_requested = bool(
            glow_state is not None
            and glow_state[0] == 3
            and all("glow_source" in draw for draw in projection_draws)
        )
        if os.environ.get("D2S_OPENXR_DISABLE_GLOW_DRAW"):
            # Diagnostic: isolate whether the composer's glow draw pass (sampling
            # the glow image with the glow fragment pipeline) breaks the Virtual
            # Desktop session; the screen-light reduction is kept.
            surround_requested = False
        surround_active = False
        if surround_requested:
            # Match the legacy Filament scene split: Surround is room/background
            # emission and must be occluded by the opaque SBS surface.  The
            # Glow and Veil are foreground effects drawn afterward.
            try:
                surround_timeline = (
                    self._vulkan_projection_screen_pass.submit_stereo_glow(
                        projection_draws,
                        wait_for_timeline=int(filament_hdr_timeline),
                        clear_target=not bool(filament_hdr_timeline),
                    )
                )
                surround_active = True
                self._last_vulkan_projection_glow_error = None
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_vulkan_composer_glow", 1)
                    self._on_breakdown_inc("openxr_vulkan_composer_glow_draw", 1)
                if os.environ.get("D2S_GLOW_DIAGNOSTIC"):
                    print(
                        "[OpenXRViewer] Glow draw: surround pass executed "
                        f"mode={glow_state[0]} draws={len(projection_draws)}",
                        flush=True,
                    )
            except Exception as exc:
                glow_error = (type(exc).__name__, str(exc))
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_vulkan_composer_glow_skip", 1)
                if glow_error != self._last_vulkan_projection_glow_error:
                    self._last_vulkan_projection_glow_error = glow_error
                    print(
                        "[OpenXRViewer] Vulkan projection Surround skipped: "
                        f"{glow_error[0]}: {glow_error[1]}",
                        flush=True,
                    )
        if (
            not surround_requested
            and not os.environ.get("D2S_OPENXR_DISABLE_GLOW_DRAW")
            and all("glow_source" in draw for draw in projection_draws)
        ):
            # Formal ordering is controller/environment -> Glow -> SBS screen.
            # Drawing Glow after the screen lets the translucent effect cover
            # opaque controller pixels in the Filament multiview source.
            try:
                surround_timeline = self._vulkan_projection_screen_pass.submit_stereo_glow(
                    projection_draws,
                    wait_for_timeline=int(filament_hdr_timeline),
                    clear_target=clear_glow_target and panorama_source is None,
                )
                surround_active = True
                self._last_vulkan_projection_glow_error = None
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_vulkan_composer_glow", 1)
                    self._on_breakdown_inc("openxr_vulkan_composer_glow_draw", 1)
                if os.environ.get("D2S_GLOW_DIAGNOSTIC"):
                    print(
                        "[OpenXRViewer] Glow draw: glow/veil pass executed "
                        f"mode={glow_state[0]} draws={len(projection_draws)}",
                        flush=True,
                    )
            except Exception as exc:
                glow_error = (type(exc).__name__, str(exc))
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_vulkan_composer_glow_skip", 1)
                if glow_error != self._last_vulkan_projection_glow_error:
                    self._last_vulkan_projection_glow_error = glow_error
                    print(
                        "[OpenXRViewer] Vulkan projection Glow skipped: "
                        f"{glow_error[0]}: {glow_error[1]}",
                        flush=True,
                    )
        if use_quality_mip:
            try:
                timeline = self._vulkan_projection_screen_pass.try_submit_stereo_quality_mip(
                    projection_draws,
                    mode=plan.mode,
                    filter_scale=plan.filter_scale,
                    upscale_scale=plan.upscale_scale,
                    quality_width=plan.quality_width,
                    quality_height=plan.quality_height,
                    load_target=bool(
                        surround_active
                        or filament_hdr_timeline
                        or filament_wait_semaphores
                        or depth_sampling_timeline
                        or panorama_timeline
                    ),
                        wait_for_timeline=max(
                            int(surround_timeline),
                            int(depth_sampling_timeline),
                            int(panorama_timeline),
                            source_ready_timeline,
                        ),
                    extra_wait_semaphores=filament_wait_semaphores,
                )
            except Exception as exc:
                print(
                    "[OpenXRViewer] Vulkan projection quality chain skipped: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        if self._on_breakdown_inc is not None and use_quality_mip:
            if timeline is not None:
                self._on_breakdown_inc("openxr_vulkan_composer_quality", 1)
            else:
                self._on_breakdown_inc("openxr_vulkan_composer_quality_skip", 1)
        if timeline is None:
            timeline = self._vulkan_projection_screen_pass.submit_stereo(
                projection_draws,
                skip_screen=skip_screen,
                load_target=bool(
                    surround_active
                    or filament_hdr_timeline
                    or filament_wait_semaphores
                    or depth_sampling_timeline
                    or panorama_timeline
                    or controller_underlay
                ),
                extra_wait_semaphores=filament_wait_semaphores,
                wait_for_timeline=max(
                    int(surround_timeline),
                    int(depth_sampling_timeline),
                    int(panorama_timeline),
                    source_ready_timeline,
                ),
            )
        if defer_filament_resolve:
            # The formal foreground order is Glow -> SBS -> Filament
            # controller/environment -> laser. Use the LOAD overlay pass so
            # HDR resolve does not clear the already-composed screen.
            filament_hdr_timeline = self._resolve_filament_multiview_hdr(
                acquired_images,
                filament_wait_semaphores,
                projection_draws=projection_draws,
                load_target=True,
            )
            filament_wait_semaphores = ()
        if any("laser_params" in draw for draw in projection_draws):
            try:
                timeline = self._vulkan_projection_screen_pass.submit_stereo_laser(
                    projection_draws,
                    wait_for_timeline=int(timeline),
                )
                self._last_vulkan_projection_laser_error = None
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_vulkan_composer_laser", 1)
            except Exception as exc:
                laser_error = (type(exc).__name__, str(exc))
                if laser_error != self._last_vulkan_projection_laser_error:
                    self._last_vulkan_projection_laser_error = laser_error
                    print(
                        "[OpenXRViewer] Vulkan projection laser skipped: "
                        f"{laser_error[0]}: {laser_error[1]}",
                        flush=True,
                    )
        elif (
            not self._vulkan_controller_proxy_enabled
            and (
                self.filament_bridge is None
                or not getattr(self.filament_bridge, "laser_abi_available", False)
            )
        ):
            if self._last_vulkan_projection_laser_depth_status != "unavailable":
                self._last_vulkan_projection_laser_depth_status = "unavailable"
                print(
                    "[OpenXRViewer] Controller laser unavailable: "
                    "Filament laser ABI is not available",
                    flush=True,
                )
        if any("controller_proxy_params" in draw for draw in projection_draws):
            timeline = self._vulkan_projection_screen_pass.submit_stereo_controller_proxy(
                projection_draws,
                wait_for_timeline=int(timeline),
            )
        if depth_sampling_active:
            release_depth = getattr(
                self.vulkan, "release_external_depth_from_sampling", None
            )
            if callable(release_depth):
                for attachment in self._filament_depth_attachments:
                    timeline = max(
                        int(timeline),
                        int(
                            release_depth(
                                attachment.resource,
                                wait_for_timeline=int(timeline),
                            )
                        ),
                    )
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_vulkan_composer_submit",
                time.perf_counter() - submit_started,
            )
            submit_profile = self._vulkan_projection_screen_pass.last_submit_profile
            for stage, metric in (
                ("fence_wait", "openxr_vulkan_composer_fence_wait"),
                ("record", "openxr_vulkan_composer_record"),
                ("queue_submit", "openxr_vulkan_composer_queue_submit"),
            ):
                if stage in submit_profile:
                    self._on_breakdown_add_time(metric, submit_profile[stage])
            if self._on_breakdown_inc is not None:
                for stage, metric in (
                    ("mip_template_hit", "openxr_vulkan_mip_template_hit"),
                    ("mip_template_new", "openxr_vulkan_mip_template_new"),
                    (
                        "render_pass_template_hit",
                        "openxr_vulkan_render_pass_template_hit",
                    ),
                    (
                        "render_pass_template_new",
                        "openxr_vulkan_render_pass_template_new",
                    ),
                    (
                        "image_barrier_template_hit",
                        "openxr_vulkan_image_barrier_template_hit",
                    ),
                    (
                        "image_barrier_template_new",
                        "openxr_vulkan_image_barrier_template_new",
                    ),
                ):
                    if stage in submit_profile:
                        self._on_breakdown_inc(metric, submit_profile[stage])
        self._vulkan_projection_composer_frame_id = int(frame.frame_id)
        self._vulkan_projection_composer_active = True
        # Visual regression: one shot, capture the composed swapchain target
        # plus its source right after the final submission, before the frame
        # is released. Armed only when the runtime metadata requests a dump.
        if (
            not self._visual_regression_capture_failed
            and (frame.metadata or {}).get("visual_regression_dir")
            and not self._visual_regression_capture_eyes
        ):
            for draw in projection_draws:
                eye_index = int(draw.get("eye_index", 0))
                if eye_index in self._visual_regression_capture_eyes:
                    continue
                source_resource = draw.get("source")
                projection_resource = draw.get("target")
                if source_resource is None or projection_resource is None:
                    continue
                state = self.vulkan.image_state(source_resource.image)
                self._maybe_capture_visual_regression_frame(
                    frame,
                    eye_index=eye_index,
                    source_resource=source_resource,
                    projection_resource=projection_resource,
                    projection_array_layer=int(draw.get("array_layer", 0)),
                    source_layout=int(state.layout),
                    source_access_mask=int(state.access_mask),
                    source_stage_mask=int(state.stage_mask),
                )
        if isinstance(frame, VulkanStereoOutputFrame):
            frame.metadata["_vulkan_projection_completion_timeline"] = int(timeline)
        return int(timeline)

    def _try_enable_filament_multiview(self, bridge: Any) -> bool:
        if not (
            getattr(bridge, "multiview_abi_available", False)
            and getattr(bridge, "multiview_supported", False)
            and getattr(bridge, "multiview_depth_swapchain_abi_available", False)
            and getattr(bridge, "image_ready_semaphore_abi_available", False)
            and getattr(bridge, "finished_drawing_semaphore_abi_available", False)
            and self.vulkan is not None
            and (len(self.swapchains) == 2 or self._single_sbs_projection_active)
            and self._vulkan_projection_composer_requested
            and self._filament_multiview_requested
        ):
            return False
        if self._single_sbs_projection_active:
            extents = self._single_sbs_eye_extents
            if extents is None:
                return False
            left_extent, right_extent = extents
            left_width, left_height = left_extent
            right_width, right_height = right_extent
        else:
            left, right = self.swapchains
            left_width, left_height = left.width, left.height
            right_width, right_height = right.width, right.height
        if (left_width, left_height) != (right_width, right_height):
            print(
                "[OpenXRViewer] Filament multiview unavailable: eye extents differ",
                flush=True,
            )
            return False
        vk = self.vulkan.vk
        hdr_format = int(vk.VK_FORMAT_R16G16B16A16_SFLOAT)
        hdr_images: list[VulkanTransientImage] = []
        depth_attachment: VulkanDepthAttachment | None = None
        ready_semaphores: list[Any] = []
        try:
            depth_attachment = VulkanDepthAttachment(
                self.vulkan,
                left_width,
                left_height,
                label="filament-multiview-depth",
                array_layers=2,
            )
            for slot in range(3):
                hdr_images.append(
                    VulkanTransientImage(
                        self.vulkan,
                        left_width,
                        left_height,
                        format=hdr_format,
                        array_layers=2,
                        label=f"filament-multiview-hdr-slot{slot}",
                    )
                )
                ready_semaphores.append(
                    vk.vkCreateSemaphore(
                        self.vulkan.device,
                        vk.VkSemaphoreCreateInfo(
                            sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                        ),
                        None,
                    )
                )
            bridge.create_stereo_swapchain_with_depth(
                (image.image for image in hdr_images),
                format=hdr_format,
                width=left_width,
                height=left_height,
                depth_image=depth_attachment.image,
                depth_format=depth_attachment.format,
            )
        except Exception as exc:
            if depth_attachment is not None:
                depth_attachment.close()
            for image in hdr_images:
                image.close()
            for semaphore in ready_semaphores:
                try:
                    vk.vkDestroySemaphore(self.vulkan.device, semaphore, None)
                except Exception:
                    pass
            print(
                "[OpenXRViewer] Filament multiview fallback: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return False
        # Keep one projection layer for VDXR and other runtimes. The native
        # multiview foreground view already contains controller models, lasers,
        # and the B-button guide. A second array-backed controller projection
        # layer can be rejected by VDXR at xrEndFrame after GPU work succeeds.
        self._controller_composition_swapchain = None
        self._filament_depth_attachments = [depth_attachment]
        self._filament_depth_attachments_bound = True
        self._filament_multiview_hdr_images = hdr_images
        self._filament_multiview_ready_semaphores = ready_semaphores
        self._filament_multiview_slot_timelines = [0] * len(hdr_images)
        self._filament_multiview_slot = 0
        self._filament_multiview_current = None
        self._filament_multiview_current_slot = None
        self._filament_multiview_finished_consumed = False
        print(
            "[OpenXRViewer] Filament projection path: "
            f"multiview_hdr slots={len(hdr_images)} array_size=2 "
            f"format=R16G16B16A16_SFLOAT extent={left_width}x{left_height} "
            f"depth_layers=2 depth_format={depth_attachment.format} "
            "controllers=foreground_projection",
            flush=True,
        )
        return True

    def _initialize_msdf_text_atlas(self) -> None:
        """Load the shared atlas for the MSDF-to-Quad OSD path."""
        try:
            atlas = MsdfFontAtlas()
        except Exception as exc:
            self._msdf_font_atlas = None
            print(
                "[OpenXRViewer] MSDF atlas unavailable; "
                f"using legacy Quad text ({type(exc).__name__}: {exc})",
                flush=True,
            )
            return
        self._msdf_font_atlas = atlas
        print(
            "[OpenXRViewer] MSDF atlas loaded for Quad OSD: "
            f"pages={len(atlas.pages)} glyphs={len(atlas.glyphs)} "
            f"distance_range={atlas.distance_range:g}",
            flush=True,
        )

    def _sync_screen_aspect_to_frame(self, output_frame: Any) -> None:
        """Auto-fit the screen quad height to the content aspect ratio.

        The screen quad defaults to a 16:9 height; sources with any other
        aspect (16:10 windows, ultrawide, portrait) would be stretched to fill
        it. Width (user-adjustable) is kept; only the height follows the
        actual frame aspect.
        """
        if self._filament_screen is None or output_frame is None:
            return
        metadata = dict(getattr(output_frame, "metadata", None) or {})

        def metadata_size(value: Any) -> tuple[int, int] | None:
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                try:
                    width, height = int(value[0]), int(value[1])
                except (TypeError, ValueError):
                    return None
                return (width, height) if width > 0 and height > 0 else None
            text = str(value or "").strip().lower()
            if "x" not in text:
                return None
            left, right = text.split("x", 1)
            try:
                width, height = int(left), int(right)
            except ValueError:
                return None
            return (width, height) if width > 0 and height > 0 else None

        size = next(
            (
                metadata_size(metadata.get(key))
                for key in ("capture_size", "source_size", "input_size", "render_size")
                if metadata_size(metadata.get(key)) is not None
            ),
            None,
        )
        if size is None:
            eye = getattr(output_frame, "left_eye", None)
            if eye is not None:
                try:
                    size = (int(eye.width), int(eye.height))
                except (AttributeError, TypeError, ValueError):
                    size = None
        if size is None or size[0] <= 0 or size[1] <= 0:
            return
        aspect = float(size[0]) / float(size[1])
        position, width, height, rotation = self._filament_screen
        if width <= 0.0:
            return
        fitted = float(width) / aspect
        if abs(fitted - height) / max(float(height), 1e-6) > 0.005:
            self._filament_screen = (
                position,
                float(width),
                fitted,
                rotation,
            )

    def _screen_oversample_factor(self) -> float:
        return max(
            1.0,
            min(
                2.0,
                _env_number(
                    "D2S_OPENXR_SCREEN_OVERSAMPLE",
                    self.config.screen_oversample,
                    minimum=1.0,
                ),
            ),
        )

    def _apply_screen_sampling_policy(
        self,
        output_frame: VulkanStereoOutputFrame | None,
        views: list[Any] | None = None,
    ) -> ScreenSamplingPlan | None:
        """Choose the GPU quality image from the actual projected screen footprint."""
        if output_frame is None or self._filament_screen is None:
            return None
        metadata = dict(output_frame.metadata or {})

        def metadata_size(value: Any) -> tuple[int, int] | None:
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                try:
                    width, height = int(value[0]), int(value[1])
                except (TypeError, ValueError):
                    return None
                return (width, height) if width > 0 and height > 0 else None
            text = str(value or "").strip().lower()
            if "x" not in text:
                return None
            left, right = text.split("x", 1)
            try:
                width, height = int(left), int(right)
            except ValueError:
                return None
            return (width, height) if width > 0 and height > 0 else None

        # The sampling policy must describe the texture that the projection
        # composer actually samples. capture_size can differ after the GUI 4K
        # render-scale policy and is retained only as source diagnostics.
        source = output_frame.left_eye
        eye_size = (
            int(getattr(source, "width", 0)),
            int(getattr(source, "height", 0)),
        )
        source_size = eye_size if eye_size[0] > 0 and eye_size[1] > 0 else None
        if source_size is None:
            source_size = next(
                (
                    metadata_size(metadata.get(key))
                    for key in ("render_size", "source_size", "input_size", "capture_size")
                    if metadata_size(metadata.get(key)) is not None
                ),
                None,
            )
        if source_size is None:
            return None
        try:
            footprints = ()
            targets = self._projection_eye_extents()
            if views is not None and len(views) >= 2 and len(targets) >= 2:
                footprints = tuple(
                    self._screen_footprint_pixels(views[index], targets[index])
                    for index in range(2)
                )
            valid_footprints = tuple(item for item in footprints if item is not None)
            if valid_footprints:
                footprint_width = max(item[0] for item in valid_footprints)
                footprint_height = max(item[1] for item in valid_footprints)
                plan = build_projection_screen_sampling_plan(
                    source_size[0],
                    source_size[1],
                    footprint_width,
                    footprint_height,
                    oversample=self._screen_oversample_factor(),
                )
            else:
                # Compatibility fallback for callers without view geometry.
                plan = build_screen_sampling_plan(
                    source_size[0],
                    source_size[1],
                    self._headset_preset.resolution_tier_k,
                )
        except (TypeError, ValueError):
            return None
        if int(metadata.get("output_quality_applied", 0) or 0):
            # Eye images already passed through the shared Lanczos2/EASU/RCAS
            # stage before output routing. Projection only owns MIP generation
            # and screen composition now; repeating the quality pass would
            # resize and sharpen the frame twice.
            plan = replace(
                plan,
                recommended_headset_tier_k=plan.input_tier_k,
                effective_tier_k=plan.input_tier_k,
                filter_scale=1.0,
                upscale_scale=1.0,
                mode="native_mip",
                quality_width=None,
                quality_height=None,
            )
        elif (
            self._vulkan_projection_quality_chain_requested
            and self._rocm_projection_quality_chain_enabled
            and not self._rocm_backend
            and plan.filter_scale > 1.0
        ):
            # Let the mip chain prefilter minified CUDA screen textures before
            # the final OpenXR projection instead of using a one-level image.
            plan = replace(plan, mode="native_mip", quality_width=None, quality_height=None)
        plan = self._screen_sampling_stabilizer.select(
            self._active_screen_sampling_plan,
            plan,
            time.perf_counter(),
        )
        if plan is None:
            return None
        status = (
            plan.source_width,
            plan.source_height,
            plan.input_tier_k,
            plan.headset_tier_k,
            plan.recommended_headset_tier_k,
            plan.effective_tier_k,
            plan.mode,
        )
        status_changed = status != self._last_screen_sampling_status
        if status_changed:
            self._last_screen_sampling_status = status
            self._pending_screen_sampling_plan = plan

        log_plan = None
        pending_plan = self._pending_screen_sampling_plan
        if pending_plan is not None:
            now = time.perf_counter()
            if (
                self._last_screen_sampling_log_t <= 0.0
                or now - self._last_screen_sampling_log_t
                >= _SCREEN_DIAGNOSTIC_LOG_INTERVAL_SECONDS
            ):
                self._pending_screen_sampling_plan = None
                self._last_screen_sampling_log_t = now
                log_plan = pending_plan
        if log_plan is not None:
            print(
                "[OpenXRViewer] screen sampling policy "
                f"headset={self._headset_preset.key} "
                f"headset_tier={log_plan.headset_tier_k}K "
                f"input={log_plan.source_width}x{log_plan.source_height} "
                f"input_tier={log_plan.input_tier_k}K "
                f"recommended={log_plan.recommended_headset_tier_k}K "
                f"effective={log_plan.effective_tier_k}K "
                f"quality={log_plan.quality_width}x{log_plan.quality_height} "
                f"oversample={self._screen_oversample_factor():.2f} "
                f"filter_scale={log_plan.filter_scale:.2f} mode={log_plan.mode} "
                f"upscale_scale={log_plan.upscale_scale:.2f} "
                "sampling_owner="
                + (
                    "vulkan_projection_composer"
                ),
                flush=True,
            )
        self._active_screen_sampling_plan = plan
        return plan

    def _initialize_msdf_quad_renderer(self) -> None:
        if self.vulkan is None or self._msdf_font_atlas is None:
            return
        try:
            self._vulkan_msdf_quad_renderer = VulkanMsdfQuadRenderer(
                self.vulkan, self._msdf_font_atlas
            )
            # This prewarm is a VDXR/ROCm workaround.  It was added after
            # 89b51ee and performs six storage-image submissions before the
            # first XR frame.  Keep NVIDIA on its verified lazy GPU path;
            # older Turing/Link combinations can reject the first projection
            # frame after those startup submissions.
            if self._rocm_backend and not self._tool_quads_disabled():
                try:
                    self._vulkan_msdf_quad_renderer.prewarm_outputs(
                        (
                            (256, 64), (512, 64), (1024, 64), (512, 256),
                            (1024, 512), (1024, 1024),
                        )
                    )
                    print(
                        "[OpenXRViewer] MSDF render targets prewarmed: "
                        f"{len(self._vulkan_msdf_quad_renderer.outputs)} sizes",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        "[OpenXRViewer] MSDF render-target prewarm failed: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
            print(
                "[OpenXRViewer] Vulkan MSDF Quad renderer active: "
                "atlas_gpu=True output=storage_image",
                flush=True,
            )
        except Exception as exc:
            self._vulkan_msdf_quad_renderer = None
            print(
                "[OpenXRViewer] Vulkan MSDF Quad renderer unavailable; "
                f"GPU overlays disabled ({type(exc).__name__}: {exc})",
                flush=True,
            )

    def _submit_msdf_text_runs(self, runs: list[dict[str, Any]]) -> bool:
        """Submit merged MSDF runs; return false when the legacy path is needed."""
        bridge = self.filament_bridge
        atlas = self._msdf_font_atlas
        if bridge is None or atlas is None or not getattr(
            bridge, "text_overlay_abi_available", False
        ):
            return False
        grouped: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        try:
            for run in runs:
                geometry = atlas.build_geometry(**run)
                for page, buffers in geometry.items():
                    grouped.setdefault(page, []).append(buffers)
            for page in range(len(atlas.pages)):
                buffers = grouped.get(page, ())
                if buffers:
                    vertices = np.ascontiguousarray(
                        np.concatenate([item[0] for item in buffers], axis=0),
                        dtype=np.float32,
                    )
                    index_parts = []
                    vertex_offset = 0
                    for item_vertices, item_indices in buffers:
                        index_parts.append(item_indices.astype(np.uint32) + vertex_offset)
                        vertex_offset += int(item_vertices.shape[0])
                    indices = np.ascontiguousarray(
                        np.concatenate(index_parts).astype(np.uint16), dtype=np.uint16
                    )
                    bridge.set_text_overlay_page(page, vertices, indices, visible=True)
                else:
                    bridge.set_text_overlay_page(
                        page,
                        np.zeros((0, 9), dtype=np.float32),
                        np.zeros(0, dtype=np.uint16),
                        visible=False,
                    )
        except Exception as exc:
            self._msdf_font_atlas = None
            print(
                "[OpenXRViewer] MSDF text disabled after submit failure; "
                "retaining legacy overlay: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return False
        return True

    def _start_filament_file_reads(
        self,
    ) -> tuple[ThreadPoolExecutor, dict[str, Future[bytes]]]:
        """Read assets off-thread without moving any Filament work off-owner."""
        executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="FilamentFileIO")
        reads: dict[str, Future[bytes]] = {}
        if self.config.filament_glb_path:
            reads["environment"] = executor.submit(
                Path(self.config.filament_glb_path).read_bytes
            )
        if (
            self._controller_brand is not None
            and self._controller_brand.left_glb is not None
            and self._controller_brand.right_glb is not None
        ):
            reads["controller_left"] = executor.submit(
                self._controller_brand.left_glb.read_bytes
            )
            reads["controller_right"] = executor.submit(
                self._controller_brand.right_glb.read_bytes
            )
        return executor, reads

    def _update_filament_controllers(self, bridge: Any) -> None:
        # Only skip an overlay after this frame's visibility updates succeeded.
        self._filament_controller_overlay_empty = False
        if self._controller_input_disabled:
            for hand in (0, 1):
                if getattr(bridge, "controller_visibility_abi_available", False):
                    bridge.set_controller_visible(hand, False)
                if (
                    getattr(bridge, "laser_abi_available", False)
                    and hasattr(bridge, "set_controller_laser")
                ):
                    bridge.set_controller_laser(
                        hand, np.eye(4, dtype=np.float32), visible=False
                    )
                self._reset_smoothed_ray(hand)
            return
        # The operation-guide surface is anchored to the tracked right grip and
        # does not depend on loading controller-model meshes. Keep the B-button
        # callout alive when a low-overhead ROCm run disables those meshes.
        if not self._vulkan_controller_proxy_enabled:
            if self._controller_guide_quad_fallback:
                # The callout is an OpenXR Quad in this mode. Hide the native
                # Filament guide so VDXR never has to keep a Projection target
                # alive just for a static UI panel. The Quad callout remains
                # above the screen and still follows the right controller.
                if (
                    getattr(bridge, "controller_guide_abi_available", False)
                    and hasattr(bridge, "set_controller_guide")
                ):
                    try:
                        bridge.set_controller_guide(
                            np.eye(4, dtype=np.float32), visible=False
                        )
                    except Exception as exc:
                        self._report_controller_guide_state(
                            "native",
                            "failed",
                            "failed to hide native guide "
                            f"{type(exc).__name__}: {exc}",
                        )
                    else:
                        self._report_controller_guide_state(
                            "native", "hidden", "path=OpenXR callout Quad"
                        )
                else:
                    self._report_controller_guide_state(
                        "native", "hidden", "path=OpenXR callout Quad"
                    )
            else:
                self._update_filament_controller_guide(bridge)
        if (
            self._vulkan_controller_proxy_enabled
            or self._controller_brand is None
            or getattr(self._controller_brand, "left_glb", True) is None
            or getattr(self._controller_brand, "right_glb", True) is None
            or not getattr(bridge, "controller_abi_available", True)
            or not hasattr(bridge, "set_controller_pose")
            or not hasattr(bridge, "set_controller_inputs")
        ):
            return
        offset = np.eye(4, dtype=np.float32)
        offset[:3, 3] = np.asarray(
            self._controller_calibration_offset, dtype=np.float32
        )
        # Controller profiles use the legacy model calibration convention:
        # model_rotation_deg is a rotation around the local X axis.
        rotation = euler_to_mat4(
            0.0, math.radians(self._controller_calibration_rotation_deg), 0.0
        ).astype(np.float32)
        any_controller_visible = False
        for hand, (grip_matrix, aim_matrix) in enumerate(
            zip((self._grip_mat_l, self._grip_mat_r), (self._aim_mat_l, self._aim_mat_r))
        ):
            last_move = self._laser_last_move_l if hand == 0 else self._laser_last_move_r
            active = (
                grip_matrix is not None
                and (
                    self._physical_input_override
                    or self._frame_now - float(last_move) <= self._LASER_HIDE_AFTER
                )
            )
            if getattr(bridge, "controller_visibility_abi_available", False):
                bridge.set_controller_visible(hand, active)
            any_controller_visible |= active
            if not active:
                self._reset_smoothed_ray(hand)
                if getattr(bridge, "laser_abi_available", False):
                    bridge.set_controller_laser(
                        hand, np.eye(4, dtype=np.float32), visible=False
                    )
                continue
            model_matrix = grip_matrix @ rotation @ offset
            bridge.set_controller_pose(hand, model_matrix)
            values = self._controller_input(hand)
            button_mask = 0
            for bit, name in enumerate(
                ("a_button", "b_button", "x_button", "y_button", "menu_button")
            ):
                if values.get(name, 0.0) > 0.5:
                    button_mask |= 1 << bit
            if values.get("stick_click", 0.0) > 0.5:
                button_mask |= 1 << 5
            if max(
                values.get("joystick_touched", 0.0),
                values.get("touchpad_touched", 0.0),
            ) > 0.5:
                # Keep the frozen C ABI: bit 6 carries the shared WebXR touch state.
                button_mask |= 1 << 6
            bridge.set_controller_inputs(
                hand,
                trigger=values.get("trigger", 0.0),
                grip=values.get("grip", 0.0),
                joystick_x=values.get("joystick_x", 0.0),
                joystick_y=values.get("joystick_y", 0.0),
                button_mask=button_mask,
            )
            if getattr(bridge, "laser_abi_available", False) and hasattr(bridge, "set_controller_laser"):
                if aim_matrix is None:
                    bridge.set_controller_laser(
                        hand, np.eye(4, dtype=np.float32), visible=False
                    )
                else:
                    smoothed_origin, direction = self._controller_visual_ray(hand)
                    if smoothed_origin is None or direction is None:
                        bridge.set_controller_laser(
                            hand, np.eye(4, dtype=np.float32), visible=False
                        )
                        continue
                    right_axis = aim_matrix[:3, 0].astype(np.float64)
                    right_axis /= max(float(np.linalg.norm(right_axis)), 1e-8)
                    # Start the beam just beyond the grip shell.
                    beam_origin = (
                        smoothed_origin.astype(np.float64) + direction * 0.11
                    )
                    normal_axis = np.cross(right_axis, direction)
                    normal_axis /= max(float(np.linalg.norm(normal_axis)), 1e-8)
                    right_axis = np.cross(direction, normal_axis)
                    right_axis /= max(float(np.linalg.norm(right_axis)), 1e-8)
                    laser_matrix = np.eye(4, dtype=np.float32)
                    laser_matrix[:3, 0] = (right_axis * 0.006).astype(np.float32)
                    laser_matrix[:3, 1] = (direction * 0.4).astype(np.float32)
                    laser_matrix[:3, 2] = (normal_axis * 0.006).astype(np.float32)
                    laser_matrix[:3, 3] = beam_origin.astype(np.float32)
                    bridge.set_controller_laser(hand, laser_matrix, visible=True)
        self._filament_controller_overlay_empty = bool(
            not any_controller_visible
            and getattr(bridge, "controller_visibility_abi_available", False)
            and getattr(bridge, "laser_abi_available", False)
            and not (
                not self._controller_guide_quad_fallback
                and getattr(bridge, "controller_guide_abi_available", False)
                and self._controller_guide_diagnostics.get("submit") != "hidden"
            )
        )

    def _update_filament_controller_guide(self, bridge: Any) -> None:
        has_abi = bool(
            getattr(bridge, "controller_guide_abi_available", False)
            and hasattr(bridge, "set_controller_guide")
        )
        if not has_abi:
            reason = "ABI unavailable" if not getattr(
                bridge, "controller_guide_abi_available", False
            ) else "pose setter unavailable"
            self._report_controller_guide_state(
                "abi", reason,
                "quad fallback active" if self._controller_guide_quad_fallback
                else "quad fallback inactive",
            )
            return

        language = self._overlay_language()
        if self._controller_guide_texture_locale != language:
            try:
                rgba = build_controller_callout_rgba(lang=language)
                bridge.set_controller_guide_texture(rgba)
                self._controller_callout_rgba = rgba
                self._controller_guide_texture_locale = language
                self._report_controller_guide_state(
                    "texture", "uploaded", f"path=Filament layer 2 locale={language}"
                )
            except Exception as exc:
                self._report_controller_guide_state(
                    "texture", "upload failed", f"{type(exc).__name__}: {exc}"
                )

        geometry = self._controller_guide_geometry()
        guide_matrix = np.eye(4, dtype=np.float32)
        if geometry is None:
            visible = False
        else:
            position, size, basis = geometry
            guide_matrix[:3, 0] = (basis[:, 0] * size[0]).astype(np.float32)
            guide_matrix[:3, 1] = (basis[:, 1] * size[1]).astype(np.float32)
            guide_matrix[:3, 2] = basis[:, 2].astype(np.float32)
            guide_matrix[:3, 3] = np.asarray(position, dtype=np.float32)
            visible = True
        try:
            bridge.set_controller_guide(guide_matrix, visible=visible)
            self._report_controller_guide_state(
                "submit", "visible" if visible else "hidden",
                "path=Filament layer 2",
            )
        except Exception as exc:
            self._report_controller_guide_state(
                "submit", "failed", f"path=Filament layer 2 {type(exc).__name__}: {exc}"
            )

    def _report_controller_guide_state(
        self, channel: str, state: str, details: str = "",
    ) -> None:
        previous = self._controller_guide_diagnostics.get(channel)
        if previous == state:
            return
        self._controller_guide_diagnostics[channel] = state
        print(
            f"[OpenXRViewer] controller guide {channel}: {state}"
            + (f" ({details})" if details else ""),
            flush=True,
        )

    def _configure_controller_guide_quad_fallback(self) -> None:
        bridge = self.filament_bridge
        has_abi = bool(
            bridge is not None
            and getattr(bridge, "controller_guide_abi_available", False)
            and hasattr(bridge, "set_controller_guide")
        )
        if self._vulkan_controller_proxy_enabled:
            self._controller_guide_quad_fallback = False
            return
        if _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS"):
            self._controller_guide_quad_fallback = False
            self._report_controller_guide_state(
                "fallback", "disabled", "explicit OpenXR overlay isolation"
            )
            return
        if self._vulkan_msdf_quad_renderer is None:
            self._controller_guide_quad_fallback = False
            if self._screen_quad_reprojection_requested:
                self._report_controller_guide_state(
                    "fallback", "unavailable", "Vulkan Quad renderer unavailable"
                )
            return
        # On NVIDIA, the native Filament guide is always visible while the
        # controller is near the headset. That permanently disables the screen
        # Quad and forces a full Projection target for a static callout. Use
        # the same pre-created OpenXR callout Quad that the ROCm fallback uses.
        # ROCm keeps its native guide when that ABI is available.
        use_quad_guide = bool(
            self._screen_quad_reprojection_requested
            and (not self._rocm_backend or not has_abi)
        )
        if not use_quad_guide:
            self._controller_guide_quad_fallback = False
            return
        self._controller_guide_quad_fallback = True
        self._report_controller_guide_state(
            "fallback", "enabled", "pre-created OpenXR callout Quad"
        )

    def _reset_screen_crop_hysteresis(self) -> None:
        self._screen_crop_hysteresis_candidate = None
        self._screen_crop_hysteresis_hits = 0

    def _screen_crop_source_request(self) -> tuple[tuple[float, float, float, float], bool]:
        """Return the active crop and whether the next Glow compute job scans bars."""
        now = time.monotonic()
        detect = False
        if not self._screen_crop_detector_inflight:
            if self._screen_auto_crop_pending:
                detect = True
            elif self._screen_dynamic_crop and now >= self._screen_crop_detector_next:
                detect = True
        return self._screen_crop_uv(), detect

    def _screen_crop_detection_submitted(self) -> None:
        self._screen_crop_detector_inflight = True
        self._screen_crop_detector_next = time.monotonic() + 0.5

    def _screen_crop_detection_unavailable(self) -> None:
        """Fail closed to manual crop when Vulkan detection cannot run."""
        if not self._screen_dynamic_crop and not self._screen_auto_crop_pending:
            return
        self._screen_dynamic_crop = False
        self._screen_auto_crop_pending = False
        self._screen_crop_detector_inflight = False
        self._reset_screen_crop_hysteresis()
        self._settings_menu_values["screen:dynamic_crop"] = False
        self._persist_screen_state(force=True)
        self._settings_menu.mark_dirty()

    def _apply_screen_crop_detection(
        self, candidate: Any, serial: Any,
    ) -> None:
        """Accept one compact Vulkan crop result on the presenter thread."""
        try:
            serial_value = int(serial)
        except (TypeError, ValueError):
            return
        if serial_value <= self._screen_crop_last_detector_serial:
            return
        self._screen_crop_last_detector_serial = serial_value
        self._screen_crop_detector_inflight = False
        try:
            x, y, width, height = (float(value) for value in candidate[:4])
        except (TypeError, ValueError, IndexError):
            return
        if not all(math.isfinite(value) for value in (x, y, width, height)):
            return
        was_auto = bool(self._screen_auto_crop_pending)
        target = (
            self._clamp_screen_crop_percent((1.0 - max(0.0, min(1.0, width))) * 50.0),
            self._clamp_screen_crop_percent((1.0 - max(0.0, min(1.0, height))) * 50.0),
        )
        if was_auto:
            # A user-requested one-shot crop must apply immediately, while
            # leaving the resulting values available for manual refinement.
            self._screen_crop_edges = None
            self._screen_crop_width_percent, self._screen_crop_height_percent = target
            self._screen_auto_crop_pending = False
            self._reset_screen_crop_hysteresis()
        elif self._screen_dynamic_crop:
            previous = getattr(self, "_screen_crop_hysteresis_candidate", None)
            if (
                previous is not None
                and abs(float(previous[0]) - target[0]) <= 1.0
                and abs(float(previous[1]) - target[1]) <= 1.0
            ):
                self._screen_crop_hysteresis_hits = int(
                    getattr(self, "_screen_crop_hysteresis_hits", 0)
                ) + 1
            else:
                self._screen_crop_hysteresis_candidate = target
                self._screen_crop_hysteresis_hits = 1
            if self._screen_crop_hysteresis_hits < 3:
                return
            self._screen_crop_edges = None
            self._screen_crop_width_percent, self._screen_crop_height_percent = target
        else:
            return
        self._persist_screen_state(force=True)
        self._refresh_settings_menu_values()
        self._settings_menu.mark_dirty()

    @staticmethod
    def _normalize_screen_state(value: Any) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            return None
        try:
            position_value = value["position"]
            rotation_value = value["rotation_deg"]
            if (
                not isinstance(position_value, (list, tuple))
                or len(position_value) < 3
                or not isinstance(rotation_value, (list, tuple))
                or len(rotation_value) < 3
            ):
                return None
            position = tuple(float(item) for item in position_value[:3])
            rotation = tuple(float(item) for item in rotation_value[:3])
            width = float(value["width"])
            height = float(value["height"])
            half_angle = float(value.get("curve_half_angle_rad", 0.0))
            crop_width_percent = float(value.get("crop_width_percent", 0.0))
            crop_height_percent = float(value.get("crop_height_percent", 0.0))
        except (KeyError, TypeError, ValueError):
            return None
        if (
            len(position) != 3
            or len(rotation) != 3
            or not all(math.isfinite(item) for item in (*position, *rotation))
            or not math.isfinite(width)
            or not math.isfinite(height)
            or not math.isfinite(half_angle)
            or not math.isfinite(crop_width_percent)
            or not math.isfinite(crop_height_percent)
            or width <= 0.0
            or height <= 0.0
        ):
            return None
        normalized = {
            "position": position,
            "width": width,
            "height": height,
            "rotation_deg": rotation,
            "curved": bool(value.get("curved", half_angle > 0.0)),
            "curve_half_angle_rad": max(0.0, min(half_angle, math.pi / 2.0)),
            "crop_width_percent": max(0.0, min(45.0, crop_width_percent)),
            "crop_height_percent": max(0.0, min(45.0, crop_height_percent)),
            "dynamic_crop": bool(value.get("dynamic_crop", False)),
        }
        edges = value.get("crop_edges_percent")
        if isinstance(edges, (list, tuple)) and len(edges) == 4:
            left, top = crop_percent(edges[0]), crop_percent(edges[1])
            normalized["crop_edges_percent"] = (left, top, crop_percent(edges[2], left), crop_percent(edges[3], top))
        return normalized

    def _screen_state_for_environment(self) -> dict[str, Any] | None:
        states = getattr(self.config, "filament_screen_states", {})
        if not isinstance(states, dict):
            return None
        return self._normalize_screen_state(
            states.get(self._filament_screen_state_environment)
        )

    def _apply_persisted_screen_state(self) -> None:
        state = self._filament_screen_persisted_state
        if state is None or self._filament_screen is None:
            return
        _position, default_width, default_height, default_rotation = self._filament_screen
        self._filament_screen = (
            tuple(state.get("position", _position)),
            float(state.get("width", default_width)),
            float(state.get("height", default_height)),
            tuple(state.get("rotation_deg", default_rotation)),
        )
        if self._settings_menu_allow_curve:
            self._screen_curve_half_angle = float(
                state.get("curve_half_angle_rad", self._screen_curve_half_angle)
            )
            self._screen_curved = bool(
                state.get("curved", self._screen_curve_half_angle > 1e-6)
            )
        else:
            self._screen_curve_half_angle = 0.0
            self._screen_curved = False
        self._screen_crop_width_percent = self._clamp_screen_crop_percent(
            state.get("crop_width_percent", 0.0)
        )
        self._screen_crop_height_percent = self._clamp_screen_crop_percent(
            state.get("crop_height_percent", 0.0)
        )
        self._screen_crop_edges = state.get("crop_edges_percent")
        self._screen_dynamic_crop = bool(state.get("dynamic_crop", False))
        self._screen_auto_crop_pending = False
        self._screen_crop_detector_inflight = False
        self._screen_crop_detector_next = 0.0
        self._reset_screen_crop_hysteresis()
        self._filament_screen_last_persisted_signature = self._screen_state_signature()

    def _screen_state_signature(self) -> tuple[Any, ...] | None:
        if self._filament_screen is None:
            return None
        position, width, height, rotation = self._filament_screen
        return (
            *(float(item) for item in position),
            float(width),
            float(height),
            *(float(item) for item in rotation),
            bool(self._screen_curved),
            float(self._screen_curve_half_angle),
            *self._screen_crop_sides(),
            bool(self._screen_dynamic_crop),
        )

    def _screen_state_payload(self) -> dict[str, Any] | None:
        if self._filament_screen is None:
            return None
        position, width, height, rotation = self._filament_screen
        return {
            "position": [float(item) for item in position],
            "width": float(width),
            "height": float(height),
            "rotation_deg": [float(item) for item in rotation],
            "curved": bool(self._screen_curved),
            "curve_half_angle_rad": float(self._screen_curve_half_angle),
            "crop_width_percent": (self._screen_crop_sides()[0] + self._screen_crop_sides()[2]) * 0.5,
            "crop_height_percent": (self._screen_crop_sides()[1] + self._screen_crop_sides()[3]) * 0.5,
            "crop_edges_percent": list(self._screen_crop_sides()),
            "dynamic_crop": bool(self._screen_dynamic_crop),
        }

    def _persist_screen_state_if_changed(self) -> None:
        signature = self._screen_state_signature()
        if signature is None or signature == self._filament_screen_last_persisted_signature:
            return
        if time.monotonic() - float(self._filament_screen_last_persist_time) < 0.25:
            return
        self._persist_screen_state()

    def _persist_screen_state(self, *, force: bool = False) -> None:
        payload = self._screen_state_payload()
        if payload is None or not callable(self._on_controller_shortcut):
            return
        signature = self._screen_state_signature()
        if signature == self._filament_screen_last_persisted_signature:
            return
        if signature == self._filament_screen_persist_blocked_signature:
            return
        if not force and time.monotonic() - float(self._filament_screen_last_persist_time) < 0.25:
            return
        handled = bool(
            self._on_controller_shortcut(
                "persist_openxr_screen_state",
                environment=self._filament_screen_state_environment,
                state=payload,
            )
        )
        if handled:
            states = getattr(self.config, "filament_screen_states", {})
            if not isinstance(states, dict):
                states = {}
                self.config.filament_screen_states = states
            states[self._filament_screen_state_environment] = dict(payload)
            self._filament_screen_persisted_state = self._normalize_screen_state(payload)
            self._filament_screen_last_persisted_signature = signature
            self._filament_screen_persist_blocked_signature = None
            self._filament_screen_last_persist_time = time.monotonic()
        else:
            # A locked/read-only settings file must not turn the presenter
            # frame loop into a repeated write-and-log retry loop. A later
            # screen change gets a new signature and can retry naturally.
            self._filament_screen_persist_blocked_signature = signature
            self._filament_screen_last_persist_time = time.monotonic()

    def _clear_persisted_screen_state(self) -> None:
        if callable(self._on_controller_shortcut):
            self._on_controller_shortcut(
                "reset_openxr_screen_state",
                environment=self._filament_screen_state_environment,
            )
        states = getattr(self.config, "filament_screen_states", {})
        if isinstance(states, dict):
            states.pop(self._filament_screen_state_environment, None)
        self._filament_screen_persisted_state = None
        self._filament_screen_last_persisted_signature = self._screen_state_signature()
        self._filament_screen_last_persist_time = time.monotonic()

    def _load_filament_profile(self) -> None:
        profile_path = self.config.filament_profile_path
        if not profile_path:
            return
        with open(profile_path, "r", encoding="utf-8-sig") as handle:
            profile = json.load(handle)
        if not isinstance(profile, dict):
            raise ValueError("Filament profile root must be an object")
        self._filament_profile_data = profile
        self._filament_screen_state_environment = (
            Path(profile_path).parent.name.strip() or "Default"
        )
        self._filament_screen_persisted_state = self._screen_state_for_environment()
        room_states = self.config.filament_room_states
        room_state = room_states.get(self._filament_screen_state_environment, {})
        if not isinstance(room_state, dict):
            room_state = {}

        presets = profile.get("lighting_presets")
        self._filament_lighting_presets = tuple(
            item for item in presets if isinstance(item, dict)
        ) if isinstance(presets, list) else ()
        try:
            self._filament_lighting_preset_index = int(
                profile.get("lighting_preset_index", 0)
            )
        except (TypeError, ValueError):
            self._filament_lighting_preset_index = 0
        if self._filament_lighting_presets:
            self._filament_lighting_preset_index %= len(
                self._filament_lighting_presets
            )
        self._apply_filament_glow_profile_fields(profile)

        view_pose = profile.get("view_pose", profile.get("camera"))
        view_poses = profile.get("view_poses")
        if isinstance(view_poses, list) and view_poses:
            index = int(profile.get("view_pose_index", 0)) % len(view_poses)
            view_pose = view_poses[index]
            valid_poses = [item for item in view_poses if isinstance(item, dict)]
            named_poses = {}
            for item in valid_poses:
                name = str(item.get("name", "")).strip().lower()
                if "front" in name or "前" in name:
                    named_poses.setdefault("front", item)
                elif "back" in name or "后" in name:
                    named_poses.setdefault("back", item)
                elif "middle" in name or "center" in name or "中" in name:
                    named_poses.setdefault("middle", item)
            self._filament_view_poses = tuple(
                named_poses.get(name, valid_poses[position])
                if position < len(valid_poses) else valid_poses[0]
                for position, name in enumerate(("front", "middle", "back"))
            )
            self._filament_view_pose_index = next(
                (
                    position for position, item
                    in enumerate(self._filament_view_poses)
                    if item is view_pose or item == view_pose
                ),
                min(index, max(0, len(self._filament_view_poses) - 1)),
            )
        if not isinstance(view_pose, dict):
            # Default and panorama environments intentionally have no authored
            # room-space seat. Rebase identity to the initial leveled headset
            # pose, matching the legacy OpenXR default screen contract.
            view_pose = {
                "name": "Default",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "rotation_deg": [0.0, 0.0, 0.0],
            }

        try:
            model_position = profile.get(
                "model_position", profile.get("position", [0.0, 0.0, 0.0])
            )
            if not isinstance(model_position, (list, tuple)) or len(model_position) < 3:
                model_position = [0.0, 0.0, 0.0]
            model_rotation_deg = profile.get("model_rotation_deg", [0.0, 0.0, 0.0])
            if not isinstance(model_rotation_deg, (list, tuple)) or len(model_rotation_deg) < 3:
                model_rotation_deg = [0.0, 0.0, 0.0]
            model_scale = profile.get("model_scale", [1.0, 1.0, 1.0])
            if not isinstance(model_scale, (list, tuple)) or len(model_scale) < 3:
                model_scale = [1.0, 1.0, 1.0]

            world_position_vec = np.asarray(
                [float(view_pose[key]) for key in ("x", "y", "z")],
                dtype=np.float32,
            )
            rotation_deg = view_pose.get("rotation_deg")
            if not isinstance(rotation_deg, (list, tuple)) or len(rotation_deg) < 3:
                rotation_deg = [float(view_pose.get("angle", 0.0)), 0.0, 0.0]
            rotation_rad = [math.radians(float(value)) for value in rotation_deg[:3]]

            pose_space = str(
                view_pose.get(
                    "view_pose_space",
                    view_pose.get("pose_space", profile.get("view_pose_space", "world")),
                )
            ).strip().lower()
            if pose_space in {"scene", "glb", "local"}:
                glb_position = world_position_vec
            else:
                # view_poses are authored in environment world coordinates while
                # the imported GLB and calibrated OpenXR space use GLB-local
                # coordinates. Match the legacy viewer by applying the inverse
                # model transform before rebasing the reference space.
                model_matrix = euler_to_mat4(
                    *(math.radians(float(value)) for value in model_rotation_deg[:3])
                ).astype(np.float32)
                model_matrix[:3, 3] = np.asarray(model_position[:3], dtype=np.float32)
                scale = np.asarray(model_scale[:3], dtype=np.float32)
                model_matrix[:3, :3] = model_matrix[:3, :3] @ np.diag(scale)
                glb_position = (
                    np.linalg.inv(model_matrix)
                    @ np.append(world_position_vec, 1.0)
                )[:3]
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("Filament profile view pose contains invalid values") from exc

        transform = euler_to_mat4(*rotation_rad).astype(np.float32)
        transform[:3, 3] = np.asarray(glb_position, dtype=np.float32)
        self._profile_head_transform = transform
        self._profile_view_name = str(view_pose.get("name", "profile"))
        self._profile_auto_center_on_screen = bool(
            view_pose.get("auto_center_on_screen", False)
        )
        self._profile_near_plane = max(0.001, float(profile.get("xr_projection_near", 0.05)))
        self._profile_far_plane = max(
            self._profile_near_plane + 1.0,
            float(profile.get("xr_projection_far", 1000.0)),
        )
        self._filament_scene_exposure = float(
            profile.get("preview_exposure", self._filament_scene_exposure)
        )
        self._filament_skybox_brightness = float(
            profile.get("preview_skybox_brightness", self._filament_skybox_brightness)
        )
        ambient_color = profile.get(
            "env_ambient_color", self._filament_ambient_light_color
        )
        if isinstance(ambient_color, (list, tuple)) and len(ambient_color) >= 3:
            self._filament_ambient_light_color = tuple(
                max(0.0, float(value)) for value in ambient_color[:3]
            )
        # Resolve host-authored controller lights; the native bridge owns no
        # color, intensity, or placement defaults.
        fill_color = profile.get(
            "controller_head_light_color",
            profile.get("env_head_light_color", self._filament_fill_light_color),
        )
        fill_direction = self._filament_fill_light_direction
        if isinstance(fill_color, (list, tuple)) and len(fill_color) >= 3:
            self._filament_fill_light_color = tuple(
                float(value) for value in fill_color[:3]
            )
        if isinstance(fill_direction, (list, tuple)) and len(fill_direction) >= 3:
            self._filament_fill_light_direction = tuple(
                float(value) for value in fill_direction[:3]
            )
        for key, attribute in (
            ("controller_ambient_light_color", "_controller_ambient_light_color_override"),
            ("controller_hdr_ambient_light_color", "_controller_hdr_ambient_light_color_override"),
        ):
            value = profile.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 3:
                setattr(self, attribute, tuple(max(0.0, float(item)) for item in value[:3]))
        self._filament_fill_light_intensity = float(
            profile.get("controller_head_light_intensity", 1.0)
        )
        for key, attribute in (
            ("env_ambient_light_intensity_lux", "_filament_ambient_light_intensity_lux"),
            ("controller_ambient_light_intensity_lux", "_controller_ambient_light_intensity_lux"),
            ("controller_hdr_ambient_light_intensity_lux", "_controller_hdr_ambient_light_intensity_lux"),
            ("controller_light_intensity_candela", "_controller_light_intensity_candela"),
            ("controller_head_light_weight", "_controller_head_light_weight"),
            ("controller_top_light_weight", "_controller_top_light_weight"),
            ("controller_head_light_falloff", "_controller_head_light_falloff"),
            ("controller_top_light_falloff", "_controller_top_light_falloff"),
            ("controller_screen_light_intensity_lux", "_controller_screen_light_intensity_lux"),
            ("controller_screen_light_saturation", "_controller_screen_light_saturation"),
            ("controller_screen_light_max_luminance", "_controller_screen_light_max_luminance"),
            ("controller_screen_light_smoothing_seconds", "_controller_screen_light_smoothing_seconds"),
            ("controller_screen_light_sample_hz", "_controller_screen_light_sample_hz"),
            ("environment_screen_light_intensity_candela", "_environment_screen_light_intensity_candela"),
            ("screen_light_intensity", "_environment_screen_area_light_intensity"),
            ("environment_screen_light_saturation", "_environment_screen_light_saturation"),
            ("environment_screen_light_max_luminance", "_environment_screen_light_max_luminance"),
            ("environment_screen_light_smoothing_seconds", "_environment_screen_light_smoothing_seconds"),
            ("environment_screen_light_sample_hz", "_environment_screen_light_sample_hz"),
            ("environment_screen_light_falloff", "_environment_screen_light_falloff"),
            ("environment_screen_light_offset", "_environment_screen_light_offset"),
            ("glow_sample_hz", "_filament_glow_sample_hz"),
            ("glow_smoothing_seconds", "_filament_glow_smoothing_seconds"),
        ):
            if key in profile:
                minimum = 0.001 if key.endswith("_falloff") else 0.0
                setattr(self, attribute, max(minimum, float(profile[key])))
        for key, attribute in (
            ("controller_top_light_color", "_controller_top_light_color"),
            ("controller_head_light_offset", "_controller_head_light_offset"),
            ("controller_top_light_offset", "_controller_top_light_offset"),
        ):
            value = profile.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 3:
                setattr(self, attribute, tuple(float(item) for item in value[:3]))
        self._controller_head_light_cast_shadows = bool(profile.get(
            "controller_head_light_cast_shadows",
            self._controller_head_light_cast_shadows,
        ))
        self._controller_top_light_cast_shadows = bool(profile.get(
            "controller_top_light_cast_shadows",
            self._controller_top_light_cast_shadows,
        ))
        self._controller_screen_light_enabled = bool(profile.get(
            "controller_screen_light_enabled",
            self._controller_screen_light_enabled,
        ))
        self._controller_screen_light_cast_shadows = bool(profile.get(
            "controller_screen_light_cast_shadows",
            self._controller_screen_light_cast_shadows,
        ))
        default_environment = bool(
            self.config.filament_profile_path
            and Path(self.config.filament_profile_path).parent.name.strip().lower()
            == "default"
        )
        self._environment_screen_light_enabled = (
            False
            if default_environment
            else bool(profile.get(
                "environment_screen_light_enabled",
                self._environment_screen_light_enabled,
            ))
        )
        self._environment_screen_light_cast_shadows = bool(profile.get(
            "environment_screen_light_cast_shadows",
            self._environment_screen_light_cast_shadows,
        ))
        self._controller_hdr_lighting = bool(
            profile.get("controller_hdr_lighting", False)
        )
        if self._filament_lighting_presets:
            self._apply_filament_lighting_preset(
                self._filament_lighting_presets[
                    self._filament_lighting_preset_index
                ],
                apply_bridge=False,
            )
            # Lighting presets contain their own authored glow mode. Apply
            # the user-persisted environment choice last so relaunching does
            # not silently restore the profile's first preset (Surround).
            self._apply_filament_glow_profile_fields({})
        if profile.get("glb") or self.config.filament_glb_path:
            # Room exposure is an OpenXR session-only adjustment. Never inherit
            # a previous run or an authored preview EV as the menu starting
            # point; every GLB room starts at the neutral zero tick.
            self._filament_scene_exposure = 0.0
        screen = profile.get("screen")
        self._filament_screen_profile_authored = isinstance(screen, dict)
        if not isinstance(screen, dict):
            default_width = max(0.25, float(self.config.filament_screen_width))
            default_distance = max(0.25, float(self.config.filament_screen_distance))
            screen = {
                "position": [0.0, 0.0, -default_distance],
                "width": default_width,
                "height": default_width * 9.0 / 16.0,
                "rotation_deg": [0.0, 0.0, 0.0],
            }
        if isinstance(screen, dict):
            self._settings_menu_allow_curve = bool(screen.get("allow_curve", True))
            profile_curved = bool(screen.get("curved", False))
            try:
                profile_half_angle = float(
                    screen.get(
                        "curve_half_angle_rad",
                        0.72 if profile_curved else 0.0,
                    )
                )
            except (TypeError, ValueError):
                profile_half_angle = 0.72 if profile_curved else 0.0
            self._screen_curve_half_angle = max(
                0.0,
                min(profile_half_angle, math.pi / 2.0),
            )
            self._screen_curved = (
                self._settings_menu_allow_curve
                and self._screen_curve_half_angle > 1e-6
            )
            if not self._screen_curved:
                self._screen_curve_half_angle = 0.0
            self._screen_initial_curve_half_angle = self._screen_curve_half_angle
            screen_position = screen.get("position", [0.0, 1.2, -2.0])
            rotation = screen.get("rotation_deg", [0.0, 0.0, 0.0])
            if (
                isinstance(screen_position, (list, tuple))
                and len(screen_position) >= 3
                and isinstance(rotation, (list, tuple))
                and len(rotation) >= 3
            ):
                self._filament_screen = (
                    tuple(float(value) for value in screen_position[:3]),
                    float(screen.get("width", 2.4)),
                    float(screen.get(
                        "height",
                        float(screen.get("width", 2.4)) * 9.0 / 16.0,
                    )),
                    tuple(float(value) for value in rotation[:3]),
                )
                self._filament_screen_initial = self._filament_screen
        if self._filament_screen_profile_authored:
            self._apply_persisted_screen_state()
        lighting_defaults = (
            self._filament_lighting_presets[
                self._filament_lighting_preset_index
            ]
            if self._filament_lighting_presets else {}
        )
        self._capture_settings_menu_reset_defaults(profile, lighting_defaults)

        saved_seat_index = room_state.get("seat_index")
        self._room_seat_height_offset = 0.0
        if (
            type(saved_seat_index) is int
            and 0 <= saved_seat_index < len(self._filament_view_poses)
        ):
            self._apply_settings_menu_seat(saved_seat_index)
            selected_pose = self._filament_view_poses[saved_seat_index]
            self._profile_view_name = str(selected_pose.get("name", "profile"))
            self._profile_auto_center_on_screen = bool(
                selected_pose.get("auto_center_on_screen", False)
            )
        try:
            saved_seat_height = room_state.get("seat_height", 0.0)
            if isinstance(saved_seat_height, bool):
                raise ValueError("room seat height must be numeric")
            saved_seat_height = float(saved_seat_height)
        except (TypeError, ValueError, OverflowError):
            saved_seat_height = 0.0
        if math.isfinite(saved_seat_height):
            self._apply_settings_menu_seat_height(
                max(-3.0, min(3.0, saved_seat_height))
            )
        try:
            saved_exposure = room_state.get("exposure", self._filament_scene_exposure)
            if isinstance(saved_exposure, bool):
                raise ValueError("room exposure must be numeric")
            saved_exposure = float(saved_exposure)
        except (TypeError, ValueError, OverflowError):
            saved_exposure = self._filament_scene_exposure
        if math.isfinite(saved_exposure):
            self._filament_scene_exposure = max(-8.0, min(8.0, saved_exposure))
        saved_reflection = room_state.get("screen_reflection_enabled")
        if isinstance(saved_reflection, bool):
            self._environment_screen_light_enabled = saved_reflection

        print(
            f"Loaded Filament profile view: {self._profile_view_name} "
            f"world_position={world_position_vec.tolist()} glb_position={glb_position.tolist()} "
            f"rotation_rad={rotation_rad}",
            flush=True,
        )
        environment_lighting = (
            "hdr_ibl_pending_profile_fallback"
            if self._controller_hdr_lighting
            else "room_profile"
        )
        print(
            "Filament controller lighting: "
            f"environment={environment_lighting} "
            "screen_light=disabled",
            flush=True,
        )

    def _apply_filament_profile(self, views: list[Any]) -> list[Any]:
        # The environment profile is applied once by rebasing the shared
        # OpenXR reference space. Runtime eye views must remain unmodified so
        # the compositor receives the matching headset poses.
        return views

    def _apply_profile_reference_space(self, views: list[Any]) -> bool:
        """Apply the saved seat pose, then close the loop on the measured XR pose."""
        if self._profile_space_applied or self._profile_head_transform is None:
            return False
        if len(views) < 2 or self.xr is None or self.session is None:
            return False
        eye_matrices = [_xr_view_pose_to_model_mat4(view.pose) for view in views[:2]]
        raw_head = eye_matrices[0].copy()
        raw_head[:3, 3] = (eye_matrices[0][:3, 3] + eye_matrices[1][:3, 3]) * 0.5
        # Views are expressed in the currently active child reference space.
        # Recover the head in the original STAGE/LOCAL reference before
        # calculating the replacement space. This state is essential for the
        # feedback pass; treating the second locate result as a base-space pose
        # would mix two coordinate systems and retain the physical head height.
        measured_reference_head = (
            self._profile_space_pose_in_reference.astype(np.float64) @ raw_head
        )
        measured_reference_head = self._level_head_model_mat4(
            measured_reference_head
        )
        preserve_anchor = bool(
            self._profile_space_preserve_anchor
            and self._profile_reference_head_anchor is not None
        )
        if preserve_anchor:
            # A live seat selection is normally made while the user is looking
            # at the settings menu. Reusing that instantaneous gaze as the new
            # calibration origin makes the room counter-rotate away from the
            # menu. Keep the stable anchor captured at startup/recenter and
            # only replace the authored target seat transform.
            reference_head = np.asarray(
                self._profile_reference_head_anchor, dtype=np.float64
            )
        else:
            reference_head = measured_reference_head
            self._profile_reference_head_anchor = reference_head.astype(
                np.float32
            )
        space_pose = reference_head @ np.linalg.inv(self._profile_head_transform)
        try:
            new_space = self.xr.create_reference_space(
                self.session,
                self.xr.ReferenceSpaceCreateInfo(
                    reference_space_type=(
                        self._reference_space_type
                        or self.xr.ReferenceSpaceType.LOCAL
                    ),
                    pose_in_reference_space=mat4_to_xr_posef(space_pose.astype(np.float32)),
                ),
            )
        except Exception as exc:
            print(f"[OpenXRViewer] Failed to apply profile reference space: {exc}", flush=True)
            return False
        old_space = self.reference_space
        self.reference_space = new_space
        # Controller action spaces must use the same calibrated world space.
        self._xr_space = new_space
        self._profile_space_pose_in_reference = space_pose.astype(np.float32)
        if preserve_anchor:
            self._profile_space_calibration_pass = 2
            self._profile_space_applied = True
            self._profile_space_preserve_anchor = False
        else:
            self._profile_space_calibration_pass += 1
            self._profile_space_applied = self._profile_space_calibration_pass >= 2
        self._profile_initial_head = raw_head
        # Cached composition layers capture the old XrSpace. Invalidate them
        # before destroying it so recenter/seat calibration cannot submit a
        # stale handle on the next xrEndFrame call.
        self._invalidate_cached_composition_layers()
        if old_space is not None:
            try:
                self.xr.destroy_space(old_space)
            except Exception:
                pass
        phase = "final" if self._profile_space_applied else "provisional"
        print(
            f"[OpenXRViewer] Applied {phase} profile pose to stable OpenXR "
            f"reference space (pass={self._profile_space_calibration_pass})",
            flush=True,
        )
        return True

    @staticmethod
    def _level_head_model_mat4(head_mat: np.ndarray) -> np.ndarray:
        """Keep position and yaw while preserving a level environment."""
        pos = head_mat[:3, 3].copy()
        forward = -head_mat[:3, 2].astype(np.float32)
        forward[1] = 0.0
        norm = float(np.linalg.norm(forward))
        yaw = 0.0 if norm < 1e-6 else math.atan2(
            -float(forward[0] / norm), -float(forward[2] / norm)
        )
        leveled = euler_to_mat4(yaw, 0.0, 0.0).astype(np.float32)
        leveled[:3, 3] = pos
        return leveled

    def _render_filament_multiview(
        self,
        render_views: list[Any],
        presentation_frame: VulkanStereoOutputFrame | None,
        finished_semaphore_available: bool,
        record_time: Callable[[str, float], None],
    ) -> int | None:
        bridge = self.filament_bridge
        if (
            self.vulkan is None
            or not self._filament_multiview_hdr_images
            or not self._filament_multiview_ready_semaphores
        ):
            raise RuntimeError("Filament multiview HDR targets are unavailable")
        slot = int(self._filament_multiview_slot) % len(
            self._filament_multiview_hdr_images
        )
        hdr_image = self._filament_multiview_hdr_images[slot]
        ready_semaphore = self._filament_multiview_ready_semaphores[slot]
        previous_timeline = int(self._filament_multiview_slot_timelines[slot])
        vk = self.vulkan.vk
        source_state = self.vulkan.image_state(hdr_image.image)

        def prepare_hdr_target(command_buffer: Any) -> None:
            old_layout = int(source_state.layout)
            barrier = vk.VkImageMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                srcAccessMask=int(source_state.access_mask),
                dstAccessMask=vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                oldLayout=old_layout,
                newLayout=vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                image=hdr_image.image,
                subresourceRange=vk.VkImageSubresourceRange(
                    aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
                    baseMipLevel=0,
                    levelCount=1,
                    baseArrayLayer=0,
                    layerCount=2,
                ),
            )
            vk.vkCmdPipelineBarrier(
                command_buffer,
                int(source_state.stage_mask)
                or vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                0,
                None,
                0,
                None,
                1,
                [barrier],
            )

        self.vulkan.submit_on(
            "graphics",
            prepare_hdr_target,
            wait_for_timeline=previous_timeline,
            signal_semaphore=ready_semaphore,
        )
        self.vulkan.register_image_state(
            hdr_image.image,
            ImageState(
                layout=vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                access_mask=vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                stage_mask=vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                queue_family_index=self.vulkan.queue_family_index,
            ),
        )
        state_started = time.perf_counter()
        bridge.set_active_eye(0)
        _update_filament_stereo_camera(
            bridge,
            render_views,
            near_plane=self._profile_near_plane,
            far_plane=self._profile_far_plane,
        )
        record_time("openxr_filament_multiview_state", state_started)
        bridge.set_active_eye(0)
        bridge.set_acquired_image(slot)
        bridge.set_image_ready_semaphore(
            _cffi_handle_address(vk, ready_semaphore)
        )
        queue_started = time.perf_counter()
        bridge.begin_frame()
        record_time("openxr_filament_multiview_queue", queue_started)
        finish_started = time.perf_counter()
        bridge.end_frame()
        record_time("openxr_filament_multiview_finish_wait", finish_started)
        self._filament_multiview_current = hdr_image
        self._filament_multiview_current_slot = slot
        self._filament_multiview_finished_consumed = False
        self._filament_multiview_slot = (slot + 1) % len(
            self._filament_multiview_hdr_images
        )
        return (
            bridge.get_finished_drawing_semaphore()
            if finished_semaphore_available
            else None
        )

    def _capture_filament_multiview_layers(
        self,
        acquired_images: list[tuple[_EyeSwapchain, int]],
        wait_for_timeline: int | None,
        wait_semaphore: Any | None = None,
    ) -> int | None:
        """Read back both Filament array layers once to locate stereo routing faults."""
        if (
            not self._filament_multiview_layer_readback_requested
            or self._filament_multiview_layer_readback_done
        ):
            return wait_for_timeline
        self._filament_multiview_layer_readback_done = True
        if len(acquired_images) != 1 or acquired_images[0][0].array_size < 2:
            print(
                "[OpenXRViewer] Filament multiview layer readback skipped: "
                "array_size=2 swapchain unavailable",
                flush=True,
            )
            return wait_for_timeline

        eye, image_index = acquired_images[0]
        source = eye.resources[image_index]
        output_width = min(320, int(source.width))
        output_height = max(
            1, round(int(source.height) * output_width / int(source.width))
        )
        host: VulkanHostReadbackBuffer | None = None
        try:
            vk = self.vulkan.vk
            # The custom external Filament platform deliberately disables the
            # PRESENT transition. Its finished semaphore therefore publishes
            # the layered target in COLOR_ATTACHMENT_OPTIMAL.
            self.vulkan.register_image_state(
                source.image,
                ImageState(
                    layout=vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    access_mask=vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    stage_mask=vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    queue_family_index=self.vulkan.queue_family_index,
                ),
            )
            # Use an exact-size copy instead of a GPU blit. Some Windows
            # drivers create the linear host image successfully but do not
            # produce data for an optimal-to-linear scaled blit. Reuse one
            # full-size host allocation and shrink each completed layer on CPU.
            host = VulkanHostReadbackBuffer(
                self.vulkan,
                int(source.width),
                int(source.height),
                label="filament-multiview-readback",
            )
            from PIL import Image

            layers: list[np.ndarray] = []
            for layer in range(2):
                wait_for_timeline = self.vulkan.copy_image_to_host_buffer(
                    source,
                    host,
                    wait_for_timeline=wait_for_timeline,
                    wait_semaphore=wait_semaphore if layer == 0 else None,
                    source_array_layer=layer,
                )
                self.vulkan.wait_for_timeline(int(wait_for_timeline))
                full_rgb = _vulkan_rgba_to_rgb(
                    host.read_rgba(),
                    format_value=int(source.format),
                    vk=vk,
                    image_origin="bottom_left",
                )
                layers.append(
                    np.asarray(
                        Image.fromarray(full_rgb, mode="RGB").resize(
                            (output_width, output_height), Image.Resampling.BILINEAR
                        )
                    )
                )
            output_dir = Path(__file__).resolve().parents[2] / "artifacts"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / (
                "filament_multiview_layers_"
                f"{time.strftime('%Y%m%d_%H%M%S')}.png"
            )
            _write_sbs_capture_png(output_path, layers[0], layers[1])
            statistics = []
            for layer, rgb in enumerate(layers):
                active_count, mean = _active_rgb_mean(rgb)
                statistics.append(
                    f"layer{layer}: active={active_count} "
                    f"mean_rgb=({mean[0]:.1f},{mean[1]:.1f},{mean[2]:.1f})"
                )
            print(
                "[OpenXRViewer] Filament multiview layer readback saved: "
                f"{output_path} source={source.width}x{source.height} "
                f"format={source.format} copy=image-to-buffer | "
                f"{' | '.join(statistics)}",
                flush=True,
            )
        except Exception as exc:
            print(
                "[OpenXRViewer] Filament multiview layer readback failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        finally:
            if host is not None:
                host.close()
        return wait_for_timeline

    def _gpu_preview_image_view(self, resource: VulkanImageResource) -> VulkanImageResource:
        view = getattr(resource, "view", None)
        if view is not None:
            return resource
        key = id(resource)
        existing = self._gpu_preview_view_resources.get(key)
        if existing is not None and existing.image is resource.image:
            return existing
        vk = self.vulkan.vk
        view = vk.vkCreateImageView(
            self.vulkan.device,
            vk.VkImageViewCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                image=resource.image,
                viewType=vk.VK_IMAGE_VIEW_TYPE_2D,
                format=resource.format,
                subresourceRange=vk.VkImageSubresourceRange(
                    aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
                    baseMipLevel=0,
                    levelCount=1,
                    baseArrayLayer=0,
                    layerCount=1,
                ),
            ),
            None,
        )
        proxy = replace(resource, view=view)
        self._gpu_preview_view_resources[key] = proxy
        self._gpu_preview_created_views.append((proxy, view))
        return proxy

    def _close_gpu_preview_target(self) -> None:
        # Image views created for the overlay pass are owned here and must be
        # destroyed before their backing images.
        if (
            self.vulkan is not None
            and getattr(self.vulkan, "device", None) is not None
            and self._gpu_preview_created_views
        ):
            for _resource, view in self._gpu_preview_created_views:
                try:
                    self.vulkan.vk.vkDestroyImageView(
                        self.vulkan.device, view, None
                    )
                except Exception:
                    pass
        self._gpu_preview_created_views.clear()
        self._gpu_preview_view_resources.clear()

        importer = self._gpu_preview_importer
        if importer is not None:
            try:
                importer.close()
            except Exception:
                pass
        self._gpu_preview_importer = None

        for semaphore in self._gpu_preview_semaphores:
            try:
                semaphore.close()
            except Exception:
                pass
        self._gpu_preview_semaphores.clear()
        for image in self._gpu_preview_images:
            try:
                image.close()
            except Exception:
                pass
        self._gpu_preview_images.clear()
        for image in self._gpu_preview_scene_images:
            try:
                image.close()
            except Exception:
                pass
        self._gpu_preview_scene_images.clear()
        self._gpu_preview_scene_size = None

        self._gpu_preview_tensors.clear()
        self._gpu_preview_ready_events.clear()
        self._gpu_preview_release_events.clear()
        self._gpu_preview_slot_used.clear()
        self._gpu_preview_slot = 0
        self._gpu_preview_timeline_values.clear()
        self._gpu_preview_size = None
        self._gpu_preview_format = None

    def _ensure_gpu_preview_target(
        self,
        width: int,
        height: int,
        format_value: int,
        scene_width: int,
        scene_height: int,
    ) -> bool:
        width, height, format_value = int(width), int(height), int(format_value)
        scene_size = (int(scene_width), int(scene_height))
        if (
            len(self._gpu_preview_images) == self._gpu_preview_slot_count
            and len(self._gpu_preview_scene_images) == self._gpu_preview_slot_count
            and self._gpu_preview_size == (width, height)
            and self._gpu_preview_scene_size == scene_size
            and self._gpu_preview_format == format_value
        ):
            return True
        self._close_gpu_preview_target()
        if self.vulkan is None:
            return False
        self._gpu_preview_images = []
        self._gpu_preview_scene_images = []
        self._gpu_preview_semaphores = []
        self._gpu_preview_timeline_values = []
        self._gpu_preview_scene_size = scene_size
        try:
            import torch
            from viewer.cuda_vulkan_interop import (
                CudaVulkanImageImporter,
                bind_cuda_device_for_luid,
            )

            adapter_luid = int(
                getattr(getattr(self.vulkan, "device_info", None), "adapter_luid", 0)
                or 0
            )
            bind_cuda_device_for_luid(adapter_luid)
            usage = (
                self.vulkan.vk.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | self.vulkan.vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | self.vulkan.vk.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | self.vulkan.vk.VK_IMAGE_USAGE_SAMPLED_BIT
            )
            importer = CudaVulkanImageImporter()
            self._gpu_preview_importer = importer
            for slot in range(self._gpu_preview_slot_count):
                scene_image = VulkanTransientImage(
                    self.vulkan,
                    scene_size[0],
                    scene_size[1],
                    format=format_value,
                    label=f"openxr-gpu-preview-scene-{slot}",
                )
                self._gpu_preview_scene_images.append(scene_image)
                image = VulkanExportableImage(
                    self.vulkan,
                    width,
                    height,
                    label=f"openxr-gpu-preview-{slot}",
                    format=format_value,
                    usage=usage,
                )
                self._gpu_preview_images.append(image)
                semaphore = VulkanExportableSemaphore(
                    self.vulkan,
                    label=f"openxr-gpu-preview-ready-{slot}",
                    timeline=True,
                )
                self._gpu_preview_semaphores.append(semaphore)
                self._gpu_preview_timeline_values.append(0)
                importer.register_slot(image)
                importer.register_semaphore(semaphore)

            self._gpu_preview_tensors = [
                torch.empty(
                    (height, width, 4), dtype=torch.uint8, device="cuda"
                )
                for _ in range(self._gpu_preview_slot_count)
            ]
            self._gpu_preview_ready_events = [
                torch.cuda.Event() for _ in range(self._gpu_preview_slot_count)
            ]
            self._gpu_preview_release_events = [
                torch.cuda.Event() for _ in range(self._gpu_preview_slot_count)
            ]
            self._gpu_preview_slot_used = [False] * self._gpu_preview_slot_count
            self._gpu_preview_size = (width, height)
            self._gpu_preview_format = format_value
            return True
        except Exception as exc:
            self._close_gpu_preview_target()
            if not self._gpu_preview_unavailable_logged:
                self._gpu_preview_unavailable_logged = True
                print(
                    "[OpenXRViewer] GPU preview unavailable; preview disabled: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            return False

    def _preview_world_quad_push_constants(
        self,
        view: Any,
        position: tuple[float, float, float],
        size: tuple[float, float],
        rotation: tuple[float, ...],
    ) -> bytes:
        view_projection = (
            _fov_to_proj_mat4_d3d(
                view.fov,
                near=self._profile_near_plane,
                far=self._profile_far_plane,
            )
            @ _pose_to_view_mat4(view.pose)
        ).astype(np.float32)
        view_projection[1, :] *= -1.0
        model = _quat_xyzw_to_mat4(rotation).astype(np.float32)
        values = np.concatenate(
            (
                view_projection.reshape(-1, order="F"),
                np.asarray((*position, 0.0), dtype=np.float32),
                np.asarray((*model[:3, 0], 0.0), dtype=np.float32),
                np.asarray((*model[:3, 1], 0.0), dtype=np.float32),
                np.asarray(
                    (
                        float(size[0]) * 0.5,
                        float(size[1]) * 0.5,
                        0.0,
                        0.0,
                    ),
                    dtype=np.float32,
                ),
            )
        ).astype("<f4", copy=False)
        if values.size != 32 or not np.all(np.isfinite(values)):
            raise ValueError("preview Quad transform is invalid")
        return values.tobytes()

    def _preview_curved_fps_segments(
        self,
        position: tuple[float, float, float],
        size: tuple[float, float],
        rotation: tuple[float, ...],
        texture_width: int,
    ) -> list[tuple[tuple[float, float, float], tuple[float, float], tuple[float, ...], tuple[float, float, float, float]]]:
        """Mirror the headset's tangent-segment FPS panel on a cylinder."""
        if not self._screen_curved or texture_width <= 0:
            return []
        screen = self._effective_filament_screen()
        if screen is None:
            return []
        screen_position, screen_width, _screen_height, _screen_rotation = screen
        half_angle = self._effective_screen_curve_half_angle()
        panel_width, panel_height = (float(value) for value in size)
        if (
            half_angle <= 1e-6
            or screen_width <= 0.0
            or panel_width <= 0.0
            or panel_height <= 0.0
        ):
            return []
        radius = float(screen_width) / (2.0 * half_angle)
        total_angle = min(panel_width / radius, 2.0 * half_angle)
        if not math.isfinite(radius) or not math.isfinite(total_angle) or total_angle <= 1e-6:
            return []
        segment_count = max(4, min(8, int(math.ceil(total_angle / 0.08))))
        screen_pose = self._filament_screen_pose_mat4()
        local_position = screen_pose[:3, :3].T @ (
            np.asarray(position, dtype=np.float64) - screen_pose[:3, 3]
        )
        theta_center = float(local_position[0]) / radius
        theta_start = max(
            -half_angle,
            min(half_angle - total_angle, theta_center - total_angle / 2.0),
        )
        segments = []
        for index in range(segment_count):
            x0 = index * texture_width // segment_count
            x1 = (index + 1) * texture_width // segment_count
            if x1 <= x0:
                continue
            theta0 = theta_start + total_angle * (x0 / texture_width)
            theta1 = theta_start + total_angle * (x1 / texture_width)
            delta = theta1 - theta0
            theta = (theta0 + theta1) / 2.0
            tangent = np.asarray(
                (math.cos(theta), 0.0, math.sin(theta)), dtype=np.float64
            )
            up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
            normal = np.cross(tangent, up)
            sagitta = radius * (1.0 - math.cos(delta / 2.0))
            local_midpoint = np.asarray(
                (
                    radius * math.sin(theta),
                    float(local_position[1]),
                    radius * (1.0 - math.cos(theta)),
                ),
                dtype=np.float64,
            ) + normal * (sagitta + 0.003)
            pose_matrix = np.eye(4, dtype=np.float64)
            pose_matrix[:3, :3] = screen_pose[:3, :3] @ np.column_stack(
                (tangent, up, normal)
            )
            pose_matrix[:3, 3] = (
                np.asarray(screen_position, dtype=np.float64)
                + screen_pose[:3, :3] @ local_midpoint
            )
            segment_position, segment_rotation = self._overlay_pose_from_matrix(
                pose_matrix
            )
            segment_width = 2.0 * radius * math.sin(delta / 2.0)
            segments.append(
                (
                    segment_position,
                    (segment_width, panel_height),
                    segment_rotation,
                    (x0 / texture_width, 0.0, (x1 - x0) / texture_width, 1.0),
                )
            )
        return segments

    def _release_gpu_preview_item(self, item: Any) -> None:
        """Retire a preview item that will never reach the desktop consumer."""
        event = getattr(item, "viewer_release_event", None)
        if event is None:
            return
        try:
            import torch

            tensor = getattr(item, "viewer_frame_cuda", None)
            stream = torch.cuda.current_stream(
                device=getattr(tensor, "device", None)
            )
            event.record(stream)
        except Exception:
            pass

    def _submit_gpu_left_eye_preview(
        self,
        frame: VulkanStereoOutputFrame,
        projection_resource: VulkanImageResource | None,
        views: list[Any],
        completion_timeline: int,
        *,
        screen_in_projection: bool,
    ) -> None:
        preview_queue = self._preview_queue
        if (
            preview_queue is None
            or self._preview_interval_s <= 0.0
            or not views
            or self.vulkan is None
            or self._vulkan_projection_screen_pass is None
            or self._gpu_preview_unavailable_logged
        ):
            return
        now = time.perf_counter()
        if now - self._preview_last_submit < self._preview_interval_s:
            return
        if projection_resource is None and not self.swapchains:
            return
        eye_extent = projection_resource if projection_resource is not None else self.swapchains[0]
        projection_width = int(eye_extent.width)
        projection_height = int(eye_extent.height)
        projection_crop = _sixteen_by_nine_source_rect(
            projection_width, projection_height
        )
        crop_width = projection_crop[2] - projection_crop[0]
        preview_width = max(2, min(int(self._preview_max_side), int(crop_width)))
        preview_height = max(2, int(round(preview_width * 9.0 / 16.0)))
        scene_width = preview_width
        scene_height = max(
            2, int(round(preview_width * projection_height / max(projection_width, 1)))
        )
        source_format = projection_resource.format if projection_resource is not None else frame.left_eye.format
        format_value = int(self.swapchain_format or source_format)
        if not self._ensure_gpu_preview_target(
            preview_width,
            preview_height,
            format_value,
            scene_width,
            scene_height,
        ):
            return
        if (
            len(self._gpu_preview_images) != self._gpu_preview_slot_count
            or len(self._gpu_preview_scene_images) != self._gpu_preview_slot_count
            or len(self._gpu_preview_semaphores) != self._gpu_preview_slot_count
            or self._gpu_preview_importer is None
        ):
            return
        slot = -1
        for offset in range(len(self._gpu_preview_tensors)):
            candidate = (self._gpu_preview_slot + offset) % len(
                self._gpu_preview_tensors
            )
            if not self._gpu_preview_slot_used[candidate] or bool(
                self._gpu_preview_release_events[candidate].query()
            ):
                slot = candidate
                break
        if slot < 0:
            return
        self._gpu_preview_slot = (slot + 1) % len(self._gpu_preview_tensors)
        preview_image = self._gpu_preview_images[slot]
        scene_image = self._gpu_preview_scene_images[slot]
        preview_semaphore = self._gpu_preview_semaphores[slot]
        if preview_image.resource is None or scene_image.resource is None:
            return
        if projection_resource is None:
            scene_copy_timeline = self.vulkan.clear_color_image(
                scene_image.resource.image, self.config.clear_color
            )
        else:
            scene_copy_timeline = self.vulkan.copy_image(
                projection_resource,
                scene_image.resource,
                wait_for_timeline=int(completion_timeline) or None,
                resize=True,
                filter_mode=self.vulkan.vk.VK_FILTER_LINEAR,
            )
        overlay_draws: list[dict[str, Any]] = []
        if not screen_in_projection and isinstance(frame.left_eye, VulkanImageResource):
            screen_source = self._gpu_preview_image_view(frame.left_eye)
            overlay_draws.append(
                {
                    "source": screen_source,
                    "push_constants": self._projection_screen_push_constants(views[0]),
                    "source_crop_uv": self._screen_crop_uv(),
                    "edge_softening": self._screen_edge_softening,
                }
            )
        for spec in self._last_tool_quad_preview_specs:
            if len(spec) < 7:
                continue
            source = spec[5]
            content_size = spec[6]
            if source is None or content_size is None:
                continue
            content_width = int(content_size[0])
            content_height = int(content_size[1])
            source_width = int(getattr(source, "width", 0))
            source_height = int(getattr(source, "height", 0))
            if min(content_width, content_height, source_width, source_height) <= 0:
                continue
            preview_source = self._gpu_preview_image_view(source)
            if str(spec[0]) == "screen_fps":
                segments = self._preview_curved_fps_segments(
                    tuple(float(value) for value in spec[2]),
                    (float(spec[3][0]), float(spec[3][1])),
                    tuple(float(value) for value in spec[4]),
                    content_width,
                )
                if segments:
                    for segment_position, segment_size, segment_rotation, crop_uv in segments:
                        overlay_draws.append(
                            {
                                "source": preview_source,
                                "push_constants": self._preview_world_quad_push_constants(
                                    views[0],
                                    segment_position,
                                    segment_size,
                                    segment_rotation,
                                ),
                                "source_crop_uv": (
                                    crop_uv[0] * content_width / source_width,
                                    crop_uv[1] * content_height / source_height,
                                    crop_uv[2] * content_width / source_width,
                                    crop_uv[3] * content_height / source_height,
                                ),
                            }
                        )
                    continue
            overlay_draws.append(
                {
                    "source": preview_source,
                    "push_constants": self._preview_world_quad_push_constants(
                        views[0],
                        tuple(float(value) for value in spec[2]),
                        (float(spec[3][0]), float(spec[3][1])),
                        tuple(float(value) for value in spec[4]),
                    ),
                    "source_crop_uv": (
                        0.0,
                        0.0,
                        content_width / source_width,
                        content_height / source_height,
                    ),
                }
            )
        if _env_flag("D2S_OPENXR_PREVIEW_DEBUG", default=False):
            print(
                "[OpenXRViewer] GPU preview overlay diagnostics: "
                f"screen_in_projection={screen_in_projection} "
                f"draws={len(overlay_draws)} "
                f"specs={[(str(spec[0]), tuple(spec[3])) for spec in self._last_tool_quad_preview_specs]}",
                flush=True,
            )
        self._gpu_preview_timeline_values[slot] += 1
        signal_value = int(self._gpu_preview_timeline_values[slot])
        if overlay_draws:
            overlay_timeline = int(
                self._vulkan_projection_screen_pass.submit_overlay_quads(
                    scene_image.resource,
                    overlay_draws,
                    wait_for_timeline=scene_copy_timeline,
                )
            )
        else:
            overlay_timeline = scene_copy_timeline

        if projection_resource is None:
            # The displayed stereo slot can be reused after the preview's last
            # read of the left eye completes on the graphics queue.
            frame.metadata["_vulkan_consumer_release_timeline"] = max(
                int(frame.metadata.get("_vulkan_consumer_release_timeline", 0)),
                overlay_timeline,
            )

        # The desktop window is 16:9, but the OpenXR eye target is taller.
        # Render the world-space overlays in the eye's full aspect first, then
        # crop/scale the finished scene. Cropping the background first made
        # the screen layer appear displaced relative to its true pose.
        final_crop = _sixteen_by_nine_source_rect(scene_width, scene_height)
        timeline = int(
            self.vulkan.copy_image(
                scene_image.resource,
                preview_image.resource,
                wait_for_timeline=overlay_timeline,
                resize=True,
                filter_mode=self.vulkan.vk.VK_FILTER_LINEAR,
                source_rect=final_crop,
                destination_rect=(0, 0, preview_width, preview_height),
                signal_semaphore=preview_semaphore.semaphore,
                signal_semaphore_value=signal_value,
            )
        )
        try:
            import torch

            stream = torch.cuda.current_stream(
                device=self._gpu_preview_tensors[slot].device
            )
            self._gpu_preview_importer.wait_semaphore(
                preview_semaphore,
                value=signal_value,
                stream=int(stream.cuda_stream),
            )
            self._gpu_preview_importer.copy_tensor_from_vulkan(
                preview_image,
                self._gpu_preview_tensors[slot],
                stream=int(stream.cuda_stream),
            )
            self._gpu_preview_ready_events[slot].record(stream)
            self._gpu_preview_slot_used[slot] = True
            item = (
                SimpleNamespace(
                    viewer_frame_cuda=self._gpu_preview_tensors[slot],
                    viewer_ready_event=self._gpu_preview_ready_events[slot],
                    viewer_release_event=self._gpu_preview_release_events[slot],
                    viewer_gpu_slot=slot,
                    debug_info={
                        "preview_source": "openxr_gpu_left_eye",
                        "preview_size": (preview_width, preview_height),
                        "preview_gpu_timeline": int(timeline),
                        "preview_gpu_slot": int(slot),
                    },
                ),
                now,
            )
            try:
                preview_queue.put_nowait(item)
            except queue.Full:
                # Never release a slot merely because its queue entry was
                # dropped. The release event is the sole ownership proof that
                # the consumer is done with that CUDA image.
                try:
                    previous, _started = preview_queue.get_nowait()
                    self._release_gpu_preview_item(previous)
                except queue.Empty:
                    pass
                try:
                    preview_queue.put_nowait(item)
                except queue.Full:
                    self._release_gpu_preview_item(item)
            self._preview_last_submit = now
        except Exception as exc:
            # Keep the slot marked used until its event has actually retired;
            # recording the event here also covers a failed queue handoff.
            try:
                self._gpu_preview_release_events[slot].record(
                    torch.cuda.current_stream(
                        device=self._gpu_preview_tensors[slot].device
                    )
                )
            except Exception:
                pass
            if not self._preview_error_logged:
                self._preview_error_logged = True
                print(
                    "[OpenXRViewer] GPU preview submission failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _submit_quad_only_preview(
        self, views: list[Any], output_frame: VulkanStereoOutputFrame | None
    ) -> None:
        # A skipped quality update can leave the previous frame on the Quad.
        # Mirror only a source that is still owned and matches that screen.
        with self._output_lock:
            displayed_frame = self._displayed_output
        for frame in (output_frame, displayed_frame):
            if (
                frame is not None
                and frame.frame_id == self._screen_quad_reprojection_frame_id
                and isinstance(frame.left_eye, VulkanImageResource)
            ):
                self._submit_xr_left_eye_preview(frame, None, views, 0, screen_in_projection=False)
                return

    def _submit_xr_left_eye_preview(
        self,
        frame: VulkanStereoOutputFrame,
        projection_resource: VulkanImageResource | None,
        views: list[Any],
        completion_timeline: int,
        *,
        screen_in_projection: bool,
    ) -> None:
        """Submit the final XR left eye through the GPU-only preview path."""
        try:
            self._submit_gpu_left_eye_preview(
                frame,
                projection_resource,
                views,
                completion_timeline,
                screen_in_projection=screen_in_projection,
            )
        except Exception as exc:
            if not self._preview_error_logged:
                self._preview_error_logged = True
                print(
                    f"[OpenXRViewer] GPU preview composition failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _advance_filament_multiview_layer_readback(self) -> bool:
        """Delay diagnostic capture until Filament has compiled and rendered materials."""
        if (
            not self._filament_multiview_layer_readback_requested
            or self._filament_multiview_layer_readback_done
            or not self._multiview_active
        ):
            return False
        self._filament_multiview_layer_readback_frame += 1
        if self._filament_multiview_layer_readback_frame == 1:
            print(
                "[OpenXRViewer] Filament multiview layer readback deferred: "
                f"capture_frame={self._filament_multiview_layer_readback_delay_frames}",
                flush=True,
            )
        return (
            self._filament_multiview_layer_readback_frame
            >= self._filament_multiview_layer_readback_delay_frames
        )

    def _render_filament_for_projection_composer(
        self,
        render_views: list[Any],
        acquired_images: list[tuple[_EyeSwapchain, int]],
        animation_time: float,
        record_time: Callable[[str, float], None],
    ) -> list[Any]:
        """Render environment/controllers before Composer overlays the SBS image."""
        bridge = self.filament_bridge
        if bridge is None or len(acquired_images) != 2:
            return []
        finished_available = bool(
            getattr(bridge, "finished_drawing_semaphore_abi_available", False)
        )
        semaphores: list[Any] = []
        deferred = self._rocm_deferred_filament_eye_end_enabled(
            bridge, finished_available=finished_available
        )
        if deferred and not self._rocm_deferred_filament_logged:
            print(
                "[OpenXRViewer] ROCm deferred Filament eye submits enabled; "
                "Vulkan waits on per-eye completion semaphores",
                flush=True,
            )
            self._rocm_deferred_filament_logged = True
        try:
            for eye_index, (eye, image_index) in enumerate(acquired_images):
                state_started = time.perf_counter()
                bridge.set_active_eye(eye_index)
                _update_filament_camera(
                    bridge,
                    render_views[eye_index],
                    near_plane=self._profile_near_plane,
                    far_plane=self._profile_far_plane,
                )
                record_time(f"openxr_filament_eye{eye_index}_state", state_started)
                bridge.set_acquired_image(image_index)
                queue_started = time.perf_counter()
                if (
                    self._filament_controller_overlay_after_composer
                    and bool(getattr(bridge, "controller_overlay_abi_available", False))
                    and bool(getattr(bridge, "background_frame_abi_available", False))
                ):
                    bridge.begin_background_frame()
                else:
                    bridge.begin_frame()
                record_time(f"openxr_filament_eye{eye_index}_queue", queue_started)
                finish_started = time.perf_counter()
                if deferred:
                    bridge.end_frame_deferred()
                else:
                    bridge.end_frame()
                record_time(
                    f"openxr_filament_eye{eye_index}_finish_wait", finish_started
                )
                if finished_available:
                    semaphore = bridge.get_finished_drawing_semaphore()
                    if semaphore is not None:
                        semaphores.append(semaphore)
                if eye_index < len(self._filament_depth_attachments):
                    adopt_depth = getattr(
                        self.vulkan, "adopt_external_depth_attachment", None
                    )
                    if callable(adopt_depth):
                        adopt_depth(self._filament_depth_attachments[eye_index].resource)
        except Exception:
            if semaphores:
                try:
                    self.vulkan.submit_on(
                        "graphics",
                        lambda _command_buffer: None,
                        wait_semaphore=tuple(semaphores),
                    )
                except Exception:
                    pass
            raise
        self._filament_background_frame_count += 1
        return semaphores

    def _rocm_deferred_filament_eye_end_enabled(
        self, bridge: Any, *, finished_available: bool
    ) -> bool:
        """Opt in to async eye submission only on semaphore-safe ROCm composition."""
        return bool(
            self._rocm_backend
            and _env_flag("D2S_ROCM_OPENXR_DEFER_FILAMENT_EYES", default=False)
            and finished_available
            and bool(getattr(bridge, "stereo_batch_submit_abi_available", False))
            and callable(getattr(bridge, "end_frame_deferred", None))
            and callable(getattr(bridge, "get_finished_drawing_semaphore", None))
        )

    def _render_filament_controller_overlay(
        self,
        acquired_images: list[tuple[_EyeSwapchain, int]],
        record_time: Callable[[str, float], None],
        render_views: list[Any] | None = None,
    ) -> int | None:
        bridge = self.filament_bridge
        if (
            not self._filament_controller_overlay_after_composer
            or bridge is None
            or self._multiview_active
            or self._vulkan_controller_proxy_enabled
            or self._single_sbs_projection_active
            or getattr(self, "_filament_controller_overlay_empty", False)
        ):
            return
        if not bool(getattr(bridge, "controller_overlay_abi_available", False)):
            if not getattr(self, "_filament_controller_overlay_unavailable_logged", False):
                self._filament_controller_overlay_unavailable_logged = True
                print(
                    "[OpenXRViewer] Filament controller overlay unavailable: "
                    "rebuild the native Bridge",
                    flush=True,
                )
            return
        semaphores: list[Any] = []
        completion_timeline = None
        deferred_batch = bool(
            len(acquired_images) == 2
            and getattr(bridge, "controller_overlay_batch_abi_available", False)
            and getattr(bridge, "finished_drawing_semaphore_abi_available", False)
            and callable(getattr(bridge, "render_controller_overlay_deferred", None))
            and callable(getattr(bridge, "finish_frame_batch", None))
            and callable(getattr(bridge, "get_finished_drawing_semaphore", None))
            and callable(getattr(self.vulkan, "submit_on", None))
        )
        deferred_batch_started = False
        deferred_eye_indices: list[int] = []
        try:
            for eye_index, (_eye, image_index) in enumerate(acquired_images):
                started = time.perf_counter()
                bridge.set_active_eye(eye_index)
                if render_views is not None:
                    _update_filament_camera(
                        bridge,
                        render_views[eye_index],
                        near_plane=self._profile_near_plane,
                        far_plane=self._profile_far_plane,
                    )
                bridge.set_acquired_image(image_index)
                if deferred_batch:
                    deferred_batch_started = True
                    bridge.render_controller_overlay_deferred()
                    deferred_eye_indices.append(eye_index)
                    record_time(
                        f"openxr_filament_controller_overlay_submit_eye{eye_index}",
                        started,
                    )
                else:
                    bridge.render_controller_overlay()
                    record_time(
                        f"openxr_filament_controller_overlay_eye{eye_index}", started
                    )
                if (
                    not deferred_batch
                    and bool(
                        getattr(
                            bridge, "finished_drawing_semaphore_abi_available", False
                        )
                    )
                ):
                    semaphore = bridge.get_finished_drawing_semaphore()
                    if semaphore is not None:
                        semaphores.append(semaphore)
        finally:
            active_exception = sys.exc_info()[1]
            cleanup_error: Exception | None = None
            if deferred_batch_started:
                started = time.perf_counter()
                try:
                    bridge.finish_frame_batch()
                except Exception as exc:
                    cleanup_error = exc
                finally:
                    record_time(
                        "openxr_filament_controller_overlay_batch_wait", started
                    )
                for eye_index in deferred_eye_indices:
                    try:
                        bridge.set_active_eye(eye_index)
                        semaphore = bridge.get_finished_drawing_semaphore()
                        if semaphore is not None:
                            semaphores.append(semaphore)
                    except Exception as exc:
                        cleanup_error = cleanup_error or exc
            # Synchronizing Filament does not consume its binary signals.
            # Drain both eye signals before the swapchain slots are reused.
            if semaphores:
                started = time.perf_counter()
                try:
                    completion_timeline = self.vulkan.submit_on(
                        "graphics",
                        lambda _command_buffer: None,
                        wait_semaphore=tuple(semaphores),
                    )
                except Exception as exc:
                    cleanup_error = cleanup_error or exc
                finally:
                    record_time("openxr_filament_completion_drain", started)
            if cleanup_error is not None:
                if active_exception is None:
                    raise cleanup_error
                print(
                    "[OpenXRViewer] Filament controller overlay cleanup failed: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}",
                    flush=True,
                )
        if not getattr(self, "_filament_controller_overlay_logged", False):
            self._filament_controller_overlay_logged = True
            print(
                "[OpenXRViewer] Filament controller overlay active: "
                "order=environment->screen/glow->controller/laser/guide",
                flush=True,
            )
        return completion_timeline

    def _can_skip_filament_background(self) -> bool:
        """Return whether the stable empty dark-room path is safe.

        An authored dark room has no Filament background to draw, even when
        the screen temporarily shares Projection with Glow or the controllers.
        """
        if self._screen_quad_reprojection_requested and not (
            self._screen_quad_reprojection_active
            or self._last_screen_quad_layers
            or self._filament_profile_data.get("dark_room_background", False)
        ):
            return False
        profile_allows_skip = (
            not self.config.filament_profile_path
            or bool(self._filament_profile_data.get("dark_room_background", False))
        )
        return bool(
            self.filament_bridge is not None
            # Older bridges finish their bounded startup tracing in end_frame,
            # which the controller-only ABI does not call. Warm up both eyes
            # first so skipping backgrounds cannot turn tracing into frame logs.
            and self._filament_background_frame_count >= 8
            and profile_allows_skip
            and not self.config.filament_glb_path
            and not self.config.filament_panorama_path
            and not self._multiview_active
            and not self._passthrough_backdrop
            and not self._filament_projection_only
            and self._filament_controller_overlay_after_composer
            and getattr(self.filament_bridge, "controller_overlay_abi_available", False)
        )

    def _can_precompose_filament_controllers(self) -> bool:
        # Drawing controllers before the CUDA-ready wait avoids a CPU/GPU
        # round trip through Filament's synchronous overlay. Destination alpha
        # keeps the screen behind the premultiplied controller pixels.
        #
        # This path is only valid with a transparent projection clear. The
        # screen-underlay pipeline consumes destination alpha; with an opaque
        # black clear it would hide the entire screen, and the runtime backdrop
        # would still show through outside the finite screen quad. Opaque
        # clears therefore use the normal screen pass followed by the
        # transparent controller layer.
        clear_alpha = float(self.config.clear_color[3])
        return bool(
            self._can_skip_filament_background()
            and not self._rocm_backend
            and self._filament_glow_mode == "off"
            and not self.config.filament_panorama_path
            and not self._vulkan_projection_quality_chain_requested
            and clear_alpha == 0.0
            and not getattr(self, "_filament_controller_overlay_empty", False)
            and callable(getattr(self.filament_bridge, "render_controller_overlay", None))
        )

    def _render_controller_composition_layer(
        self, views: list[Any]
    ) -> Any | None:
        bridge = self.filament_bridge
        swapchain = self._controller_composition_swapchain
        if (
            bridge is None
            or swapchain is None
            or not self._multiview_active
            or not bool(
                getattr(
                    bridge, "controller_composition_layer_abi_available", False
                )
            )
        ):
            return None
        started = time.perf_counter()
        with _acquired_swapchain_image(self.xr, swapchain) as image_index:
            with getattr(self.vulkan, "_lock", nullcontext()):
                bridge.render_controller_composition_layer(image_index)
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_controller_composition_layer",
                time.perf_counter() - started,
            )
        if not self._controller_composition_layer_logged:
            self._controller_composition_layer_logged = True
            print(
                "[OpenXRViewer] Controller composition layer active: "
                "order=projection->quad->controller/laser/guide",
                flush=True,
            )
        return OpenXrCompositionBuilder(
            self.xr, self.reference_space
        ).projection_layer(
            views,
            [swapchain],
            layer_flags=(
                self.xr.CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT
            ),
        )

    def _render_vulkan_controller_proxy_layer(
        self, views: list[Any]
    ) -> Any | None:
        swapchains = self._vulkan_controller_proxy_swapchains
        screen_pass = self._vulkan_projection_screen_pass
        params = self._projection_controller_proxy_params()
        if (
            not self._vulkan_controller_proxy_enabled
            or screen_pass is None
            or params is None
            or len(swapchains) != 2
            or len(views) < 2
        ):
            return None
        acquired_images: list[tuple[_EyeSwapchain, int]] = []
        waited_images: list[tuple[_EyeSwapchain, int]] = []
        try:
            for eye in swapchains:
                with getattr(self.vulkan, "_lock", nullcontext()):
                    image_index = self.xr.acquire_swapchain_image(eye.handle)
                acquired_images.append((eye, image_index))
            for eye, image_index in acquired_images:
                self.xr.wait_swapchain_image(
                    eye.handle,
                    self.xr.SwapchainImageWaitInfo(timeout=self.xr.INFINITE_DURATION),
                )
                waited_images.append((eye, image_index))
            draws = []
            for eye_index, (eye, image_index) in enumerate(acquired_images):
                draws.append(
                    {
                        "target": eye.resources[image_index],
                        "array_layer": 0,
                        "eye_index": eye_index,
                        "frame_slot": int(self.frame_count) % 3,
                        "controller_proxy_params": params,
                        "controller_proxy_push_constants": (
                            self._projection_screen_push_constants(
                                views[eye_index]
                            )[:64]
                        ),
                        "clear_color": (0.0, 0.0, 0.0, 0.0),
                    }
                )
            screen_pass.submit_stereo_controller_proxy(
                draws,
                wait_for_timeline=0,
                clear_target=True,
            )
        except Exception as exc:
            print(
                "[OpenXRViewer] Vulkan controller proxy layer skipped: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return None
        finally:
            for eye, _image_index in waited_images:
                with getattr(self.vulkan, "_lock", nullcontext()):
                    self.xr.release_swapchain_image(eye.handle)
        if not self._vulkan_controller_proxy_layer_logged:
            self._vulkan_controller_proxy_layer_logged = True
            print(
                "[OpenXRViewer] Vulkan controller proxy layer active: "
                "order=projection->quad->controller/laser/guide",
                flush=True,
            )
        return OpenXrCompositionBuilder(self.xr, self.reference_space).projection_layer(
            views,
            swapchains,
            layer_flags=self.xr.CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT,
        )

    def _wait_for_media_swapchain_release(
        self,
        output_frame: VulkanStereoOutputFrame | None,
        record_time: Callable[[str, float], None],
    ) -> None:
        """Keep a released VDXR image from racing unfinished media draws."""
        if not isinstance(output_frame, VulkanStereoOutputFrame):
            return
        if (output_frame.metadata or {}).get("media_generation") is None:
            return
        if os.environ.get("D2S_OPENXR_WAIT_MEDIA_BEFORE_RELEASE", "1").strip().lower() in {
            "0", "false", "off", "no"
        }:
            return
        if bool(getattr(self.vulkan, "device_lost", False)):
            return
        wait_for_timeline = getattr(self.vulkan, "wait_for_timeline", None)
        try:
            wait_value = int(
                getattr(self.vulkan, "last_submitted_timeline_value", 0) or 0
            )
        except (AttributeError, TypeError, ValueError):
            wait_value = 0
        if callable(wait_for_timeline) and wait_value > 0:
            wait_started = time.perf_counter()
            wait_for_timeline(wait_value)
            record_time("openxr_media_wait_before_release", wait_started)

    def _render_projection_layer(
        self,
        views: list[Any],
        output_frame: VulkanStereoOutputFrame | None | object = _OUTPUT_FRAME_UNSET,
    ) -> Any | None:
        required_views = (
            2
            if self._multiview_active or self._single_sbs_projection_active
            else len(self.swapchains)
        )
        if len(views) < required_views:
            return None
        # The profile adjusts the Filament camera relative to the model. The
        # composition layer must retain the runtime-provided eye poses so the
        # OpenXR compositor keeps the rendered image aligned with the headset.
        composition_views = views
        render_views = self._apply_filament_profile(views)
        xr = self.xr
        if output_frame is _OUTPUT_FRAME_UNSET:
            with self._output_lock:
                output_frame = self._pending_output
                self._pending_output = None
        else:
            with self._output_lock:
                if self._pending_output is output_frame:
                    self._pending_output = None
        if isinstance(output_frame, VulkanStereoOutputFrame):
            with self._output_lock:
                self._rendering_output = output_frame
        with self._output_lock:
            sampling_frame = self._displayed_output
        if self._filament_animation_origin is None:
            self._filament_animation_origin = self._frame_now
        animation_time = max(0.0, self._frame_now - self._filament_animation_origin)
        acquired_images: list[tuple[_EyeSwapchain, int]] = []
        consumer_release_semaphores: list[int | None] = [None, None]
        consumer_completion_timeline: int | None = None
        submitted_filament_eyes: list[int] = []
        completion_drain_attempted = False
        finished_semaphore_available = False
        filament_composer_wait_semaphores: list[Any] = []
        filament_composer_rendered = False
        render_succeeded = False
        screen_quad_rendered_early = False
        self._vulkan_projection_composer_active = False
        self._screen_quad_reprojection_active = False
        composer_frame = (
            output_frame
            if isinstance(output_frame, VulkanStereoOutputFrame)
            else sampling_frame
        )
        presentation_frame = (
            composer_frame
            if isinstance(composer_frame, VulkanStereoOutputFrame)
            else None
        )
        use_vulkan_projection_composer = bool(
            self._vulkan_projection_composer_requested
            and isinstance(composer_frame, VulkanStereoOutputFrame)
        )
        controller_depth_overlay = self._controller_overlay_requires_projection_screen()
        # Glow has inner and outer bands. Veil extends toward the viewer.
        # Keep the original shared eye target for effects crossing the screen.
        use_screen_quad_reprojection = bool(
            self._screen_quad_reprojection_requested
            and not controller_depth_overlay
            and not (
                self._filament_glow_mode in {"glow", "veil"}
                and self._projection_glow_state() is not None
            )
            and (
                self._can_use_screen_quad_reprojection(composer_frame)
                or bool(self._last_screen_quad_layers)
            )
        )
        if controller_depth_overlay and not self._controller_depth_composition_logged:
            self._controller_depth_composition_logged = True
            print(
                "[OpenXRViewer] Controller depth composition active: "
                "screen=projection controllers=projection-screen-depth",
                flush=True,
            )
        skip_projection_screen = False
        filament_queue_lock = getattr(self.vulkan, "_lock", None)
        filament_queue_locked = False
        filament_state_prepared = False
        waited_images: list[tuple[_EyeSwapchain, int]] = []
        projection_started = time.perf_counter()
        self._projection_busy.set()

        def record_time(name: str, started: float) -> None:
            callback = self._on_breakdown_add_time
            if callback is not None:
                callback(name, max(0.0, time.perf_counter() - started))

        def prepare_filament_rendering() -> None:
            nonlocal filament_queue_locked, finished_semaphore_available, filament_state_prepared
            if filament_state_prepared:
                return
            if (
                self.filament_bridge is not None
                and filament_queue_lock is not None
                and not filament_queue_locked
            ):
                filament_lock_started = time.perf_counter()
                filament_queue_lock.acquire()
                filament_queue_locked = True
                record_time("openxr_filament_lock_wait", filament_lock_started)
            if self.filament_bridge is None:
                return
            # Glow is composed by VulkanProjectionScreenPass after the SBS
            # draw. Filament only owns environment/controller renderables.
            # Controller transforms and GLB animation state are shared by
            # both eye Views. Updating them twice adds owner-thread work
            # without changing either eye's scene state.
            self._update_controller_screen_light(
                presentation_frame, self.filament_bridge
            )
            self._update_environment_screen_lights(
                presentation_frame, self.filament_bridge
            )
            self._update_filament_controllers(self.filament_bridge)
            if hasattr(self.filament_bridge, "apply_animations"):
                self.filament_bridge.apply_animations(animation_time)
            finished_semaphore_available = bool(
                getattr(
                    self.filament_bridge,
                    "finished_drawing_semaphore_abi_available",
                    False,
                )
            )
            filament_state_prepared = True

        # Render the Quad before acquiring a Projection image. For a flat
        # dark-room scene with no tracked controllers, the Quad plus its
        # dedicated Glow Quad are the complete visible scene. Avoiding the
        # otherwise-empty Projection swapchain removes its compositor-induced
        # release stall from the XR hot path.
        previous_quad_frame_id = self._screen_quad_reprojection_frame_id
        if use_screen_quad_reprojection:
            try:
                if isinstance(composer_frame, VulkanStereoOutputFrame):
                    self._apply_screen_sampling_policy(composer_frame, composition_views)
                    self._report_screen_resolution(composition_views, composer_frame)
                    self._render_screen_quad_reprojection(
                        composer_frame,
                        composition_views,
                    )
                else:
                    self._reuse_screen_quad_layers()
                screen_quad_rendered_early = True
                if self._can_skip_projection_layer_for_quad():
                    if self._on_breakdown_inc is not None:
                        self._on_breakdown_inc("openxr_screen_quad_projection_skip", 1)
                    if self._on_breakdown_inc is not None:
                        if (
                            isinstance(output_frame, VulkanStereoOutputFrame)
                            and self._screen_quad_reprojection_frame_id != previous_quad_frame_id
                        ):
                            replayed_static_frame = bool(
                                output_frame.metadata.get(
                                    "replayed_static_frame", False
                                )
                            )
                            screen_event = (
                                "openxr_replayed_screen_frame"
                                if replayed_static_frame
                                else "openxr_new_screen_frame"
                            )
                        else:
                            screen_event = "openxr_reused_screen_frame"
                        self._on_breakdown_inc(screen_event, 1)
                    if self._on_breakdown_set_latest is not None:
                        self._on_breakdown_set_latest(
                            "openxr_screen_quad_reprojection_requested",
                            self._screen_quad_reprojection_requested,
                        )
                        self._on_breakdown_set_latest(
                            "openxr_screen_quad_reprojection_active",
                            self._screen_quad_reprojection_active,
                        )
                        self._on_breakdown_set_latest(
                            "openxr_projection_path",
                            "screen_quad_reprojection",
                        )
                    self._projection_busy.clear()
                    return None
            except Exception as exc:
                use_screen_quad_reprojection = False
                self._screen_quad_reprojection_active = False
                self._screen_quad_reprojection_unavailable = True
                self._last_screen_quad_layers = []
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc("openxr_screen_quad_fallback", 1)
                self._report_screen_quad_reprojection_status(
                    "fallback", type(exc).__name__, str(exc)
                )

        try:
            # Acquire the complete stereo pair before entering either blocking
            # wait. This gives the runtime both requests up front and avoids
            # serializing the second acquire behind the first eye's wait.
            acquire_started = time.perf_counter()
            for eye in self.swapchains:
                with getattr(self.vulkan, "_lock", nullcontext()):
                    image_index = xr.acquire_swapchain_image(eye.handle)
                acquired_images.append((eye, image_index))
            record_time("openxr_projection_acquire_pair", acquire_started)

            wait_pair_started = time.perf_counter()
            for eye_index, (eye, image_index) in enumerate(acquired_images):
                wait_started = time.perf_counter()
                xr.wait_swapchain_image(
                    eye.handle,
                    xr.SwapchainImageWaitInfo(timeout=xr.INFINITE_DURATION),
                )
                waited_images.append((eye, image_index))
                record_time(
                    f"openxr_projection_wait_eye{eye_index}", wait_started
                )
            record_time("openxr_swapchain_wait", wait_pair_started)

            if self._projection_array_eye_diagnostic:
                self._render_projection_array_eye_diagnostic(acquired_images)
                render_succeeded = True
            elif self._vulkan_multiview_eye_diagnostic:
                self._render_vulkan_multiview_eye_diagnostic(acquired_images)
                render_succeeded = True

            shared_prepare_started = time.perf_counter()
            if use_vulkan_projection_composer and presentation_frame is not None:
                sampling_frame = presentation_frame
            if not screen_quad_rendered_early:
                self._apply_screen_sampling_policy(
                    presentation_frame,
                    views,
                )
                self._report_screen_resolution(views, presentation_frame)
            if self.filament_bridge is not None:
                prepare_filament_rendering()
            record_time("openxr_projection_shared_prepare", shared_prepare_started)

            if use_screen_quad_reprojection:
                try:
                    if not screen_quad_rendered_early:
                        if isinstance(composer_frame, VulkanStereoOutputFrame):
                            self._render_screen_quad_reprojection(
                                composer_frame,
                                composition_views,
                            )
                        else:
                            self._reuse_screen_quad_layers()
                    self._clear_projection_targets(acquired_images)
                    skip_projection_screen = True
                    if not use_vulkan_projection_composer and self.filament_bridge is None:
                        render_succeeded = True
                except Exception as exc:
                    use_screen_quad_reprojection = False
                    skip_projection_screen = False
                    self._screen_quad_reprojection_active = False
                    self._screen_quad_reprojection_unavailable = True
                    self._last_screen_quad_layers = []
                    if self._on_breakdown_inc is not None:
                        self._on_breakdown_inc("openxr_screen_quad_fallback", 1)
                    self._report_screen_quad_reprojection_status(
                        "fallback", type(exc).__name__, str(exc)
                    )
                    use_vulkan_projection_composer = bool(
                        self._vulkan_projection_composer_requested
                        and isinstance(composer_frame, VulkanStereoOutputFrame)
                    )
            if not render_succeeded and use_vulkan_projection_composer:
                try:
                    filament_hdr_sources: tuple[Any, ...] = ()
                    skip_filament_background = self._can_skip_filament_background()
                    controller_underlay = self._can_precompose_filament_controllers()
                    controller_underlay_failed = False
                    if controller_underlay:
                        try:
                            # This is the final opaque projection layer. Clearing
                            # alpha to zero lets the runtime's own dark backdrop
                            # show through outside the screen when Glow is off.
                            self._clear_projection_targets(
                                acquired_images, clear_color=self.config.clear_color
                            )
                            self._render_filament_controller_overlay(
                                acquired_images, record_time, render_views=render_views
                            )
                        except Exception as exc:
                            controller_underlay = False
                            controller_underlay_failed = True
                            if not getattr(self, "_filament_pair_failure_logged", False):
                                self._filament_pair_failure_logged = True
                                print(
                                    "[OpenXRViewer] Filament controller underlay skipped; "
                                    f"keeping stereo screen pair: {type(exc).__name__}: {exc}",
                                    flush=True,
                                )
                    filament_background_failed = False
                    if self.filament_bridge is not None and not skip_filament_background:
                        try:
                            if self._multiview_active:
                                finished = self._render_filament_multiview(
                                    render_views,
                                    presentation_frame,
                                    finished_semaphore_available,
                                    record_time,
                                )
                                filament_composer_wait_semaphores = (
                                    [finished] if finished is not None else []
                                )
                                if self._filament_multiview_current is None:
                                    raise RuntimeError(
                                        "Filament multiview HDR frame was not published"
                                    )
                                filament_hdr_sources = tuple(
                                    self._filament_multiview_current.layer_resources
                                )
                            else:
                                filament_composer_wait_semaphores = (
                                    self._render_filament_for_projection_composer(
                                        render_views,
                                        acquired_images,
                                        animation_time,
                                        record_time,
                                    )
                                )
                            filament_composer_rendered = True
                        except Exception as exc:
                            filament_background_failed = True
                            filament_composer_wait_semaphores = []
                            filament_hdr_sources = ()
                            filament_composer_rendered = False
                            controller_underlay = False
                            deferred_finish = getattr(
                                self.filament_bridge, "finish_frame_batch", None
                            )
                            if (
                                callable(deferred_finish)
                                and self._rocm_deferred_filament_eye_end_enabled(
                                    self.filament_bridge,
                                    finished_available=finished_semaphore_available,
                                )
                            ):
                                try:
                                    deferred_finish()
                                except Exception:
                                    pass
                            if not getattr(self, "_filament_pair_failure_logged", False):
                                self._filament_pair_failure_logged = True
                                print(
                                    "[OpenXRViewer] Filament eye pair skipped; "
                                    f"keeping stereo screen pair: {type(exc).__name__}: {exc}",
                                    flush=True,
                                )
                    if filament_background_failed or (
                        controller_underlay_failed and not filament_composer_rendered
                    ):
                        # A failed per-eye Filament pass may have touched only
                        # one swapchain image. Clear the pair before the Vulkan
                        # screen pass so no half-updated eye reaches xrEndFrame.
                        self._clear_projection_targets(acquired_images)
                    if filament_composer_wait_semaphores or filament_hdr_sources or controller_underlay:
                        composer_timeline = self._render_vulkan_projection_composer(
                            composer_frame,
                            acquired_images,
                            composition_views,
                            filament_wait_semaphores=filament_composer_wait_semaphores,
                            filament_hdr_sources=filament_hdr_sources,
                            controller_underlay=controller_underlay,
                            skip_screen=skip_projection_screen,
                        )
                    else:
                        composer_timeline = self._render_vulkan_projection_composer(
                            composer_frame,
                            acquired_images,
                            composition_views,
                            skip_screen=skip_projection_screen,
                            clear_glow_target=skip_filament_background and not skip_projection_screen,
                        )
                    # The screen submission consumes the Filament completion
                    # semaphores as a single stereo pair. Do not wait them again
                    # if an optional later overlay stage fails.
                    filament_composer_wait_semaphores = []
                    overlay_timeline = None
                    if not controller_underlay:
                        try:
                            overlay_timeline = self._render_filament_controller_overlay(
                                acquired_images,
                                record_time,
                                render_views=render_views if skip_filament_background else None,
                            )
                        except Exception as exc:
                            if not getattr(self, "_filament_overlay_failure_logged", False):
                                self._filament_overlay_failure_logged = True
                                print(
                                    "[OpenXRViewer] Filament controller overlay skipped; "
                                    f"restoring the stereo screen pair: {type(exc).__name__}: {exc}",
                                    flush=True,
                                )
                            self._clear_projection_targets(acquired_images)
                            composer_timeline = self._render_vulkan_projection_composer(
                                composer_frame,
                                acquired_images,
                                composition_views,
                                skip_screen=skip_projection_screen,
                            )
                            self._vulkan_projection_composer_frame_id = int(
                                composer_frame.frame_id
                            )
                            self._vulkan_projection_composer_active = True
                            filament_composer_rendered = False
                            controller_underlay = False
                            if isinstance(composer_frame.metadata, dict):
                                composer_frame.metadata[
                                    "_vulkan_consumer_release_timeline"
                                ] = max(
                                    int(
                                        composer_frame.metadata.get(
                                            "_vulkan_consumer_release_timeline", 0
                                        )
                                    ),
                                    int(composer_timeline),
                                )
                    elif self._on_breakdown_inc is not None:
                        self._on_breakdown_inc("openxr_controllers_precomposed", 1)
                    composer_timeline = max(int(composer_timeline), int(overlay_timeline or 0))
                    if acquired_images:
                        preview_eye, preview_index = acquired_images[0]
                        self._submit_xr_left_eye_preview(
                            composer_frame,
                            preview_eye.resources[preview_index],
                            composition_views,
                            composer_timeline,
                            screen_in_projection=not skip_projection_screen,
                        )
                    if skip_filament_background and self._on_breakdown_inc is not None:
                        self._on_breakdown_inc("openxr_filament_background_skipped", 1)
                    composer_frame.metadata["_vulkan_consumer_release_timeline"] = max(
                        int(
                            composer_frame.metadata.get(
                                "_vulkan_consumer_release_timeline", 0
                            )
                        ),
                        int(composer_timeline),
                    )
                    if self._filament_multiview_current_slot is not None:
                        self._filament_multiview_slot_timelines[
                            self._filament_multiview_current_slot
                        ] = int(composer_timeline)
                    render_succeeded = True
                except Exception as exc:
                    use_vulkan_projection_composer = False
                    # The fallback renders only the Filament environment and
                    # controllers. The SBS image stays Composer-only.
                    self._vulkan_projection_composer_active = False
                    fallback_status = (type(exc).__name__, str(exc))
                    if fallback_status != self._last_vulkan_projection_composer_fallback:
                        self._last_vulkan_projection_composer_fallback = fallback_status
                        print(
                            "[OpenXRViewer] Vulkan projection composer fallback: "
                            f"{fallback_status[0]}: {fallback_status[1]}\n"
                            f"{traceback.format_exc().rstrip()}",
                            flush=True,
                        )
                    if self._on_breakdown_inc is not None:
                        self._on_breakdown_inc(
                            "openxr_vulkan_projection_composer_fallback", 1
                        )
                    if filament_composer_rendered:
                        if (
                            filament_composer_wait_semaphores
                            and not self._filament_multiview_finished_consumed
                        ):
                            drain_started = time.perf_counter()
                            consumer_completion_timeline = self.vulkan.submit_on(
                                "graphics",
                                lambda _command_buffer: None,
                                wait_semaphore=filament_composer_wait_semaphores,
                            )
                            record_time("openxr_filament_completion_drain", drain_started)
                            if isinstance(sampling_frame, VulkanStereoOutputFrame):
                                sampling_frame.metadata[
                                    "_vulkan_consumer_release_timeline"
                                ] = max(
                                    int(
                                        sampling_frame.metadata.get(
                                            "_vulkan_consumer_release_timeline", 0
                                        )
                                    ),
                                    int(consumer_completion_timeline),
                                )
                        if self._multiview_active:
                            self._clear_projection_targets(acquired_images)
                        render_succeeded = True
                    else:
                        fallback_prepare_started = time.perf_counter()
                        prepare_filament_rendering()
                        record_time(
                            "openxr_vulkan_composer_fallback_prepare",
                            fallback_prepare_started,
                        )
            if (
                not render_succeeded
                and self._multiview_active
                and self.filament_bridge is not None
            ):
                finished = self._render_filament_multiview(
                    render_views,
                    presentation_frame,
                    finished_semaphore_available,
                    record_time,
                )
                consumer_completion_timeline = (
                    self._resolve_filament_multiview_hdr(
                        acquired_images,
                        [finished] if finished is not None else [],
                    )
                )
                render_succeeded = True
            if not render_succeeded:
                for eye_index, (eye, image_index) in enumerate(acquired_images):
                    if self.filament_bridge is not None:
                        bridge = self.filament_bridge
                        state_started = time.perf_counter()
                        bridge.set_active_eye(eye_index)
                        _update_filament_camera(
                            bridge,
                            render_views[eye_index],
                            near_plane=self._profile_near_plane,
                            far_plane=self._profile_far_plane,
                        )
                        record_time(
                            f"openxr_filament_eye{eye_index}_state", state_started
                        )
                        bridge.set_acquired_image(image_index)
                        queue_started = time.perf_counter()
                        bridge.begin_frame()
                        record_time(
                            f"openxr_filament_eye{eye_index}_queue", queue_started
                        )
                        finish_started = time.perf_counter()
                        bridge.end_frame()
                        record_time(
                            f"openxr_filament_eye{eye_index}_finish_wait",
                            finish_started,
                        )
                        submitted_filament_eyes.append(eye_index)
                        if finished_semaphore_available:
                            consumer_release_semaphores[eye_index] = (
                                bridge.get_finished_drawing_semaphore()
                            )
                    else:
                        image_address = _ctypes_handle_address(eye.images[image_index].image)
                        image = self.vulkan.image_handle_from_address(image_address)
                        self.vulkan.clear_color_image(image, self.config.clear_color)
            published_semaphores = tuple(
                semaphore
                for semaphore in consumer_release_semaphores
                if semaphore is not None
            )
            expected_semaphores = 1 if self._multiview_active else 2
            if (
                use_vulkan_projection_composer
                or filament_composer_rendered
                or self._filament_multiview_finished_consumed
            ):
                expected_semaphores = 0
            if (
                finished_semaphore_available
                and len(published_semaphores) != expected_semaphores
            ):
                if not getattr(self, "_filament_semaphore_mismatch_logged", False):
                    self._filament_semaphore_mismatch_logged = True
                    print(
                        "[OpenXRViewer] Filament completion semaphore mismatch: "
                        f"published={len(published_semaphores)} expected={expected_semaphores}; "
                        "continuing without re-waiting consumed signals",
                        flush=True,
                    )
                if self._on_breakdown_inc is not None:
                    self._on_breakdown_inc(
                        "openxr_filament_semaphore_mismatch", 1
                    )
                if expected_semaphores == 0:
                    # The Projection Composer has already consumed these
                    # render-finished signals as wait semaphores.
                    published_semaphores = ()
            readback_ready = self._advance_filament_multiview_layer_readback()
            readback_consumed_filament_semaphore = False
            if (
                published_semaphores
                and readback_ready
            ):
                consumer_completion_timeline = self._capture_filament_multiview_layers(
                    acquired_images,
                    None,
                    published_semaphores,
                )
                readback_consumed_filament_semaphore = True
            if published_semaphores and not readback_consumed_filament_semaphore:
                drain_started = time.perf_counter()
                completion_drain_attempted = True
                consumer_completion_timeline = self.vulkan.submit_on(
                    "graphics",
                    lambda _command_buffer: None,
                    wait_semaphore=published_semaphores,
                )
                record_time("openxr_filament_completion_drain", drain_started)
                if isinstance(sampling_frame, VulkanStereoOutputFrame):
                    sampling_frame.metadata["_vulkan_consumer_release_timeline"] = max(
                        int(
                            sampling_frame.metadata.get(
                                "_vulkan_consumer_release_timeline", 0
                            )
                        ),
                        int(consumer_completion_timeline),
                    )
            if readback_ready and not readback_consumed_filament_semaphore:
                self._capture_filament_multiview_layers(
                    acquired_images,
                    consumer_completion_timeline,
                )
            render_succeeded = True
            if presentation_frame is not None and (
                use_vulkan_projection_composer
                or use_screen_quad_reprojection
                or self.filament_bridge is None
            ):
                if self._on_breakdown_inc is not None:
                    new_screen_frame = (
                        isinstance(output_frame, VulkanStereoOutputFrame)
                        and (
                            not use_screen_quad_reprojection
                            or self._screen_quad_reprojection_frame_id != previous_quad_frame_id
                        )
                    )
                    replayed_static_frame = (
                        new_screen_frame and bool(output_frame.metadata.get("replayed_static_frame", False))
                    )
                    self._on_breakdown_inc(
                        (
                            "openxr_replayed_screen_frame"
                            if replayed_static_frame
                            else "openxr_new_screen_frame"
                        )
                        if new_screen_frame
                        else "openxr_reused_screen_frame",
                        1,
                    )
            if self._on_breakdown_set_latest is not None:
                self._on_breakdown_set_latest(
                    "openxr_vulkan_projection_composer_requested",
                    self._vulkan_projection_composer_requested,
                )
                self._on_breakdown_set_latest(
                    "openxr_vulkan_projection_quality_chain_requested",
                    self._vulkan_projection_quality_chain_requested,
                )
                self._on_breakdown_set_latest(
                    "openxr_vulkan_projection_quality_chain_active",
                    bool(
                        self._vulkan_projection_quality_chain_requested
                        and self._rocm_projection_quality_chain_enabled
                    ),
                )
                self._on_breakdown_set_latest(
                    "openxr_vulkan_projection_composer_active",
                    self._vulkan_projection_composer_active,
                )
                self._on_breakdown_set_latest(
                    "openxr_vulkan_projection_composer_frame_id",
                    (
                        self._vulkan_projection_composer_frame_id
                        if self._vulkan_projection_composer_active
                        else -1
                    ),
                )
                self._on_breakdown_set_latest(
                    "openxr_screen_quad_reprojection_requested",
                    self._screen_quad_reprojection_requested,
                )
                self._on_breakdown_set_latest(
                    "openxr_screen_quad_reprojection_active",
                    self._screen_quad_reprojection_active,
                )
                self._on_breakdown_set_latest(
                    "openxr_projection_path",
                    (
                        "screen_quad_reprojection"
                        if self._screen_quad_reprojection_active
                        else (
                            "vulkan_composer"
                            if self._vulkan_projection_composer_active
                            else (
                                "filament_multiview"
                                if self._multiview_active
                                else "filament_per_eye"
                            )
                        )
                    ),
                )
            sbs_capture_started = time.perf_counter()
            self._maybe_capture_sbs_sequence(presentation_frame)
            record_time("openxr_sbs_capture", sbs_capture_started)
        finally:
            if (
                not render_succeeded
                and self.filament_bridge is not None
                and submitted_filament_eyes
            ):
                try:
                    if not any(consumer_release_semaphores):
                        self.filament_bridge.wait_for_idle()
                    if finished_semaphore_available:
                        for eye_index in submitted_filament_eyes:
                            if consumer_release_semaphores[eye_index] is not None:
                                continue
                            self.filament_bridge.set_active_eye(eye_index)
                            consumer_release_semaphores[eye_index] = (
                                self.filament_bridge.get_finished_drawing_semaphore()
                            )
                    if (
                        not completion_drain_attempted
                        and any(consumer_release_semaphores)
                        and not bool(getattr(self.vulkan, "device_lost", False))
                    ):
                        completion_drain_attempted = True
                        consumer_completion_timeline = self.vulkan.submit_on(
                            "graphics",
                            lambda _command_buffer: None,
                            wait_semaphore=tuple(
                                semaphore
                                for semaphore in consumer_release_semaphores
                                if semaphore is not None
                            ),
                        )
                    if (
                        consumer_completion_timeline is not None
                        and isinstance(sampling_frame, VulkanStereoOutputFrame)
                    ):
                        sampling_frame.metadata[
                            "_vulkan_consumer_release_timeline"
                        ] = max(
                            int(
                                sampling_frame.metadata.get(
                                    "_vulkan_consumer_release_timeline", 0
                                )
                            ),
                            int(consumer_completion_timeline),
                        )
                except Exception:
                    pass
            if filament_queue_locked and filament_queue_lock is not None:
                filament_queue_lock.release()
                filament_queue_locked = False
            release_started = time.perf_counter()
            wait_before_release = os.environ.get(
                "D2S_OPENXR_WAIT_BEFORE_SWAPCHAIN_RELEASE", "1"
            ).strip().lower() not in {"0", "false", "off", "no"}
            completion_timeline = 0
            if wait_before_release and isinstance(composer_frame, VulkanStereoOutputFrame):
                metadata = composer_frame.metadata or {}
                completion_timeline = max(
                    int(metadata.get("_vulkan_projection_completion_timeline", 0)),
                    int(metadata.get("_vulkan_consumer_release_timeline", 0)),
                )
            wait_for_timeline = getattr(self.vulkan, "wait_for_timeline", None)
            if completion_timeline > 0 and callable(wait_for_timeline):
                wait_started = time.perf_counter()
                wait_for_timeline(completion_timeline)
                record_time(
                    "openxr_wait_before_swapchain_release",
                    wait_started,
                )
            self._wait_for_media_swapchain_release(output_frame, record_time)
            for eye, _image_index in waited_images:
                with getattr(self.vulkan, "_lock", nullcontext()):
                    xr.release_swapchain_image(eye.handle)
            record_time("openxr_projection_release_pair", release_started)
            if (
                isinstance(output_frame, VulkanStereoOutputFrame)
                and not render_succeeded
            ):
                self._abort_output_frame(output_frame)
            record_time("openxr_projection_total", projection_started)
            self._projection_busy.clear()
        return OpenXrCompositionBuilder(xr, self.reference_space).projection_layer(
            composition_views, self.swapchains
        )

    def _render_projection_array_eye_diagnostic(
        self, acquired_images: list[tuple[_EyeSwapchain, int]]
    ) -> None:
        if len(acquired_images) != 1 or acquired_images[0][0].array_size < 2:
            raise RuntimeError(
                "Projection array eye diagnostic requires one array_size=2 swapchain"
            )
        eye, image_index = acquired_images[0]
        target = eye.resources[image_index].image
        for array_layer, color in enumerate(
            ((1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0))
        ):
            self.vulkan.clear_color_image(
                target, color, base_array_layer=array_layer
            )
        if not getattr(self, "_projection_array_eye_diagnostic_logged", False):
            self._projection_array_eye_diagnostic_logged = True
            print(
                "[OpenXRViewer] Projection array eye diagnostic active: "
                "left=red layer=0 right=green layer=1",
                flush=True,
            )

    def _render_vulkan_multiview_eye_diagnostic(
        self, acquired_images: list[tuple[_EyeSwapchain, int]]
    ) -> None:
        if len(acquired_images) != 1 or acquired_images[0][0].array_size < 2:
            raise RuntimeError(
                "Vulkan multiview diagnostic requires one array_size=2 swapchain"
            )
        eye, image_index = acquired_images[0]
        if self._vulkan_multiview_diagnostic_pass is None:
            self._vulkan_multiview_diagnostic_pass = (
                VulkanMultiviewEyeDiagnosticPass(
                    self.vulkan, int(self.swapchain_format)
                )
            )
        timeline = self._vulkan_multiview_diagnostic_pass.submit(
            eye.resources[image_index]
        )
        self.vulkan.wait_for_timeline(timeline)
        if not getattr(self, "_vulkan_multiview_eye_diagnostic_logged", False):
            self._vulkan_multiview_eye_diagnostic_logged = True
            view_counts = self._vulkan_multiview_diagnostic_pass.read_view_counts()
            print(
                "[OpenXRViewer] Vulkan multiview eye diagnostic active: "
                "viewMask=0x3 vertex_gl_ViewIndex left=red right=green "
                f"fragment_counts={view_counts}",
                flush=True,
            )

    def _ensure_sbs_capture_slots(self, frame: VulkanStereoOutputFrame) -> bool:
        if self._sbs_capture_slots:
            return True
        if self.vulkan is None:
            return False
        options = self._sbs_capture_options
        if options is None:
            return False
        left = frame.left_eye
        right = frame.right_eye
        if not isinstance(left, VulkanImageResource) or not isinstance(
            right, VulkanImageResource
        ):
            return False
        source_width = int(left.width)
        source_height = int(left.height)
        if source_width <= 0 or source_height <= 0:
            return False
        target_width = min(source_width, int(options["eye_width"]))
        target_height = max(1, round(source_height * target_width / source_width))
        for slot_index in range(3):
            self._sbs_capture_slots.append(
                {
                    "left": VulkanHostImage(
                        self.vulkan,
                        target_width,
                        target_height,
                        format=int(left.format),
                        label=f"sbs-capture-left-{slot_index}",
                        readback=True,
                    ),
                    "right": VulkanHostImage(
                        self.vulkan,
                        target_width,
                        target_height,
                        format=int(right.format),
                        label=f"sbs-capture-right-{slot_index}",
                        readback=True,
                    ),
                    "timeline": 0,
                    "record": None,
                }
            )
        output_dir = Path(options["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            "[OpenXRViewer] SBS sequence capture armed: "
            f"delay={float(options['delay_seconds']):.1f}s "
            f"metadata_samples={int(options['sample_count'])} "
            f"images={min(int(options['image_count']), int(options['sample_count']))} "
            f"size={target_width * 2}x{target_height} dir={output_dir}",
            flush=True,
        )
        return True

    def _prune_sbs_capture_writes(self) -> None:
        pending: list[tuple[Future, dict[str, Any]]] = []
        for future, record in self._sbs_capture_write_futures:
            if not future.done():
                pending.append((future, record))
                continue
            try:
                future.result()
            except Exception as exc:
                record["status"] = "write_failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
            else:
                record["status"] = "saved"
        self._sbs_capture_write_futures = pending

    def _drain_sbs_capture_readbacks(self, *, force: bool = False) -> None:
        if not self._sbs_capture_slots or self.vulkan is None:
            return
        self._prune_sbs_capture_writes()
        completed = self.vulkan.completed_timeline_value()
        if force:
            completed = self.vulkan.last_submitted_timeline_value
        if completed is None:
            return
        executor = self._sbs_capture_executor
        for slot in self._sbs_capture_slots:
            timeline = int(slot.get("timeline", 0))
            record = slot.get("record")
            if timeline <= 0 or timeline > int(completed):
                continue
            if record is None:
                slot["timeline"] = 0
                continue
            try:
                left_host = slot["left"]
                right_host = slot["right"]
                left_rgb = _vulkan_rgba_to_rgb(
                    left_host.read_rgba(),
                    format_value=int(left_host.format),
                    vk=left_host.vk,
                    image_origin=str(record["image_origin"]),
                )
                right_rgb = _vulkan_rgba_to_rgb(
                    right_host.read_rgba(),
                    format_value=int(right_host.format),
                    vk=right_host.vk,
                    image_origin=str(record["image_origin"]),
                )
                if executor is None:
                    raise RuntimeError("SBS capture writer is unavailable")
                future = executor.submit(
                    _write_sbs_capture_png,
                    Path(record["path"]),
                    left_rgb,
                    right_rgb,
                )
                record["status"] = "writing"
                record["gpu_timeline"] = timeline
                self._sbs_capture_write_futures.append((future, record))
            except Exception as exc:
                record["status"] = "readback_failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                slot["timeline"] = 0
                slot["record"] = None

    def _write_sbs_capture_manifest(self) -> None:
        options = self._sbs_capture_options
        if options is None:
            return
        output_dir = Path(options["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "stage": "vulkan_stereo_eye_images_before_projection_composition",
            "contains_projection": False,
            "delay_seconds": float(options["delay_seconds"]),
            "requested_samples": int(options["sample_count"]),
            "observed_samples": int(self._sbs_capture_observed),
            "requested_images": min(
                int(options["image_count"]), int(options["sample_count"])
            ),
            "scheduled_images": int(self._sbs_capture_scheduled),
            "skipped_images": int(self._sbs_capture_skipped),
            "records": self._sbs_capture_records,
        }
        (output_dir / "sbs_capture_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _maybe_capture_sbs_sequence(
        self, frame: VulkanStereoOutputFrame | None
    ) -> None:
        options = self._sbs_capture_options
        if options is None or self._sbs_capture_finished:
            return
        self._drain_sbs_capture_readbacks()
        if (
            self._sbs_capture_observed >= int(options["sample_count"])
            and not self._sbs_capture_write_futures
            and not any(int(slot.get("timeline", 0)) for slot in self._sbs_capture_slots)
        ):
            self._close_sbs_sequence_capture()
            return
        if frame is None:
            return
        if bool(frame.metadata.get("_vulkan_release_attempted")):
            return
        frame_id = int(frame.frame_id)
        if self._sbs_capture_seen_frame_id == frame_id:
            return
        self._sbs_capture_seen_frame_id = frame_id
        now = time.perf_counter()
        if self._sbs_capture_origin is None:
            self._sbs_capture_origin = now
            return
        if now - self._sbs_capture_origin < float(options["delay_seconds"]):
            return
        if self._sbs_capture_observed >= int(options["sample_count"]):
            return
        sample_index = int(self._sbs_capture_observed)
        self._sbs_capture_observed += 1
        record = {
            "sample_index": sample_index,
            "frame_id": frame_id,
            "source_timestamp": float(frame.timestamp),
            "capture_monotonic": now,
            "image_origin": str(frame.image_origin),
            "status": "metadata_only",
        }
        self._sbs_capture_records.append(record)
        sample_count = int(options["sample_count"])
        image_count = min(int(options["image_count"]), sample_count)
        if image_count <= 1:
            image_indices = {0}
        else:
            image_indices = {
                round(index * (sample_count - 1) / (image_count - 1))
                for index in range(image_count)
            }
        if sample_index not in image_indices:
            return
        if not self._ensure_sbs_capture_slots(frame):
            record["status"] = "capture_unavailable"
            self._sbs_capture_skipped += 1
            return
        self._prune_sbs_capture_writes()
        if len(self._sbs_capture_write_futures) >= 6:
            record["status"] = "capture_skipped_writer_busy"
            self._sbs_capture_skipped += 1
            return
        slot = next(
            (item for item in self._sbs_capture_slots if not item["timeline"]),
            None,
        )
        if slot is None:
            record["status"] = "capture_skipped_gpu_busy"
            self._sbs_capture_skipped += 1
            return
        output_path = Path(options["output_dir"]) / f"sbs_sample_{sample_index:04d}.png"
        record["path"] = str(output_path)
        record["file"] = output_path.name
        record["status"] = "gpu_pending"
        wait_timeline = max(
            int(frame.ready_timeline or 0),
            int(frame.metadata.get("_vulkan_consumer_release_timeline", 0)),
        )
        submitted_timeline = 0
        try:
            left_timeline = self.vulkan.copy_image(
                frame.left_eye,
                slot["left"].resource,
                wait_for_timeline=(wait_timeline or None),
                resize=True,
                filter_mode=self.vulkan.vk.VK_FILTER_LINEAR,
                destination_host_readable=True,
            )
            submitted_timeline = int(left_timeline)
            right_timeline = self.vulkan.copy_image(
                frame.right_eye,
                slot["right"].resource,
                wait_for_timeline=left_timeline,
                resize=True,
                filter_mode=self.vulkan.vk.VK_FILTER_LINEAR,
                destination_host_readable=True,
            )
            submitted_timeline = int(right_timeline)
        except Exception as exc:
            record["status"] = "submit_failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            self._sbs_capture_skipped += 1
            if submitted_timeline > 0:
                slot["timeline"] = submitted_timeline
                slot["record"] = None
                frame.metadata["_vulkan_consumer_release_timeline"] = max(
                    int(
                        frame.metadata.get(
                            "_vulkan_consumer_release_timeline", 0
                        )
                    ),
                    submitted_timeline,
                )
            return
        slot["timeline"] = int(right_timeline)
        slot["record"] = record
        self._sbs_capture_scheduled += 1
        frame.metadata["_vulkan_consumer_release_timeline"] = max(
            int(frame.metadata.get("_vulkan_consumer_release_timeline", 0)),
            int(right_timeline),
        )
        if self._sbs_capture_observed >= int(options["sample_count"]):
            print(
                "[OpenXRViewer] SBS pacing metadata collection complete; "
                "finishing sparse asynchronous image writes",
                flush=True,
            )

    def _close_sbs_sequence_capture(self) -> None:
        if self._sbs_capture_options is None or self._sbs_capture_finished:
            return
        self._drain_sbs_capture_readbacks(force=True)
        executor = self._sbs_capture_executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        self._sbs_capture_executor = None
        self._prune_sbs_capture_writes()
        self._write_sbs_capture_manifest()
        for slot in self._sbs_capture_slots:
            for key in ("left", "right"):
                try:
                    slot[key].close()
                except Exception:
                    pass
        self._sbs_capture_slots.clear()
        self._sbs_capture_finished = True
        print(
            "[OpenXRViewer] SBS sequence capture saved: "
            f"{self._sbs_capture_options['output_dir']}",
            flush=True,
        )

    @staticmethod
    def _save_visual_regression_host_image(
        host_image: VulkanHostImage,
        output_path: Path,
    ) -> None:
        """Save raw Vulkan pixels as an RGB diagnostic without changing them."""
        from PIL import Image

        pixels = host_image.read_rgba()
        vk = host_image.vk
        if int(host_image.format) in {
            int(vk.VK_FORMAT_B8G8R8A8_UNORM),
            int(vk.VK_FORMAT_B8G8R8A8_SRGB),
        }:
            pixels = pixels[..., [2, 1, 0, 3]]
        Image.fromarray(pixels[..., :3].copy(), mode="RGB").save(output_path)

    def _maybe_capture_visual_regression_frame(
        self,
        output_frame: VulkanStereoOutputFrame,
        *,
        eye_index: int,
        source_resource: VulkanImageResource | None,
        projection_resource: VulkanImageResource | None,
        projection_array_layer: int = 0,
        source_layout: int,
        source_access_mask: int,
        source_stage_mask: int,
    ) -> None:
        """Capture input/output/projection stages once from the live XR frame."""
        if self._visual_regression_capture_failed:
            return
        metadata = output_frame.metadata or {}
        output_dir_text = str(metadata.get("visual_regression_dir", "")).strip()
        if not output_dir_text:
            # Runtime visual regression is opt-in. Without producer metadata
            # there is no explicit capture request, so do not read back or
            # write projection images during normal rendering.
            return
        if not output_dir_text or self.vulkan is None:
            return
        eye = int(eye_index)
        if eye in self._visual_regression_capture_eyes:
            return
        if source_resource is None or projection_resource is None:
            self._visual_regression_capture_failed = True
            print(
                "[OpenXRViewer] visual regression capture skipped: "
                "production source or projection resource is unavailable",
                flush=True,
            )
            return
        try:
            from stereo_runtime.stage_visual_regression import _write_contact_sheet

            output_dir = Path(output_dir_text)
            output_dir.mkdir(parents=True, exist_ok=True)
            source_host_image = self._visual_regression_source_host_images.get(eye)
            if source_host_image is None:
                source_host_image = VulkanHostImage(
                    self.vulkan,
                    int(source_resource.width),
                    int(source_resource.height),
                    format=int(source_resource.format),
                    label=f"visual-regression-live-source-eye-{eye}",
                    readback=True,
                )
                self._visual_regression_source_host_images[eye] = source_host_image
            projection_host_image = self._visual_regression_projection_host_images.get(eye)
            if projection_host_image is None:
                projection_host_image = VulkanHostImage(
                    self.vulkan,
                    int(projection_resource.width),
                    int(projection_resource.height),
                    format=int(projection_resource.format),
                    label=f"visual-regression-live-projection-eye-{eye}",
                    readback=True,
                )
                self._visual_regression_projection_host_images[eye] = projection_host_image

            # Native Filament owns the projection render pass and the
            # producer may have registered the output state through a
            # different path. Normalize only the Python-side tracker for this
            # diagnostic copy; this does not submit a Vulkan barrier.
            vk = self.vulkan.vk
            self.vulkan.register_image_state(
                source_resource.image,
                ImageState(
                    layout=int(source_layout),
                    access_mask=int(source_access_mask),
                    stage_mask=int(source_stage_mask),
                    queue_family_index=self.vulkan.queue_family_index,
                ),
            )
            self.vulkan.register_image_state(
                projection_resource.image,
                ImageState(
                    layout=int(vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                    access_mask=int(vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                    stage_mask=int(vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                    queue_family_index=self.vulkan.queue_family_index,
                )
            )

            source_timeline = self.vulkan.copy_image(
                source_resource,
                source_host_image.resource,
                destination_host_readable=True,
            )
            self.vulkan.wait_for_timeline(source_timeline)
            self._save_visual_regression_host_image(
                source_host_image,
                output_dir / f"03_vulkan_output_{'left' if eye == 0 else 'right'}_eye.png",
            )

            try:
                projection_timeline = self.vulkan.copy_image(
                    projection_resource,
                    projection_host_image.resource,
                    source_array_layer=projection_array_layer,
                    destination_host_readable=True,
                )
            except VulkanCapabilityError as first_exc:
                # Some OpenXR runtimes leave the Python-side swapchain state
                # stale after Filament's native render pass. Reassert the
                # known completed color-attachment state and retry once.
                self.vulkan.register_image_state(
                    projection_resource.image,
                    ImageState(
                        layout=int(vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                        access_mask=int(vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                        stage_mask=int(vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                        queue_family_index=self.vulkan.queue_family_index,
                    ),
                )
                try:
                    projection_timeline = self.vulkan.copy_image(
                        projection_resource,
                        projection_host_image.resource,
                        source_array_layer=projection_array_layer,
                        destination_host_readable=True,
                    )
                except Exception as retry_exc:
                    raise VulkanCapabilityError(
                        "projection image diagnostic copy failed after state retry: "
                        f"first={type(first_exc).__name__}: {first_exc}; "
                        f"retry={type(retry_exc).__name__}: {retry_exc}"
                    ) from retry_exc
            self.vulkan.wait_for_timeline(projection_timeline)
            self._save_visual_regression_host_image(
                projection_host_image,
                output_dir / f"06_openxr_projection_{'left' if eye == 0 else 'right'}_eye.png",
            )
            self._visual_regression_capture_eyes.add(eye)
            if len(self._visual_regression_capture_eyes) >= 2:
                manifest = {
                    "frame_id": int(output_frame.frame_id),
                    "source_stage": "vulkan_output_image",
                    "projection_stage": "openxr_projection_swapchain",
                    "readback": "temporary_host_image",
                    "color_space": str(output_frame.color_space),
                    "image_origin": str(output_frame.image_origin),
                    "vulkan_projection_quality_chain_requested": bool(
                        self._vulkan_projection_quality_chain_requested
                    ),
                    "vulkan_projection_quality_chain_active": bool(
                        self._vulkan_projection_quality_chain_requested
                        and self._rocm_projection_quality_chain_enabled
                    ),
                    "source_size": [int(source_resource.width), int(source_resource.height)],
                    "projection_size": [int(projection_resource.width), int(projection_resource.height)],
                }
                (output_dir / "visual_regression_runtime_manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                _write_contact_sheet(output_dir)
                print(
                    f"[OpenXRViewer] automatic visual regression capture saved: {output_dir}",
                    flush=True,
                )
        except Exception as exc:
            self._visual_regression_capture_failed = True
            print(
                "[OpenXRViewer] automatic visual regression capture failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("OpenXrVulkanPresenter is not initialized")

    def _ensure_quad_swapchains(
        self,
        width: int,
        height: int,
        *,
        format_hint: int | None = None,
    ) -> None:
        if self._quad_swapchain_extent == (width, height) and len(self._quad_swapchains) == 2:
            return
        if self.xr is None or self.session is None or self.vulkan is None:
            return
        self._destroy_quad_swapchains()
        vk = self.vulkan.vk
        formats = list(self.xr.enumerate_swapchain_formats(self.session))
        # The runtime output contract is display-referred sRGB. Match the
        # validated legacy Quad Layer path and prefer an sRGB target.
        supported_formats = {int(value) for value in formats}
        quad_format = (
            int(format_hint)
            if format_hint is not None and int(format_hint) in supported_formats
            else _select_swapchain_format(vk, formats, "srgb")
        )
        for eye_index in (0, 1):
            handle = self.xr.create_swapchain(
                self.session,
                self.xr.SwapchainCreateInfo(
                    # SAMPLED_BIT required for compositor-sampled quad layers
                    # (VDXR/AMD rejects the swapchain without it).
                    usage_flags=(self.xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
                                 | self.xr.SwapchainUsageFlags.SAMPLED_BIT
                                 | self.xr.SwapchainUsageFlags.TRANSFER_DST_BIT),
                    format=quad_format, sample_count=1, width=width, height=height,
                    face_count=1, array_size=1, mip_count=1,
                ),
            )
            images = list(self.xr.enumerate_swapchain_images(
                handle, self.xr.SwapchainImageVulkan2KHR
            ))
            self._quad_swapchains.append(_EyeSwapchain(
                handle, images, width, height,
                self._register_swapchain_images(images, width, height, quad_format),
                array_size=1,
            ))
        self._quad_swapchain_format = int(quad_format)
        self._quad_swapchain_extent = (width, height)
        print(
            f"[OpenXRViewer] Quad layer swapchains created: "
            f"format={_vulkan_format_name(vk, quad_format)} extent={width}x{height} "
            "count=2 array_size=1 per-eye",
            flush=True,
        )

    def _ensure_glow_quad_swapchains(self, width: int, height: int) -> None:
        if (
            self._glow_quad_swapchain_extent == (width, height)
            and len(self._glow_quad_swapchains) == 2
        ):
            return
        if self.xr is None or self.session is None or self.vulkan is None:
            return
        self._destroy_glow_quad_swapchains()
        vk = self.vulkan.vk
        formats = list(self.xr.enumerate_swapchain_formats(self.session))
        glow_format = _select_swapchain_format(vk, formats, "srgb")
        for _eye_index in (0, 1):
            handle = self.xr.create_swapchain(
                self.session,
                self.xr.SwapchainCreateInfo(
                    usage_flags=(
                        self.xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
                        | self.xr.SwapchainUsageFlags.SAMPLED_BIT
                        | self.xr.SwapchainUsageFlags.TRANSFER_DST_BIT
                    ),
                    format=glow_format,
                    sample_count=1,
                    width=width,
                    height=height,
                    face_count=1,
                    array_size=1,
                    mip_count=1,
                ),
            )
            images = list(
                self.xr.enumerate_swapchain_images(
                    handle, self.xr.SwapchainImageVulkan2KHR
                )
            )
            self._glow_quad_swapchains.append(
                _EyeSwapchain(
                    handle,
                    images,
                    width,
                    height,
                    self._register_swapchain_images(
                        images, width, height, glow_format
                    ),
                    array_size=1,
                )
            )
        self._glow_quad_swapchain_format = int(glow_format)
        self._glow_quad_swapchain_extent = (width, height)
        print(
            "[OpenXRViewer] Glow Quad layer swapchains created: "
            f"format={_vulkan_format_name(vk, glow_format)} "
            f"extent={width}x{height} count=2 array_size=1 per-eye",
            flush=True,
        )

    def _destroy_glow_quad_swapchains(self) -> None:
        self._quad_glow_active = False
        if self.xr is None:
            self._glow_quad_swapchains.clear()
            self._glow_quad_swapchain_format = None
            self._glow_quad_swapchain_extent = None
            return
        for eye in reversed(self._glow_quad_swapchains):
            for resource in reversed(eye.resources):
                try:
                    if self.vulkan is not None:
                        self.vulkan.unregister_external_image(resource)
                except Exception:
                    pass
            try:
                self.xr.destroy_swapchain(eye.handle)
            except Exception:
                pass
        self._glow_quad_swapchains.clear()
        self._glow_quad_swapchain_format = None
        self._glow_quad_swapchain_extent = None

    def _destroy_quad_swapchains(self) -> None:
        self._screen_quad_texture_extent = None
        self._screen_quad_sampling_mode = "full_source"
        self._last_screen_quad_layers = []
        self._screen_quad_reprojection_frame_id = None
        self._screen_quad_reprojection_active = False
        self._quad_glow_active = False
        self._destroy_glow_quad_swapchains()
        if self.xr is None:
            self._quad_swapchains.clear()
            return
        for eye in reversed(self._quad_swapchains):
            for resource in reversed(eye.resources):
                try:
                    if self.vulkan is not None:
                        self.vulkan.unregister_external_image(resource)
                except Exception:
                    pass
            try:
                self.xr.destroy_swapchain(eye.handle)
            except Exception:
                pass
        self._quad_swapchains.clear()
        self._quad_swapchain_format = None
        self._quad_swapchain_extent = None

    def _destroy_tool_quad_layers(self) -> None:
        for entry in self._overlay_quad_entries.values():
            try:
                staging = entry.get("staging")
                if staging is not None:
                    staging.close()
            except Exception:
                pass
            for resource in reversed(entry.get("resources", ())):
                try:
                    if self.vulkan is not None:
                        self.vulkan.unregister_external_image(resource)
                except Exception:
                    pass
            try:
                if self.xr is not None:
                    self.xr.destroy_swapchain(entry["swapchain"])
            except Exception:
                pass
        self._overlay_quad_entries.clear()
        self._tool_quad_texture_cache.clear()
        self._tool_quad_texture_keys.clear()
        self._tool_overlay_xr_fps = 0.0
        self._tool_overlay_pending_xr_fps = 0.0
        self._tool_overlay_sbs_fps = 0.0
        self._tool_overlay_capture_fps = 0.0
        self._tool_overlay_latency_ms = 0.0
        self._tool_overlay_depth_strength = 0.0
        self._tool_overlay_depth_strength_pending = None
        self._depth_osd_message = None
        self._tool_overlay_vr_res = (0, 0)
        self._tool_overlay_sbs_res = (0, 0)
        self._tool_overlay_pending_latency_ms = 0.0
        self._tool_overlay_xr_window_started = 0.0
        self._tool_overlay_xr_window_frames = 0
        self._tool_overlay_xr_frame_ts.clear()
        self._tool_overlay_sbs_window_started = 0.0
        self._tool_overlay_sbs_window_frames = 0
        self._tool_overlay_last_output_id = None
        self._tool_overlay_screen_frame_ts.clear()

    def _update_tool_overlay_metrics(
        self, output_frame: VulkanStereoOutputFrame | None
    ) -> None:
        """Update low-rate overlay metrics without touching GPU resources."""
        now = float(self._frame_now or time.perf_counter())
        if output_frame is not None:
            depth_value = (getattr(output_frame, "metadata", None) or {}).get(
                "depth_strength"
            )
            try:
                depth_value = float(depth_value)
            except (TypeError, ValueError):
                depth_value = None
            if depth_value is not None and math.isfinite(depth_value):
                depth_value = max(0.0, depth_value)
                pending = self._tool_overlay_depth_strength_pending
                if pending is not None:
                    if abs(depth_value - pending) <= 1e-3:
                        self._tool_overlay_depth_strength_pending = None
                    else:
                        # Do not let an older in-flight output frame overwrite
                        # the value just accepted by the controller callback.
                        depth_value = None
                if depth_value is not None:
                    self._tool_overlay_depth_strength = depth_value
        if self._tool_overlay_xr_window_started <= 0.0:
            self._tool_overlay_xr_window_started = now
        self._tool_overlay_xr_window_frames += 1
        xr_elapsed = now - self._tool_overlay_xr_window_started
        if xr_elapsed >= _TOOL_OVERLAY_UPDATE_INTERVAL:
            if self._tool_overlay_pending_xr_fps > 0.0:
                self._tool_overlay_xr_fps = self._tool_overlay_pending_xr_fps
            else:
                self._tool_overlay_xr_fps = (
                    self._tool_overlay_xr_window_frames / xr_elapsed
                )
            # Keep all displayed performance values on the same low-rate
            # snapshot. Rebuilding the PIL texture from per-frame latency
            # defeats the legacy overlay cache and stalls the presenter.
            self._tool_overlay_latency_ms = self._tool_overlay_pending_latency_ms
            capture_fps = 0.0
            if self._on_capture_fps is not None:
                try:
                    capture_fps = float(self._on_capture_fps())
                except (TypeError, ValueError):
                    capture_fps = 0.0
                self._tool_overlay_capture_fps = (
                    capture_fps if math.isfinite(capture_fps) and capture_fps > 0.0
                    else 0.0
                )
            source_refresh_hz = 0.0
            if self._source_refresh_hz_provider is not None:
                try:
                    source_refresh_hz = float(self._source_refresh_hz_provider())
                except Exception:
                    source_refresh_hz = 0.0
            if (
                (not math.isfinite(source_refresh_hz) or source_refresh_hz <= 0.0)
                and self._media_source_period_s > 0.0
            ):
                source_refresh_hz = 1.0 / self._media_source_period_s
            if not math.isfinite(source_refresh_hz) or source_refresh_hz <= 0.0:
                source_refresh_hz = capture_fps
            self._request_display_refresh_rate_for_source(source_refresh_hz)
            self._tool_overlay_xr_window_started = now
            self._tool_overlay_xr_window_frames = 0

        if self._tool_overlay_sbs_window_started <= 0.0:
            self._tool_overlay_sbs_window_started = now
        if output_frame is not None:
            frame_id = int(output_frame.frame_id)
            if frame_id != self._tool_overlay_last_output_id:
                self._tool_overlay_last_output_id = frame_id
                self._tool_overlay_sbs_window_frames += 1
                if _SCREEN_INTERVAL_TRACE and self._tool_overlay_screen_frame_ts:
                    interval_ms = (
                        now - self._tool_overlay_screen_frame_ts[-1]
                    ) * 1000.0
                    source_index = (output_frame.metadata or {}).get(
                        "source_frame_index", "-"
                    )
                    print(
                        "[OpenXRViewer] Media screen interval "
                        f"{interval_ms:.3f}ms source_index={source_index}",
                        flush=True,
                    )
                self._tool_overlay_screen_frame_ts.append(now)
                timestamp = float(output_frame.timestamp)
                # _frame_now precedes controller/view preparation. Measure
                # frame age at this boundary, after output conversion and
                # before projection, while retaining the low-rate snapshot.
                latency_ms = (time.perf_counter() - timestamp) * 1000.0
                if 0.0 <= latency_ms <= 10000.0:
                    self._tool_overlay_pending_latency_ms = latency_ms
                    if self._on_breakdown_add_time is not None:
                        self._on_breakdown_add_time(
                            "openxr_source_latency", latency_ms / 1000.0
                        )
        sbs_elapsed = now - self._tool_overlay_sbs_window_started
        if sbs_elapsed >= _TOOL_OVERLAY_UPDATE_INTERVAL:
            self._tool_overlay_sbs_fps = (
                self._tool_overlay_sbs_window_frames / sbs_elapsed
            )
            intervals = [
                (right - left) * 1000.0
                for left, right in zip(
                    self._tool_overlay_screen_frame_ts,
                    list(self._tool_overlay_screen_frame_ts)[1:],
                )
                if 0.0 < right - left < 1.0
            ]
            if intervals and self._on_breakdown_set_latest is not None:
                ordered = sorted(intervals)
                p50 = ordered[int((len(ordered) - 1) * 0.50)]
                p95 = ordered[int((len(ordered) - 1) * 0.95)]
                self._on_breakdown_set_latest(
                    "openxr_screen_new_interval_p50_ms", p50
                )
                self._on_breakdown_set_latest(
                    "openxr_screen_new_interval_min_ms", ordered[0]
                )
                self._on_breakdown_set_latest(
                    "openxr_screen_new_interval_p95_ms", p95
                )
                self._on_breakdown_set_latest(
                    "openxr_screen_new_interval_max_ms", ordered[-1]
                )
            self._tool_overlay_screen_frame_ts.clear()
            if self._on_sbs_fps is not None:
                capture_target = int(
                    self._on_sbs_fps(self._tool_overlay_sbs_fps)
                )
                if capture_target != self._adaptive_capture_target_fps:
                    self._adaptive_capture_target_fps = capture_target
                    print(
                        "[OpenXRViewer] Adaptive capture target: "
                        f"{capture_target} FPS (SBS={self._tool_overlay_sbs_fps:.1f})",
                        flush=True,
                    )
                if self._on_breakdown_set_latest is not None:
                    self._on_breakdown_set_latest(
                        "adaptive_capture_target_fps", capture_target
                    )
            self._tool_overlay_sbs_window_started = now
            self._tool_overlay_sbs_window_frames = 0

    def _record_xr_presented_frame(self) -> None:
        timestamp = time.perf_counter()
        if self._on_breakdown_inc is not None:
            self._on_breakdown_inc("openxr_presented_frame", 1)
        self._tool_overlay_xr_frame_ts.append(timestamp)
        count = len(self._tool_overlay_xr_frame_ts)
        if count < 2:
            return
        span = timestamp - self._tool_overlay_xr_frame_ts[0]
        if span > 0.0:
            self._tool_overlay_pending_xr_fps = (count - 1) / span

    def _overlay_resolution_sizes(
        self, output_frame: VulkanStereoOutputFrame | None
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return live XR eye and source-screen sizes for the FPS panel.

        ``left_eye`` is the runtime's presentation texture.  OpenXR may
        resize that texture for headset-quality sampling, so it is not the
        source monitor resolution shown to the user.  The pipeline preserves
        the captured monitor size in ``capture_size``; prefer it for the
        overlay's ``Screen`` value and keep the rendered-size fallback for
        frames created by older producers or diagnostics.
        """
        vr_res = tuple(self._tool_overlay_vr_res)
        if self.swapchains:
            eye = self.swapchains[0]
            candidate = (int(getattr(eye, "width", 0)), int(getattr(eye, "height", 0)))
            if candidate[0] > 0 and candidate[1] > 0:
                vr_res = candidate
                self._tool_overlay_vr_res = candidate

        sbs_res = tuple(self._tool_overlay_sbs_res)
        if output_frame is not None:
            metadata = dict(output_frame.metadata or {})
            def metadata_size(value: Any) -> tuple[int, int] | None:
                if isinstance(value, (list, tuple)) and len(value) >= 2:
                    try:
                        candidate_size = (int(value[0]), int(value[1]))
                    except (TypeError, ValueError):
                        return None
                elif isinstance(value, str):
                    parts = value.lower().replace(" ", "").split("x", 1)
                    if len(parts) != 2:
                        return None
                    try:
                        candidate_size = (int(parts[0]), int(parts[1]))
                    except ValueError:
                        return None
                else:
                    return None
                return candidate_size if all(value > 0 for value in candidate_size) else None

            # ``capture_size`` is the physical input monitor size.  It is
            # intentionally authoritative for the user-facing Screen value;
            # ``render_size`` can be a quality-stage target rather than the
            # source resolution.
            candidate_size = metadata_size(metadata.get("capture_size"))
            if candidate_size is None:
                candidate_size = metadata_size(
                    metadata.get("render_size", metadata.get("source_render_size"))
                )
            if candidate_size is not None:
                sbs_res = candidate_size
                self._tool_overlay_sbs_res = candidate_size
            if sbs_res == (0, 0):
                eye = getattr(output_frame, "left_eye", None)
                candidate_size = (
                    int(getattr(eye, "width", 0)),
                    int(getattr(eye, "height", 0)),
                )
                if candidate_size[0] > 0 and candidate_size[1] > 0:
                    sbs_res = candidate_size
                    self._tool_overlay_sbs_res = candidate_size
        return vr_res, sbs_res

    def _render_quad_layers(self, output_frame: VulkanStereoOutputFrame | None) -> list[Any]:
        # The stereo screen is submitted as two eye-specific Quad layers. Keep
        # those ahead of the tool quads so menus and OSDs remain on top.
        screen_layers = (
            list(self._last_screen_quad_layers)
            if self._screen_quad_reprojection_active and self._last_screen_quad_layers
            else []
        )
        # A panel/guide render error must not take down the XR session or hide
        # the screen, so tool quads are isolated from the screen layers.
        self._foreground_quad_count = 0
        try:
            tool_layers = self._render_tool_quad_layers(output_frame)
        except Exception:
            import traceback

            print(
                "[OpenXRViewer] quad layer render error; skipping overlays:\n"
                + traceback.format_exc().rstrip(),
                flush=True,
            )
            tool_layers = []
        return screen_layers + tool_layers

    def _order_quad_and_controller_layers(self, *controllers) -> list[Any]:
        """Composite adjustment UI after the screen, lighting and controller projections."""
        split = len(self._last_quad_layers) - self._foreground_quad_count
        return [
            *self._last_quad_layers[:split],
            *(layer for layer in controllers if layer is not None),
            *self._last_quad_layers[split:],
        ]

    def _tool_quads_disabled(self) -> bool:
        """Return whether optional OpenXR tool quads must stay out of VDXR."""
        if _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS"):
            return True
        if self._rocm_backend and _env_flag("D2S_ROCM_ENABLE_OPENXR_OVERLAYS"):
            return False
        return bool(getattr(self, "_rocm_openxr_runtime_active", False))

    def _filter_tool_quad_specs_for_runtime(self, specs: list[tuple]) -> list[tuple]:
        """Keep the permitted overlays in the default ROCm VDXR path."""
        if not self._tool_quads_disabled():
            return specs
        if _env_flag("D2S_OPENXR_DISABLE_TOOL_QUADS"):
            return []
        if getattr(self, "_rocm_openxr_runtime_active", False):
            allowed = {"controller_proxy_callout", "hand_help", "screen_crop_handles"}
            if not self._settings_menu.visible:
                allowed.update(
                    key for key, hit in zip(_WINDOW_CURSOR_QUAD_KEYS, self._window_cursor_hits) if hit is not None
                )
            return [spec for spec in specs if spec[0] in allowed]
        return []

    def _controller_overlay_requires_projection_screen(self) -> bool:
        """Keep visible world overlays in the same depth-tested screen pass.

        A Quad screen is a separate OpenXR composition layer. If it is submitted
        after the Projection layer, it hides the Filament controller model while
        the laser/cursor tool quads still render above it. When a controller,
        laser or guide is actually visible, draw the screen and those world-space
        effects into one Projection target instead. Idle media playback keeps the
        faster Quad path.
        """
        if self._controller_input_disabled or self._vulkan_controller_proxy_enabled:
            return False
        bridge = self.filament_bridge
        if bridge is None or not bool(
            getattr(bridge, "controller_overlay_abi_available", False)
        ):
            return False
        now = float(self._frame_now or 0.0)
        for hand, grip_matrix in enumerate((self._grip_mat_l, self._grip_mat_r)):
            if grip_matrix is None:
                continue
            last_move = (
                self._laser_last_move_l if hand == 0 else self._laser_last_move_r
            )
            if self._physical_input_override or (
                now - float(last_move) <= self._LASER_HIDE_AFTER
            ):
                return True
        guide_state = self._controller_guide_diagnostics.get(
            "native" if self._controller_guide_quad_fallback else "submit"
        )
        if self._controller_guide_quad_fallback and guide_state is None:
            return False
        return str(guide_state or "").strip().lower() not in {
            "hidden",
            "disabled",
            "unavailable",
        }

    def _can_use_screen_quad_reprojection(
        self, frame: VulkanStereoOutputFrame | None
    ) -> bool:
        if (
            not isinstance(frame, VulkanStereoOutputFrame)
            or not self._screen_quad_reprojection_requested
            or self._screen_quad_reprojection_unavailable
            or self._filament_screen is None
            or self.vulkan is None
            or self.xr is None
            or self.session is None
        ):
            return False
        metadata = frame.metadata or {}
        if not callable(metadata.get("_vulkan_source_prepare_for_sampling")):
            return False
        return all(
            int(getattr(source, "width", 0)) > 0
            and int(getattr(source, "height", 0)) > 0
            and getattr(source, "image", None) is not None
            for source in (frame.left_eye, frame.right_eye)
        )

    def _can_skip_projection_layer_for_quad(self) -> bool:
        """Return whether the Quad layers are the complete visible XR scene.

        A flat dark-room screen with no tracked controllers has no Projection
        content. Keeping an empty per-eye Projection swapchain alive in that
        case serializes ``xrReleaseSwapchainImage`` behind the display
        compositor and dominates the presenter frame time. Glow is carried by
        the dedicated Quad Glow layer in this path; any controller, panorama,
        GLB, passthrough, curved screen or unsupported Glow request keeps the
        existing Projection path.
        """
        if not (
            self._screen_quad_reprojection_requested
            and self._screen_quad_reprojection_active
            and self._last_screen_quad_layers
        ):
            return False
        if (
            self._screen_curved
            or self._passthrough_backdrop
            or self.config.filament_glb_path
            or self.config.filament_panorama_path
            or self._multiview_active
            or self._vulkan_controller_proxy_enabled
            or self._single_sbs_projection_active
            or self._filament_projection_only
        ):
            return False
        # A tracked grip matrix does not mean the controller model is visible;
        # Filament hides it after the controller idle timeout. The authoritative
        # signal is the overlay-empty flag, which accounts for both controller
        # visibility and the native guide state.
        if not bool(getattr(self, "_filament_controller_overlay_empty", False)):
            return False
        mode = self._normalize_filament_glow_mode(self._filament_glow_mode)
        if mode != "off" and not self._quad_glow_active:
            return False
        return True

    def _report_screen_quad_reprojection_status(self, *status: Any) -> None:
        current = tuple(status)
        if current == self._last_screen_quad_reprojection_status:
            return
        self._last_screen_quad_reprojection_status = current
        print(
            "[OpenXRViewer] Screen Quad Reprojection "
            + " ".join(str(value) for value in current),
            flush=True,
        )

    def _clear_projection_targets(
        self, acquired_images: list[tuple[_EyeSwapchain, int]],
        *, clear_color: tuple[float, float, float, float] | None = None,
    ) -> None:
        for eye_index, (eye, image_index) in enumerate(acquired_images):
            array_layers = range(eye.array_size) if len(acquired_images) == 1 else (0,)
            for array_layer in array_layers:
                self.vulkan.clear_color_image(
                    eye.resources[image_index].image,
                    self.config.clear_color if clear_color is None else clear_color,
                    base_array_layer=array_layer,
                )

    def _render_screen_quad_glow(
        self,
        frame: VulkanStereoOutputFrame,
        views: list[Any],
        width: int,
        height: int,
    ) -> list[Any]:
        """Render Glow into a separate transparent Quad layer.

        This diagnostic path is opt-in. Normal playback draws the effect in
        the Projection layer with the original per-eye geometry.
        """
        self._quad_glow_active = False
        if self._screen_curved or len(views) < 2 or self.vulkan is None:
            return []
        glow_source = (frame.metadata or {}).get("glow_vulkan_image")
        glow_state = self._projection_glow_state()
        if glow_source is None or glow_state is None:
            return []
        try:
            self._ensure_glow_quad_swapchains(width, height)
            if len(self._glow_quad_swapchains) != 2:
                return []
            params = np.frombuffer(glow_state[1], dtype="<f4")
            if params.size < 10:
                return []
            glow_world_width = float(params[8])
            glow_world_height = float(params[9])
            if not math.isfinite(glow_world_width) or not math.isfinite(glow_world_height):
                return []
            screen = self._effective_filament_screen()
            if screen is None:
                return []
            position, _screen_width, _screen_height, rotation = screen
            draws = []
            with _acquired_swapchain_image(
                self.xr, self._glow_quad_swapchains[0]
            ) as left_index:
                with _acquired_swapchain_image(
                    self.xr, self._glow_quad_swapchains[1]
                ) as right_index:
                    for eye_index, image_index in enumerate(
                        (left_index, right_index)
                    ):
                        target = (
                            self._glow_quad_swapchains[eye_index]
                            .resources[image_index]
                        )
                        source = frame.left_eye if eye_index == 0 else frame.right_eye
                        sampling = self._projection_screen_sampling_constants(
                            source, target, use_lanczos=False
                        )
                        push_constants = self._projection_screen_push_constants(
                            views[eye_index], sampling
                        )
                        draws.append(
                            {
                                "source": glow_source,
                                "glow_source": glow_source,
                                "target": target,
                                "array_layer": 0,
                                "target_rect": (0, 0, width, height),
                                "eye_index": eye_index,
                                "frame_slot": int(self.frame_count) % 3,
                                "glow_push_constants": push_constants,
                                "push_constants": push_constants,
                                "glow_params": glow_state[1],
                                "glow_mode": glow_state[0],
                                "glow_curved": False,
                                "clear_color": (0.0, 0.0, 0.0, 0.0),
                                "wait_semaphore": None,
                            }
                        )
                    timeline = self._vulkan_projection_screen_pass.submit_stereo_glow(
                        draws,
                        wait_for_timeline=0,
                        clear_target=True,
                    )
            if int(timeline) <= 0:
                return []
            for eye, image_index in zip(
                self._glow_quad_swapchains, (left_index, right_index), strict=False
            ):
                self.vulkan.register_image_state(
                    eye.resources[image_index].image,
                    ImageState(
                        layout=self.vulkan.vk.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        access_mask=self.vulkan.vk.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        stage_mask=self.vulkan.vk.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        queue_family_index=self.vulkan.queue_family_index,
                    ),
                )
            builder = OpenXrCompositionBuilder(self.xr, self.reference_space)
            layers = [
                builder.quad_layer(
                    self._glow_quad_swapchains[eye_index],
                    position,
                    glow_world_width,
                    glow_world_height,
                    rotation,
                    eye_index,
                    layer_flags=(
                        self.xr.CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT
                    ),
                )
                for eye_index in (0, 1)
            ]
            self._quad_glow_active = True
            if not getattr(self, "_quad_glow_logged", False):
                self._quad_glow_logged = True
                print(
                    "[OpenXRViewer] Quad Glow layer active: "
                    f"extent={width}x{height} "
                    f"world={glow_world_width:.2f}x{glow_world_height:.2f}m "
                    f"mode={glow_state[0]}",
                    flush=True,
                )
            return layers
        except Exception as exc:
            self._quad_glow_active = False
            if not self._quad_glow_error_logged:
                self._quad_glow_error_logged = True
                print(
                    "[OpenXRViewer] Quad Glow layer skipped: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            return []

    def _build_screen_quad_layers(self) -> tuple[list[Any], list[str]]:
        position, screen_width, screen_height, rotation = self._effective_filament_screen()
        crop = self._screen_crop_uv()
        builder = OpenXrCompositionBuilder(self.xr, self.reference_space)
        layers, layer_types = [], []
        for eye_index, swapchain in enumerate(self._quad_swapchains):
            rect = None
            if crop != (0.0, 0.0, 1.0, 1.0):
                x0 = min(swapchain.width - 1, round(crop[0] * swapchain.width))
                y0 = min(swapchain.height - 1, round(crop[1] * swapchain.height))
                x1 = min(swapchain.width, round((crop[0] + crop[2]) * swapchain.width))
                y1 = min(swapchain.height, round((crop[1] + crop[3]) * swapchain.height))
                rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            cylinder_layer = self._screen_fps_cylinder_layer(
                {"swapchain": swapchain.handle},
                swapchain.width,
                swapchain.height,
                position,
                (screen_width, screen_height),
                eye_index=eye_index, sub_image_rect=rect,
            )
            if cylinder_layer is not None:
                layers.append(cylinder_layer)
                layer_types.append("CylinderKHR")
            else:
                layer_flags = {}
                if self._screen_quad_edge_alpha:
                    flags = self.xr.CompositionLayerFlags
                    layer_flags["layer_flags"] = (
                        flags.BLEND_TEXTURE_SOURCE_ALPHA_BIT | flags.UNPREMULTIPLIED_ALPHA_BIT
                    )
                if rect is not None:
                    layer_flags["sub_image_rect"] = rect
                layers.append(builder.quad_layer(
                    swapchain, position, screen_width, screen_height, rotation, eye_index, **layer_flags,
                ))
                layer_types.append("Quad")
        return layers, layer_types

    def _reuse_screen_quad_layers(self) -> None:
        if not self._last_screen_quad_layers:
            raise RuntimeError("screen Quad cache is empty")
        geometry = self._screen_state_signature()
        if geometry != self._last_screen_quad_geometry:
            # Reuse the last released eye images, not their old poses or curve.
            # Experimental standalone Glow baked with the old geometry must
            # not be reused; Projection Glow remains available.
            self._last_screen_quad_layers, _ = self._build_screen_quad_layers()
            self._last_screen_quad_geometry = geometry
            self._quad_glow_active = False
        self._screen_quad_reprojection_active = True
        if self._on_breakdown_inc is not None:
            self._on_breakdown_inc("openxr_screen_quad_reuse", 1)

    def _render_screen_quad_reprojection(
        self, frame: VulkanStereoOutputFrame, views: list[Any] | None = None
    ) -> None:
        if not self._can_use_screen_quad_reprojection(frame):
            raise RuntimeError("screen Quad prerequisites are unavailable")
        edge_crop = self._screen_crop_uv()
        if (
            self._screen_quad_reprojection_frame_id == int(frame.frame_id)
            and self._screen_quad_soft_edges == self._screen_edge_softening
            and (not self._screen_edge_softening or self._screen_quad_edge_crop == edge_crop)
        ):
            self._reuse_screen_quad_layers()
            return
        source_width = int(frame.left_eye.width)
        source_height = int(frame.left_eye.height)
        if (int(frame.right_eye.width), int(frame.right_eye.height)) != (
            source_width,
            source_height,
        ):
            raise RuntimeError("stereo screen Quad source extents differ")

        sampling_plan = self._active_screen_sampling_plan
        quality_size = (
            sampling_plan.quality_size
            if sampling_plan is not None
            else None
        )
        projection_pass = self._vulkan_projection_screen_pass
        pass_format = (
            int(getattr(projection_pass, "target_format", self.swapchain_format))
            if projection_pass is not None
            else None
        )
        # A transient off-screen footprint has no quality_size. Keep using
        # the published sampled texture when the headset turns away and back.
        has_sampled_extent = (
            self._screen_quad_texture_extent is not None
            and self._screen_quad_sampling_mode != "full_source"
        )
        sampled_texture = bool(
            self._screen_quad_sampled_texture_requested
            and not self._screen_quad_full_source_requested
            and (quality_size is not None or has_sampled_extent)
            and projection_pass is not None
        )
        if sampled_texture:
            if self._screen_quad_texture_extent is not None:
                # The projected footprint is head-pose dependent and can
                # jitter by several percent. Recreating OpenXR swapchains
                # while layers are live makes VDXR fail and can device-lose
                # the session. Keep the first quality extent for the session;
                # render-scale changes destroy the Quad resources and reset it.
                width, height = self._screen_quad_texture_extent
            else:
                width = max(16, int(quality_size[0]) & ~1)
                height = max(16, int(quality_size[1]) & ~1)
                if self._screen_quad_max_extent is not None:
                    max_width, max_height = self._screen_quad_max_extent
                    scale = min(1.0, max_width / width, max_height / height)
                    width = max(16, int(width * scale) & ~1)
                    height = max(16, int(height * scale) & ~1)
            # A live footprint can change mode even though the Quad extent
            # stays fixed. Select the filter from the textures being sampled.
            if (width, height) == (source_width, source_height):
                sampling_mode = "native_mip"
            elif width <= source_width and height <= source_height:
                sampling_mode = "downsample_lanczos_rcas"
            else:
                sampling_mode = "upscale_easu"
            sampled_texture = projection_pass.supports_stereo_quality_image(
                sampling_mode, target_format=pass_format
            )
        if not sampled_texture:
            width = source_width
            height = source_height
            sampling_mode = "full_source"
            # Full-size sources can use the same single fullscreen copy
            # shader, including when the softer edge was explicitly selected.
            if self._screen_edge_softening and projection_pass is not None:
                sampled_texture = projection_pass.supports_stereo_quality_image(
                    "native_mip", target_format=pass_format,
                )
                if sampled_texture:
                    sampling_mode = "native_mip"

        # Negative width selects the colour curtain; positive retains the old AA.
        edge_pixels = (
            -0.055 * min(width * edge_crop[2], height * edge_crop[3])
            if self._screen_edge_softening else 1.5
        )
        previous_texture_extent = self._screen_quad_texture_extent
        diagnostic = _env_flag("D2S_OPENXR_SCREEN_QUAD_EYE_DIAGNOSTIC")
        frame_slot = int(self.frame_count) % 3
        slot_available = getattr(projection_pass, "screen_quad_quality_slot_available", None)
        if (
            sampled_texture and not diagnostic and self._last_screen_quad_layers
            and previous_texture_extent == (width, height)
            and callable(slot_available) and not slot_available(frame_slot, sampling_mode)
        ):
            # OpenXR composes the most recently released image. Releasing an
            # acquired but unwritten image replaces the last good stereo pair.
            self._reuse_screen_quad_layers()
            if self._on_breakdown_inc is not None:
                self._on_breakdown_inc("openxr_screen_quad_quality_skip", 1)
            return
        upload_started = time.perf_counter()
        self._ensure_quad_swapchains(
            width,
            height,
            format_hint=pass_format,
        )
        if len(self._quad_swapchains) != 2:
            raise RuntimeError("stereo screen Quad swapchains are unavailable")
        self._screen_quad_texture_extent = (width, height)
        self._screen_quad_sampling_mode = sampling_mode
        prepare_source = frame.metadata["_vulkan_source_prepare_for_sampling"]
        copy_timeline = 0

        with _acquired_swapchain_pair(
            self.xr,
            (self._quad_swapchains[0], self._quad_swapchains[1]),
        ) as image_indices:
            if diagnostic:
                for eye_index, image_index in enumerate(image_indices):
                    quad_swapchain = self._quad_swapchains[eye_index]
                    color = (
                        (1.0, 0.0, 0.0, 1.0),
                        (0.0, 1.0, 0.0, 1.0),
                    )[eye_index]
                    copy_timeline = max(
                        copy_timeline,
                        int(
                            self.vulkan.clear_color_image(
                                quad_swapchain.resources[image_index].image,
                                color,
                                base_array_layer=0,
                            )
                        ),
                    )
            elif sampled_texture:
                ready_timeline = (
                    int(getattr(frame, "ready_timeline"))
                    if getattr(frame, "ready_timeline", None)
                    else 0
                )
                draws = []
                for eye_index, (source, image_index) in enumerate(
                    zip(
                        (frame.left_eye, frame.right_eye),
                        image_indices,
                        strict=True,
                    )
                ):
                    draws.append(
                        {
                            "source": source,
                            "target": self._quad_swapchains[eye_index]
                            .resources[image_index],
                            "target_rect": (0, 0, width, height),
                            "edge_pixels": edge_pixels,
                            "edge_crop": edge_crop,
                            "eye_index": eye_index,
                            "frame_slot": frame_slot,
                            "wait_semaphore": prepare_source(
                                frame.frame_id,
                                eye_index,
                            ),
                        }
                    )
                submitted_timeline = projection_pass.try_submit_stereo_quality_image(
                    draws,
                    mode=sampling_mode,
                    filter_scale=max(1.0, source_width / width),
                    upscale_scale=max(1.0, width / source_width),
                    quality_width=width,
                    quality_height=height,
                    wait_for_timeline=ready_timeline,
                )
                if submitted_timeline is None:
                    # Ownership has already transferred. Drop the Quad layer
                    # and render Projection instead of composing stale images.
                    raise RuntimeError(
                        "screen Quad quality submission is unavailable"
                    )
                copy_timeline = int(submitted_timeline)
            else:
                for eye_index, (source, image_index) in enumerate(
                    zip(
                        (frame.left_eye, frame.right_eye),
                        image_indices,
                        strict=True,
                    )
                ):
                    quad_swapchain = self._quad_swapchains[eye_index]
                    visible_semaphore = prepare_source(frame.frame_id, eye_index)
                    eye_copy_timeline = int(
                        self.vulkan.copy_image(
                            source,
                            quad_swapchain.resources[image_index],
                            wait_for_timeline=(
                                int(getattr(frame, "ready_timeline"))
                                if getattr(frame, "ready_timeline", None)
                                else None
                            ),
                            wait_semaphore=visible_semaphore,
                            destination_array_layer=0,
                            flip_y=False,
                        )
                    )
                    copy_timeline = max(copy_timeline, eye_copy_timeline)
                    wait_for_quad_copy = os.environ.get(
                        "D2S_OPENXR_WAIT_SCREEN_QUAD_COPY", "0"
                    ).strip().lower() not in {"0", "false", "off", "no"}
                    if wait_for_quad_copy:
                        wait_started = time.perf_counter()
                        wait_for_timeline = getattr(
                            self.vulkan, "wait_for_timeline", None
                        )
                        if callable(wait_for_timeline) and int(eye_copy_timeline) > 0:
                            wait_for_timeline(int(eye_copy_timeline))
                        if self._on_breakdown_add_time is not None:
                            self._on_breakdown_add_time(
                                "openxr_screen_quad_copy_wait",
                                time.perf_counter() - wait_started,
                            )
        frame.metadata["_vulkan_consumer_release_timeline"] = max(
            int(frame.metadata.get("_vulkan_consumer_release_timeline", 0)),
            copy_timeline,
        )
        self._screen_quad_edge_alpha = sampled_texture and not diagnostic
        self._screen_quad_soft_edges = self._screen_edge_softening
        self._screen_quad_edge_crop = edge_crop
        screen_layers, screen_layer_types = self._build_screen_quad_layers()
        if views is not None and self._screen_quad_glow_requested:
            glow_layers = self._render_screen_quad_glow(
                frame, views, width, height
            )
            if glow_layers:
                screen_layers = glow_layers + screen_layers
                screen_layer_types = ["GlowQuad"] * len(glow_layers) + screen_layer_types
        self._last_screen_quad_layers = screen_layers
        self._last_screen_quad_geometry = self._screen_state_signature()
        self._screen_quad_reprojection_frame_id = int(frame.frame_id)
        self._screen_quad_reprojection_active = True
        layer_mode = (
            tuple(screen_layer_types),
            source_width,
            source_height,
            width,
            height,
            sampling_mode,
        )
        if layer_mode != self._last_screen_layer_mode:
            self._last_screen_layer_mode = layer_mode
            half_angle = (
                self._effective_screen_curve_half_angle()
                if self._screen_curved
                else 0.0
            )
            print(
                "[OpenXRViewer] Screen composition layers active: "
                f"types={'+'.join(screen_layer_types)} curved={self._screen_curved} "
                f"half_angle={half_angle:.3f}rad eyes=2 "
                f"swapchains=2 array_size=1 source={source_width}x{source_height} "
                f"extent={width}x{height} sampling={sampling_mode}",
                flush=True,
            )
        self._report_screen_quad_reprojection_status(
            "eye_diagnostic=left_red_right_green" if diagnostic else "active",
            f"source={source_width}x{source_height}",
            f"texture={width}x{height}",
            f"sampling={sampling_mode}",
        )
        if self._on_breakdown_inc is not None:
            self._on_breakdown_inc("openxr_screen_quad_new", 1)
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_screen_quad_upload", time.perf_counter() - upload_started
            )

    def _overlay_language(self) -> str:
        # LANG is imported from utils at process start and is therefore only a
        # fallback. The runtime hot-reload snapshot carries the live language
        # selected by the main GUI into this OpenXR process.
        callback = self._on_controller_shortcut
        owner = getattr(callback, "__self__", None)
        context = getattr(owner, "context", None)
        state = getattr(context, "openxr_state", None)
        snapshot = getattr(state, "runtime_settings_snapshot", None)
        configured = getattr(snapshot, "language", None)
        if configured:
            return normalize_locale(configured)
        return normalize_locale(os.environ.get("DESKTOP2STEREO_LOCALE") or LANG)

    def _filament_screen_pose_mat4(self) -> np.ndarray:
        position, _width, _height, rotation = self._filament_screen or (
            (0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
        )
        pose = euler_to_mat4(
            *(math.radians(float(value)) for value in rotation)
        ).astype(np.float64)
        pose[:3, 3] = np.asarray(position, dtype=np.float64)
        return pose

    @staticmethod
    def _overlay_pose_from_matrix(matrix: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
        quaternion = _mat3_to_quat_xyzw(matrix[:3, :3].astype(np.float64))
        position = tuple(float(value) for value in matrix[:3, 3])
        return position, tuple(float(value) for value in quaternion)

    def _screen_overlay_pose(self, local_model: np.ndarray):
        return self._overlay_pose_from_matrix(
            self._filament_screen_pose_mat4() @ local_model
        )

    def _controller_overlay_pose(self, hand: int, panel_height: float, top_ref: float):
        grip = self._grip_mat_l if int(hand) == 0 else self._grip_mat_r
        aim = self._aim_mat_l if int(hand) == 0 else self._aim_mat_r
        panel_pos = panel_fwd = panel_up = None
        if grip is not None and aim is not None:
            grip_up = np.asarray(grip[:3, 1], dtype=np.float64)
            grip_up /= max(float(np.linalg.norm(grip_up)), 1e-10)
            laser_fwd = -np.asarray(aim[:3, 2], dtype=np.float64)
            right_axis = np.asarray(aim[:3, 0], dtype=np.float64)
            right_axis /= max(float(np.linalg.norm(right_axis)), 1e-10)
            angle = math.radians(12.0)
            laser_fwd = (
                laser_fwd * math.cos(angle)
                + np.cross(right_axis, laser_fwd) * math.sin(angle)
                + right_axis * float(np.dot(right_axis, laser_fwd))
                * (1.0 - math.cos(angle))
            )
            laser_fwd /= max(float(np.linalg.norm(laser_fwd)), 1e-10)
            grip_pos = np.asarray(grip[:3, 3], dtype=np.float64)
            laser_origin = grip_pos + grip_up * 0.020 + laser_fwd * 0.11
            panel_fwd = grip_up - laser_fwd
            panel_fwd /= max(float(np.linalg.norm(panel_fwd)), 1e-10)
            panel_up = grip_up
            panel_right = np.cross(panel_up, panel_fwd)
            panel_right /= max(float(np.linalg.norm(panel_right)), 1e-10)
            panel_up2 = np.cross(panel_fwd, panel_right)
            panel_up2 /= max(float(np.linalg.norm(panel_up2)), 1e-10)
            panel_pos = (
                laser_origin
                + panel_fwd * 0.05
                + panel_up2 * (top_ref - panel_height / 2.0)
            )
            basis = np.column_stack((panel_right, panel_up2, panel_fwd))
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = basis
            matrix[:3, 3] = panel_pos
            return self._overlay_pose_from_matrix(matrix)

        if self._head_position_w is None or self._head_forward_w is None:
            return None
        head = np.asarray(self._head_position_w, dtype=np.float64)
        forward = np.asarray(self._head_forward_w, dtype=np.float64)
        forward /= max(float(np.linalg.norm(forward)), 1e-10)
        panel_pos = head + forward * (1.0 if int(hand) == 0 else 1.2)
        panel_pos[1] += -0.15 if int(hand) == 0 else -0.3
        panel_fwd = -forward
        panel_up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        panel_right = np.cross(panel_up, panel_fwd)
        panel_right /= max(float(np.linalg.norm(panel_right)), 1e-10)
        panel_up2 = np.cross(panel_fwd, panel_right)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.column_stack((panel_right, panel_up2, panel_fwd))
        matrix[:3, 3] = panel_pos
        return self._overlay_pose_from_matrix(matrix)

    def _operation_guide_environment_mode(self) -> bool:
        config = getattr(self, "config", None)
        if config is None:
            return False
        profile_path = config.filament_profile_path
        if profile_path:
            environment_name = Path(profile_path).parent.name.strip().lower()
            if environment_name and environment_name not in {"default", "none"}:
                return True
        return bool(
            config.filament_glb_path or config.filament_panorama_path
        )

    def _laser_cursor_spec(self, hand, rgba, matrix, head) -> tuple:
        distance = float(np.linalg.norm(matrix[:3, 3] - head))
        diameter = 0.024 * float(np.clip(distance / 2.0, 0.35, 50.0))
        position, rotation = self._overlay_pose_from_matrix(matrix)
        return _WINDOW_CURSOR_QUAD_KEYS[hand], rgba, position, (diameter, diameter), rotation

    def _window_cursor_matrix(self, hit: tuple[float, float]) -> np.ndarray | None:
        u, v = hit
        if self._keyboard_visible:
            pose = self._keyboard_pose_mat4()
            local_x = (u - 0.5) * self._keyboard_width
            local_y = (v - 0.5) * self._keyboard_height
            pose[:3, 3] += pose[:3, :3] @ (local_x, local_y, 0.011)
            return pose
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        pose = euler_to_mat4(*(math.radians(value) for value in screen[3])).astype(np.float64)
        if self._screen_curved:
            angle = (2.0 * u - 1.0) * self._effective_screen_curve_half_angle()
            pose[:3, :3] = pose[:3, :3] @ (
                (math.cos(angle), 0, -math.sin(angle)), (0, 1, 0), (math.sin(angle), 0, math.cos(angle)),
            )
        hit_world = self._screen_uv_to_world(u, v)
        if hit_world is None:
            return None
        pose[:3, 3] = hit_world + pose[:3, 2] * 0.011
        return pose

    def _cursor_overlay_specs(self, rgba, screen_pose, head):
        """Build the legacy laser hit rings as transparent tool quads."""
        if self._controller_input_disabled:
            return []
        specs = []
        for hand, window_hit in enumerate(self._window_cursor_hits):
            if window_hit is not None:
                matrix = self._window_cursor_matrix(window_hit)
                if matrix is not None:
                    ring = self._tool_quad_texture_cache.get("handle_cursor")
                    if ring is None:
                        ring = build_cursor_rgba(64, hollow=True)
                        self._tool_quad_texture_cache["handle_cursor"] = ring
                    specs.append(self._laser_cursor_spec(hand, ring, matrix, head))
                    continue
            origin, direction = self._controller_interaction_ray(hand)
            if origin is None or direction is None:
                continue
            keyboard_hit = None
            if self._keyboard_visible:
                keyboard_hit = self._keyboard_plane_hit(origin, direction)
            media_hit = None
            media_browser = False
            if self._media_overlay_visible():
                # The media bar is submitted in front of the screen. Place the
                # cursor on that quad before falling back to the screen plane.
                media_browser = bool(
                    self._media_overlay_state.get("browser_visible")
                )
                media_hit = self._media_overlay_ray_hit(
                    hand, browser=media_browser
                )
            if keyboard_hit != (None, None) and keyboard_hit is not None:
                pose = self._keyboard_pose_mat4()
                x, y = (float(keyboard_hit[0]), float(keyboard_hit[1]))
                local = np.asarray((x, y, 0.0), dtype=np.float64)
                matrix = pose.copy()
                matrix[:3, 3] = (
                    pose[:3, 3] + pose[:3, :3] @ local + pose[:3, 2] * 0.003
                )
            elif media_hit is not None:
                matrix, media_size = self._media_overlay_matrix(
                    browser=media_browser
                )
                matrix = matrix.copy()
                u, v = (float(media_hit[0]), float(media_hit[1]))
                matrix[:3, 3] += matrix[:3, :3] @ np.asarray(
                    (
                        (u - 0.5) * float(media_size[0]),
                        (0.5 - v) * float(media_size[1]),
                        0.0,
                    ),
                    dtype=np.float64,
                )
                matrix[:3, 3] += matrix[:3, 2] * 0.003
            else:
                hit = self._screen_ray_hit_for_hand(hand)
                if hit is None:
                    continue
                u, v = (float(hit[0]), float(hit[1]))
                _position, width, height, _rotation = self._filament_screen or (
                    (0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
                )
                matrix = screen_pose.copy()
                if self._screen_curved:
                    half_angle = self._effective_screen_curve_half_angle()
                    angle = -half_angle + 2.0 * half_angle * u
                    tangent = np.asarray(
                        (math.cos(angle), 0.0, math.sin(angle)),
                        dtype=np.float64,
                    )
                    normal = np.asarray(
                        (-math.sin(angle), 0.0, math.cos(angle)),
                        dtype=np.float64,
                    )
                    curved_basis = np.column_stack(
                        (tangent, np.asarray((0.0, 1.0, 0.0)), normal)
                    )
                    matrix[:3, :3] = screen_pose[:3, :3] @ curved_basis
                    hit_world = self._screen_uv_to_world(u, v)
                    if hit_world is None:
                        continue
                    matrix[:3, 3] = (
                        hit_world + screen_pose[:3, :3] @ normal * 0.003
                    )
                else:
                    matrix[:3, 3] = (
                        screen_pose[:3, 3]
                        + screen_pose[:3, :3]
                        @ np.asarray(((u - 0.5) * float(width),
                                      (v - 0.5) * float(height), 0.0), dtype=np.float64)
                        + screen_pose[:3, 2] * 0.003
                    )
            specs.append(self._laser_cursor_spec(hand, rgba, matrix, head))
        return specs

    def _screen_exterior_handle_spec(self) -> tuple | None:
        if self._settings_menu.visible:
            return None
        crop = self._screen_crop_editing
        grab = self._window_handle_grab
        if not crop and (
            self._keyboard_visible or self._controller_input_disabled
            or (grab is None and not 0.0 < self._frame_now <= self._window_handles_until)
        ):
            return None
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        position, width, height, rotation = screen
        basis = euler_to_mat4(*(math.radians(value) for value in rotation))
        margins = self._screen_crop_handle_margins(screen)
        pad_x, pad_y = (step / 64.0 for step in margins)
        aspect_steps = max(1, round(32.0 * width / height))
        overlay_position = np.asarray(position) + basis[:3, 2] * 0.008
        if crop:
            drag = self._crop_drag
            highlighted = drag[1] if drag is not None else self._crop_hover
            texture = crop_handles_rgba(margins, highlighted, drag is not None, aspect_steps=aspect_steps)
            overlay_height = height * (1.0 + 2.0 * pad_y)
        else:
            texture = self._window_handle_texture(margins, aspect_steps, grab)
            overlay_position -= basis[:3, 1] * (height * pad_y * 0.5)
            overlay_height = height * (1.0 + 3.0 * pad_y)
        # Mutually exclusive handle modes use the same pre-created swapchain.
        return (
            "screen_crop_handles", texture, tuple(map(float, overlay_position)),
            (width * (1.0 + 2.0 * pad_x), overlay_height), rotation,
        )

    def _keyboard_exterior_handle_spec(self, pose: np.ndarray) -> tuple | None:
        grab = self._window_handle_grab
        if (
            not self._keyboard_visible or self._settings_menu.visible or self._screen_crop_editing
            or self._controller_input_disabled
            or self._tool_quads_dead or self._tool_quads_disabled() or self._window_handles_wait_for_release
            or (grab is None and not 0.0 < self._frame_now <= self._window_handles_until)
            or (grab is not None and not grab.keyboard)
        ):
            return None
        width, height = self._keyboard_width, self._keyboard_height
        margins = self._screen_crop_handle_margins((pose[:3, 3], width, height, ()))
        texture = self._window_handle_texture(margins, round(32.0 * width / height), grab)
        return self._flat_window_handles_spec(pose, width, height, margins, texture)

    def _window_handle_texture(self, margins, aspect_steps, grab):
        if grab is not None:
            return window_handles_rgba(margins, grab.handle, True, aspect_steps=aspect_steps)
        return window_handles_rgba(
            margins, self._window_handle_hover, aspect_steps=aspect_steps,
            visible_corners=self._window_near_corners,
        )

    def _settings_menu_handle_spec(self) -> tuple | None:
        if (
            not self._settings_menu.visible or self._controller_input_disabled
            or self._tool_quads_dead or self._tool_quads_disabled()
        ):
            return None
        grab_uv = self._settings_menu_grab_local_uv
        grabbed = grab_uv is not None and grab_uv[1] > 1.0
        if not grabbed and not 0.0 < self._frame_now <= self._settings_menu_handle_until:
            return None
        pose = self._settings_menu_matrix()
        if pose is None:
            return None
        hovered = any(hit is not None and hit[1] > 1.0 for hit in self._settings_menu_cursor_hits)
        active = MOVE_HANDLE if grabbed or hovered else ()
        width, height = SETTINGS_MENU_WORLD_SIZE
        texture = window_handles_rgba(_MENU_HANDLE_MARGINS, active, grabbed, aspect_steps=round(32.0 * width / height))
        return self._flat_window_handles_spec(
            pose, width, height, _MENU_HANDLE_MARGINS, texture,
        )

    def _flat_window_handles_spec(
        self, pose: np.ndarray, width: float, height: float, margins: tuple[int, int],
        texture: np.ndarray,
    ) -> tuple:
        pad_x, pad_y = (step / 64.0 for step in margins)
        overlay = pose.copy()
        overlay[:3, 3] += pose[:3, 2] * 0.008 - pose[:3, 1] * (height * pad_y * 0.5)
        position, quaternion = self._overlay_pose_from_matrix(overlay)
        # Menu, keyboard and screen handles are exclusive; reuse the small swapchain.
        return ("screen_crop_handles", texture, position, (width * (1 + 2 * pad_x), height * (1 + 3 * pad_y)), quaternion)

    def _render_tool_quad_layers(
        self, output_frame: VulkanStereoOutputFrame | None = None
    ) -> list[Any]:
        """Submit the legacy keyboard and overlay quads with legacy poses."""
        self._foreground_quad_count = 0
        if self.xr is None or self.session is None or self.vulkan is None:
            return []
        if (
            self._initialized
            and self._rocm_backend
            and self._vulkan_msdf_quad_renderer is None
        ):
            # ROCm OpenXR stays GPU-only: do not replace a failed GPU overlay
            # with CPU rasterization or a host upload.
            return []
        _position, width, height, _rotation = self._filament_screen or (
            (0.0, 1.2, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)
        )
        width = float(width)
        height = float(height)
        vr_res, sbs_res = self._overlay_resolution_sizes(output_frame)
        language = self._overlay_language()
        environment_mode = self._operation_guide_environment_mode()
        specs = []
        self._last_tool_quad_preview_specs = []

        screen_handles = self._screen_exterior_handle_spec()
        if screen_handles is not None:
            specs.append(screen_handles)

        if self._keyboard_visible:
            keyboard_width = float(self._keyboard_width)
            keyboard_height = float(self._keyboard_height)
            hover_indices = tuple(
                sorted(
                    index
                    for index in (self._kb_hover_l, self._kb_hover_r)
                    if index is not None
                )
            )
            held_indices = tuple(
                sorted(
                    index
                    for index in (self._kb_held_key_l, self._kb_held_key_r)
                    if index is not None
                )
            )
            modifier_vks = {0x10: "shift", 0x11: "ctrl", 0x12: "alt", 0x5B: "win"}
            locked_indices = [
                index
                for index, key in enumerate(self._keyboard_keys)
                if key.vk in modifier_vks
                and bool(self._mod_state[modifier_vks[key.vk]][0])
            ]
            if self._caps_lock:
                locked_indices.extend(
                    index
                    for index, key in enumerate(self._keyboard_keys)
                    if key.vk == 0x14
                )
            locked_indices = tuple(sorted(set(locked_indices)))
            keyboard_cache_key = (
                bool(self._kb_show_shifted), keyboard_width, keyboard_height,
                hover_indices, held_indices, locked_indices,
            )
            rgba = self._tool_quad_texture_cache.get("keyboard")
            grab = self._window_handle_grab
            resizing = grab is not None and grab.keyboard and grab.handle != MOVE_HANDLE
            old_key = self._tool_quad_texture_keys.get("keyboard")
            if resizing and old_key is not None:
                # The texture is independent of metres. Keep it resident during
                # resize; refresh key hit rectangles once controller input resumes.
                keyboard_cache_key = (keyboard_cache_key[0], *old_key[1:3], *keyboard_cache_key[3:])
            if rgba is None or old_key != keyboard_cache_key or not self._keyboard_keys:
                rgba, self._keyboard_keys = build_keyboard_rgba(
                    self._kb_show_shifted,
                    keyboard_cache_key[1],
                    keyboard_cache_key[2],
                    hover_indices=hover_indices,
                    held_indices=held_indices,
                    locked_indices=locked_indices,
                )
                self._tool_quad_texture_cache["keyboard"] = rgba
                self._tool_quad_texture_keys["keyboard"] = keyboard_cache_key
            keyboard_pose = self._keyboard_pose_mat4()
            _keyboard_position, keyboard_quaternion = self._overlay_pose_from_matrix(
                keyboard_pose
            )
            specs.append(
                (
                    "keyboard", rgba, _keyboard_position,
                    (keyboard_width, keyboard_height), keyboard_quaternion,
                )
            )
            keyboard_handles = self._keyboard_exterior_handle_spec(keyboard_pose)
            if keyboard_handles is not None:
                specs.append(keyboard_handles)

        head = np.asarray(
            self._head_position_w if self._head_position_w is not None else (0, 0, 0),
            dtype=np.float64,
        )
        screen_pose = self._filament_screen_pose_mat4()
        screen_distance = float(np.linalg.norm(screen_pose[:3, 3] - head))
        now = float(self._frame_now or time.perf_counter())
        preset_osd_active = (
            self._preset_name_overlay
            and now - float(self._preset_osd_show_t) < 5.0
        )
        screen_osd_active = now - float(self._screen_osd_show_t) < 2.5
        if preset_osd_active or screen_osd_active:
            # Keep adjustments monochrome in the same rounded housing.
            if screen_osd_active:
                msdf_atlas = self._msdf_font_atlas
                osd_key = (
                    "screen_adjust_osd",
                    "gpu-msdf"
                    if self._vulkan_msdf_quad_renderer is not None
                    else ("cpu-msdf" if msdf_atlas is not None else "legacy"),
                    round(width, 2),
                    round(height, 2),
                    round(screen_distance, 2),
                )
                osd_rgba = self._tool_quad_texture_cache.get("screen_osd")
                if (
                    osd_rgba is None
                    or self._tool_quad_texture_keys.get("screen_osd") != osd_key
                ):
                    if msdf_atlas is not None:
                        runs = (
                            ("Size", (245, 248, 255, 255)),
                            (
                                f"{width:.2f} x {height:.2f} m",
                                (245, 248, 255, 255),
                            ),
                            ("Dist", (245, 248, 255, 255)),
                            (f"{screen_distance:.2f} m", (245, 248, 255, 255)),
                        )
                        canvas_width, canvas_height, msdf_runs = _layout_msdf_osd_runs(
                            msdf_atlas, runs
                        )
                        if self._vulkan_msdf_quad_renderer is not None:
                            osd_rgba = VulkanMsdfQuadRequest(
                                width=canvas_width,
                                height=canvas_height,
                                runs=msdf_runs,
                                radius=canvas_height // 2,
                            )
                        else:
                            from .overlay_textures import build_msdf_text_osd_rgba

                            osd_rgba = build_msdf_text_osd_rgba(
                                msdf_atlas,
                                size=(canvas_width, canvas_height),
                                runs=msdf_runs,
                                radius=canvas_height // 2,
                            )
                    else:
                        canvas_width, canvas_height = 512, 78
                        osd_rgba = build_screen_adjust_osd_rgba(
                            width,
                            screen_distance,
                            size=(canvas_width, canvas_height),
                        )
                    self._tool_quad_texture_cache["screen_osd"] = osd_rgba
                    self._tool_quad_texture_keys["screen_osd"] = osd_key
                if isinstance(osd_rgba, VulkanMsdfQuadRequest):
                    canvas_width, canvas_height = osd_rgba.width, osd_rgba.height
                elif hasattr(osd_rgba, "shape"):
                    canvas_height, canvas_width = osd_rgba.shape[:2]
                else:
                    canvas_width, canvas_height = 512, 78
                osd_height = width * 0.03 * (
                    float(canvas_height) / _MSDF_OSD_REFERENCE_HEIGHT
                )
                osd_width = osd_height * (
                    float(canvas_width) / max(1.0, float(canvas_height))
                )
            else:
                msdf_atlas = self._msdf_font_atlas
                osd_key = (
                    "preset_osd",
                    "gpu-msdf"
                    if self._vulkan_msdf_quad_renderer is not None
                    else ("cpu-msdf" if msdf_atlas is not None else "legacy"),
                    str(self._preset_name_overlay),
                    round(width, 3),
                    round(height, 3),
                )
                osd_rgba = self._tool_quad_texture_cache.get("screen_osd")
                if (
                    osd_rgba is None
                    or self._tool_quad_texture_keys.get("screen_osd") != osd_key
                ):
                    if msdf_atlas is not None:
                        label = "Preset"
                        value = str(self._preset_name_overlay)
                        runs = (
                            {
                                "text": label,
                                "color": (150, 158, 185, 255),
                            },
                            {
                                "text": value,
                                "color": (0, 210, 230, 255),
                            },
                        )
                        canvas_width, canvas_height, msdf_runs = _layout_msdf_osd_runs(
                            msdf_atlas, runs
                        )
                        if self._vulkan_msdf_quad_renderer is not None:
                            osd_rgba = VulkanMsdfQuadRequest(
                                width=canvas_width,
                                height=canvas_height,
                                runs=msdf_runs,
                            )
                        else:
                            from .overlay_textures import build_msdf_text_osd_rgba

                            osd_rgba = build_msdf_text_osd_rgba(
                                msdf_atlas,
                                size=(canvas_width, canvas_height),
                                runs=msdf_runs,
                            )
                    else:
                        canvas_width, canvas_height = 768, 78
                        osd_rgba = build_screen_preset_osd_rgba(
                            str(self._preset_name_overlay),
                            size=(canvas_width, canvas_height),
                        )
                    self._tool_quad_texture_cache["screen_osd"] = osd_rgba
                    self._tool_quad_texture_keys["screen_osd"] = osd_key
                if isinstance(osd_rgba, VulkanMsdfQuadRequest):
                    canvas_width, canvas_height = osd_rgba.width, osd_rgba.height
                elif hasattr(osd_rgba, "shape"):
                    canvas_height, canvas_width = osd_rgba.shape[:2]
                else:
                    canvas_width, canvas_height = 768, 78
                osd_height = width * 0.03 * (
                    float(canvas_height) / _MSDF_OSD_REFERENCE_HEIGHT
                )
                osd_width = osd_height * (
                    float(canvas_width) / max(1.0, float(canvas_height))
                )
            osd_local = np.eye(4, dtype=np.float64)
            # Keep the legacy gap between the screen edge and the centered OSD.
            osd_local[:3, 3] = (
                0.0,
                height / 2.0 + width * 0.016 + osd_height / 2.0,
                0.0,
            )
            osd_position, osd_rotation = self._screen_overlay_pose(osd_local)
            specs.append(
                (
                    "screen_osd",
                    osd_rgba,
                    osd_position,
                    (osd_width, osd_height),
                    osd_rotation,
                )
            )
        depth_osd_active = now - float(self._depth_osd_show_t) < 2.5
        if depth_osd_active:
            msdf_atlas = self._msdf_font_atlas
            depth_key = (
                "depth_osd",
                "gpu-msdf"
                if self._vulkan_msdf_quad_renderer is not None
                else ("cpu-msdf" if msdf_atlas is not None else "legacy"),
                round(self._tool_overlay_depth_strength, 3),
                self._depth_osd_message,
            )
            depth_rgba = self._tool_quad_texture_cache.get("depth_osd")
            if (
                depth_rgba is None
                or self._tool_quad_texture_keys.get("depth_osd") != depth_key
            ):
                if msdf_atlas is not None:
                    depth_request = _build_msdf_depth_osd_request(
                        msdf_atlas,
                        self._tool_overlay_depth_strength,
                        self._depth_osd_message,
                    )
                    if self._vulkan_msdf_quad_renderer is not None:
                        depth_rgba = depth_request
                    else:
                        from .overlay_textures import build_msdf_text_osd_rgba

                        depth_rgba = build_msdf_text_osd_rgba(
                            msdf_atlas,
                            size=(depth_request.width, depth_request.height),
                            runs=depth_request.runs,
                            background=depth_request.background,
                            radius=int(depth_request.radius),
                        )
                else:
                    from .overlay_textures import build_short_osd_rgba

                    depth_rgba = build_short_osd_rgba(
                        [
                            self._depth_osd_message
                            or (
                                f"Depth Strength "
                                f"{self._tool_overlay_depth_strength:.2f}"
                            )
                        ]
                    )
                self._tool_quad_texture_cache["depth_osd"] = depth_rgba
                self._tool_quad_texture_keys["depth_osd"] = depth_key
            if isinstance(depth_rgba, VulkanMsdfQuadRequest):
                depth_canvas_width, depth_canvas_height = (
                    depth_rgba.width,
                    depth_rgba.height,
                )
            else:
                depth_canvas_height, depth_canvas_width = depth_rgba.shape[:2]
            depth_osd_height = width * 0.03 * (
                float(depth_canvas_height) / _MSDF_OSD_REFERENCE_HEIGHT
            )
            depth_osd_width = depth_osd_height * (
                float(depth_canvas_width) / max(1.0, float(depth_canvas_height))
            )
            depth_local = np.eye(4, dtype=np.float64)
            depth_local[:3, 3] = (
                0.0,
                height / 2.0 + width * 0.016 + depth_osd_height / 2.0,
                0.0,
            )
            depth_position, depth_rotation = self._screen_overlay_pose(depth_local)
            specs.append(
                (
                    "depth_osd",
                    depth_rgba,
                    depth_position,
                    (depth_osd_width, depth_osd_height),
                    depth_rotation,
                )
            )
        msdf_atlas = self._msdf_font_atlas
        controller_model_name = self._controller_model_display_name()
        fps_screen_width = float(width)
        fps_screen_height = float(height)
        if self._screen_curved:
            effective_screen = self._effective_filament_screen()
            if effective_screen is not None:
                fps_screen_width = float(effective_screen[1])
                fps_screen_height = float(effective_screen[2])
        fps_key = (
            "fps", language, environment_mode,
            round(fps_screen_width, 3), round(fps_screen_height, 3),
            round(self._tool_overlay_xr_fps, 1), round(self._tool_overlay_sbs_fps, 1),
            round(self._tool_overlay_capture_fps, 1),
            round(self._tool_overlay_latency_ms, 1),
            round(self._tool_overlay_depth_strength, 3),
            vr_res,
            sbs_res,
            controller_model_name,
        )
        if self._fps_overlay_visible or self._hand_fps_visible:
            rgba = self._tool_quad_texture_cache.get("fps")
            if rgba is None or self._tool_quad_texture_keys.get("fps") != fps_key:
                if msdf_atlas is not None:
                    msdf_request = _build_msdf_fps_panel(
                        msdf_atlas,
                        actual_fps=self._tool_overlay_xr_fps,
                        sbs_fps=self._tool_overlay_sbs_fps,
                        capture_fps=self._tool_overlay_capture_fps,
                        latency_ms=self._tool_overlay_latency_ms,
                        screen_width=fps_screen_width,
                        screen_height=fps_screen_height,
                        screen_distance=screen_distance,
                        depth_strength=self._tool_overlay_depth_strength,
                        vr_res=vr_res,
                        sbs_res=sbs_res,
                        controller_brand=controller_model_name,
                        environment_visible=environment_mode,
                    )
                    if self._vulkan_msdf_quad_renderer is not None:
                        rgba = msdf_request
                    else:
                        from .overlay_textures import build_msdf_text_osd_rgba

                        rgba = build_msdf_text_osd_rgba(
                            msdf_atlas,
                            size=(msdf_request.width, msdf_request.height),
                            runs=msdf_request.runs,
                            background=msdf_request.background,
                            radius=int(msdf_request.radius),
                        )
                else:
                    rgba = build_fps_overlay_rgba(
                        actual_fps=self._tool_overlay_xr_fps,
                        sbs_fps=self._tool_overlay_sbs_fps,
                        capture_fps=self._tool_overlay_capture_fps,
                        latency_ms=self._tool_overlay_latency_ms,
                        screen_width=fps_screen_width,
                        screen_height=fps_screen_height,
                        screen_distance=screen_distance,
                        depth_strength=self._tool_overlay_depth_strength,
                        vr_res=vr_res,
                        sbs_res=sbs_res,
                        controller_brand=controller_model_name,
                        environment_visible=environment_mode,
                    )
                self._tool_quad_texture_cache["fps"] = rgba
                self._tool_quad_texture_keys["fps"] = fps_key

        if self._fps_overlay_visible:
            overlay_h = fps_screen_height / 8.0
            overlay_w = overlay_h * float(rgba.shape[1]) / max(1.0, float(rgba.shape[0]))
            local = np.eye(4, dtype=np.float64)
            local[:3, 3] = (
                -fps_screen_width / 2.0 + overlay_w / 2.0,
                -fps_screen_height / 2.0 - fps_screen_height * 0.02 - overlay_h / 2.0,
                0.0,
            )
            fps_position, fps_rotation = self._screen_overlay_pose(local)
            specs.append(("screen_fps", rgba, fps_position, (overlay_w, overlay_h), fps_rotation))

        if self._screen_operation_guide_visible:
            # Keep the guide's glyph layout proportional to its canvas. The
            # whole Quad already follows the screen height, so shrinking the
            # glyphs inversely with a large screen would leave a tiny island of
            # text in the middle of an otherwise empty guide panel.
            screen_guide_scale = 1.0
            help_key = (
                "screen_help",
                language,
                environment_mode,
                round(screen_guide_scale, 4),
                "gpu-msdf"
                if self._vulkan_msdf_quad_renderer is not None
                else ("cpu-msdf" if msdf_atlas is not None else "legacy"),
            )
            rgba = self._tool_quad_texture_cache.get("screen_help")
            if rgba is None or self._tool_quad_texture_keys.get("screen_help") != help_key:
                if msdf_atlas is not None:
                    rows, env_rows = get_controller_help_rows(language)
                    selected_rows = env_rows if environment_mode else rows
                    msdf_request = _build_msdf_help_panel(
                        msdf_atlas,
                        selected_rows,
                        two_columns=False,
                        size_scale=screen_guide_scale,
                        canvas_scale=1.0,
                    )
                    if self._vulkan_msdf_quad_renderer is not None:
                        rgba = msdf_request
                    else:
                        from .overlay_textures import build_msdf_text_osd_rgba

                        rgba = build_msdf_text_osd_rgba(
                            msdf_atlas,
                            size=(msdf_request.width, msdf_request.height),
                            runs=msdf_request.runs,
                            background=msdf_request.background,
                            radius=int(msdf_request.radius),
                        )
                else:
                    rgba = build_help_rgba(
                        environment_mode=environment_mode, lang=language
                    )
                self._tool_quad_texture_cache["screen_help"] = rgba
                self._tool_quad_texture_keys["screen_help"] = help_key
            # The panel always follows the screen height. Its MSDF texture
            # layout is scaled independently so text remains proportional.
            panel_h = height
            panel_w = panel_h * float(rgba.shape[1]) / max(1.0, float(rgba.shape[0]))
            gap = height * 0.02
            head_local = screen_pose[:3, :3].T @ (head - screen_pose[:3, 3])
            hinge = np.asarray((-width / 2.0 - gap, 0.0, 0.0), dtype=np.float64)
            to_user = head_local - hinge
            to_user /= max(float(np.linalg.norm(to_user)), 1e-10)
            theta = math.atan2(float(to_user[0]), float(to_user[2]))
            hinge_rotation = np.eye(4, dtype=np.float64)
            hinge_rotation[0, 0] = math.cos(theta)
            hinge_rotation[0, 2] = math.sin(theta)
            hinge_rotation[2, 0] = -math.sin(theta)
            hinge_rotation[2, 2] = math.cos(theta)
            hinge_translation = np.eye(4, dtype=np.float64)
            hinge_translation[0, 3] = -width / 2.0 - gap
            panel_offset = np.eye(4, dtype=np.float64)
            panel_offset[0, 3] = -panel_w / 2.0
            panel_position, panel_rotation = self._overlay_pose_from_matrix(
                screen_pose @ hinge_translation @ hinge_rotation @ panel_offset
            )
            specs.append(("screen_help", rgba, panel_position, (panel_w, panel_h), panel_rotation))

        if self._vulkan_controller_proxy_enabled or self._controller_guide_quad_fallback:
            callout_key = ("controller_proxy_callout", language)
            controller_callout = self._tool_quad_texture_cache.get(
                "controller_proxy_callout"
            )
            if (
                controller_callout is None
                or self._tool_quad_texture_keys.get("controller_proxy_callout")
                != callout_key
            ):
                controller_callout = build_controller_callout_rgba(lang=language)
                self._tool_quad_texture_cache[
                    "controller_proxy_callout"
                ] = controller_callout
                self._tool_quad_texture_keys[
                    "controller_proxy_callout"
                ] = callout_key
                self._report_controller_guide_state(
                    "texture", "uploaded", f"path=OpenXR callout Quad locale={language}"
                )
            geometry = self._controller_guide_geometry()
            if geometry is not None:
                callout_position, callout_size, callout_basis = geometry
                callout_rotation = tuple(
                    float(value) for value in _mat3_to_quat_xyzw(callout_basis)
                )
                specs.append(
                    (
                        "controller_proxy_callout",
                        controller_callout,
                        callout_position,
                        callout_size,
                        callout_rotation,
                    )
                )
                self._report_controller_guide_state(
                    "submit", "visible", "path=OpenXR callout Quad"
                )
            else:
                self._report_controller_guide_state(
                    "submit", "hidden", "path=OpenXR callout Quad"
                )

        if self._hand_fps_visible:
            pose = self._controller_overlay_pose(0, 0.075, 0.10)
            if pose is not None:
                hand_position, hand_rotation = pose
                overlay_w = 0.075 * float(rgba.shape[1]) / max(1.0, float(rgba.shape[0]))
                specs.append(("hand_fps", rgba, hand_position, (overlay_w, 0.075), hand_rotation))

        if self._hand_operation_guide_visible:
            help_key = (
                "hand_help",
                language,
                environment_mode,
                "gpu-msdf"
                if self._vulkan_msdf_quad_renderer is not None
                else ("cpu-msdf" if msdf_atlas is not None else "legacy"),
            )
            hand_help = self._tool_quad_texture_cache.get("hand_help")
            if hand_help is None or self._tool_quad_texture_keys.get("hand_help") != help_key:
                if msdf_atlas is not None:
                    rows, env_rows = get_controller_help_rows(language)
                    selected_rows = env_rows if environment_mode else rows
                    msdf_request = _build_msdf_help_panel(
                        msdf_atlas, selected_rows, two_columns=True
                    )
                    if self._vulkan_msdf_quad_renderer is not None:
                        hand_help = msdf_request
                    else:
                        from .overlay_textures import build_msdf_text_osd_rgba

                        hand_help = build_msdf_text_osd_rgba(
                            msdf_atlas,
                            size=(msdf_request.width, msdf_request.height),
                            runs=msdf_request.runs,
                            background=msdf_request.background,
                            radius=int(msdf_request.radius),
                        )
                else:
                    hand_help = build_help_rgba(environment_mode=environment_mode, lang=language)
                self._tool_quad_texture_cache["hand_help"] = hand_help
                self._tool_quad_texture_keys["hand_help"] = help_key
            panel_h = 0.2
            panel_w = panel_h * float(hand_help.shape[1]) / max(1.0, float(hand_help.shape[0]))
            pose = self._controller_overlay_pose(1, panel_h, panel_h + 0.025)
            if pose is not None:
                hand_position, hand_rotation = pose
                specs.append(("hand_help", hand_help, hand_position, (panel_w, panel_h), hand_rotation))

        if self._aperture_visible:
            aperture_key = ("Aperture", "B: close", 384, 64)
            rgba = self._tool_quad_texture_cache.get("aperture")
            if rgba is None or self._tool_quad_texture_keys.get("aperture") != aperture_key:
                rgba = build_short_osd_rgba(("Aperture", "B: close"), width=384, height=64)
                self._tool_quad_texture_cache["aperture"] = rgba
                self._tool_quad_texture_keys["aperture"] = aperture_key
            position, rotation = self._overlay_pose_from_matrix(screen_pose)
            specs.append(("aperture", rgba, position, (width * 0.24, height * 0.06), rotation))

        media_state = self._media_overlay_state
        if media_state and self._media_overlay_visible():
            browser_visible = bool(media_state.get("browser_visible"))
            browser_view_mode = getattr(self, "_media_overlay_view_mode", "grid")
            browser_state = {
                **media_state,
                "browser_view_mode": browser_view_mode,
            }
            expanded = self._media_overlay_expanded()
            now = time.perf_counter()
            animator = getattr(self, "_media_overlay_hover_animation", None)
            if animator is None:
                hover_visual = media_hover_visual_key(self._media_overlay_hover)
                hover_progress = 1.0 if hover_visual else 0.0
            else:
                hover_visual, hover_progress = animator.update(
                    self._media_overlay_hover, now
                )
            thumbnails, thumbnail_revision = {}, 0
            if browser_visible:
                thumbnails, thumbnail_revision = (
                    self._media_browser_thumbnail_cache.visible_thumbnails(
                        list(browser_state.get("browser_entries") or []),
                        scroll_offset=self._media_overlay_scroll,
                        view_mode=browser_view_mode,
                    )
                )
            browser_font_scale = (
                self._media_browser_font_scale() if browser_visible else 1.0
            )
            browser_key = (
                media_state.get("browser_revision"),
                browser_visible,
                browser_view_mode,
                thumbnail_revision,
                media_state.get("browser_path"),
                media_state.get("browser_parent"),
                media_state.get("browser_selection"),
                hover_visual,
                round(hover_progress * 8) / 8,
                self._media_overlay_scroll,
                tuple(
                    (entry.get("path"), entry.get("kind"))
                    for entry in (media_state.get("browser_entries") or [])
                ),
                tuple(
                    (entry.get("path"), entry.get("kind"))
                    for entry in (media_state.get("browser_mounts") or [])
                ),
                tuple(
                    (entry.get("path"), entry.get("kind"))
                    for entry in (media_state.get("playlist_entries") or [])
                ),
                tuple(
                    (entry.get("path"), entry.get("kind"))
                    for entry in (media_state.get("recent_entries") or [])
                ),
                media_state.get("playlist_index"),
                media_state.get("browser_error"),
                language,
                round(browser_font_scale, 3),
            )
            bar_base_key = (
                expanded,
                media_state.get("mode"),
                media_state.get("ready"),
                media_state.get("playing"),
                media_state.get("muted"),
                int(float(media_state.get("position", 0.0) or 0.0)),
                int(float(media_state.get("duration", 0.0) or 0.0)),
                round(float(media_state.get("volume", 1.0) or 0.0), 2),
                media_state.get("audio_enabled"),
                language,
            )
            bar_key = (
                *bar_base_key,
                hover_visual,
                round(hover_progress * 8) / 8,
            )
            if browser_visible:
                if (
                    browser_key != self._media_overlay_browser_key
                    or self._tool_quad_texture_cache.get("media_browser") is None
                ):
                    self._tool_quad_texture_cache["media_browser"] = (
                        build_media_browser_rgba(
                            browser_state,
                            width=MEDIA_BROWSER_TEXTURE_SIZE[0],
                            height=MEDIA_BROWSER_TEXTURE_SIZE[1],
                            hover=hover_visual,
                            hover_progress=hover_progress,
                            scroll_offset=self._media_overlay_scroll,
                            thumbnails=thumbnails,
                            lang=language,
                            font_scale=browser_font_scale,
                        )
                    )
                    self._media_overlay_browser_key = browser_key
                rgba = self._tool_quad_texture_cache["media_browser"]
                matrix, size = self._media_overlay_matrix(browser=True)
            else:
                cached_bar = self._tool_quad_texture_cache.get("media_bar")
                if bar_key != self._media_overlay_texture_key or cached_bar is None:
                    hover_only = (
                        cached_bar is not None
                        and getattr(self, "_media_overlay_texture_base_key", None)
                        == bar_base_key
                    )
                    if (
                        hover_only
                        and now
                        - getattr(self, "_media_overlay_bar_redraw_at", 0.0)
                        < MEDIA_BAR_HOVER_REDRAW_INTERVAL_S
                    ):
                        pass
                    else:
                        cached_bar = build_media_bar_rgba(
                            media_state,
                            width=MEDIA_BAR_TEXTURE_SIZE[0],
                            height=MEDIA_BAR_TEXTURE_SIZE[1],
                            hover=hover_visual,
                            hover_progress=hover_progress,
                            lang=language,
                            collapsed=not expanded,
                        )
                        self._tool_quad_texture_cache["media_bar"] = cached_bar
                        self._media_overlay_texture_key = bar_key
                        self._media_overlay_texture_base_key = bar_base_key
                        self._media_overlay_bar_redraw_at = now
                rgba = cached_bar
                matrix, size = self._media_overlay_matrix(browser=False)
            self._media_overlay_pose = self._overlay_pose_from_matrix(matrix)
            position, rotation = self._media_overlay_pose
            specs.append(
                (
                    "media_browser" if browser_visible else "media_bar",
                    rgba,
                    position,
                    size,
                    rotation,
                )
            )

        menu_handle = None
        if self._settings_menu.visible and self._settings_menu_pose is not None:
            menu_now = time.perf_counter()
            menu_rgba = self._tool_quad_texture_cache.get("settings_menu")
            if (
                menu_rgba is None
                or (
                    self._settings_menu.dirty
                    and menu_now - self._settings_menu_last_redraw >= 0.05
                )
            ):
                menu_rgba = build_settings_menu_rgba(
                    self._settings_menu,
                    self._settings_menu_values,
                    hover_key=self._settings_menu.hover_key,
                    lang=language,
                )
                self._tool_quad_texture_cache["settings_menu"] = menu_rgba
                self._tool_quad_texture_keys["settings_menu"] = (
                    "settings_menu", self._settings_menu.revision
                )
                self._settings_menu.dirty = False
                self._settings_menu_last_redraw = menu_now
            menu_position, menu_rotation = self._settings_menu_pose
            specs.append((
                "settings_menu", menu_rgba, menu_position,
                SETTINGS_MENU_WORLD_SIZE, menu_rotation
            ))
            menu_handle = self._settings_menu_handle_spec()
            if menu_handle is not None:
                specs.append(menu_handle)

            specs.extend(self._laser_beam_overlay_specs(self._laser_beam_texture()))

            cursor_rgba = self._tool_quad_texture_cache.get("laser_cursor")
            if cursor_rgba is None:
                cursor_rgba = build_cursor_rgba(64)
                self._tool_quad_texture_cache["laser_cursor"] = cursor_rgba
                self._tool_quad_texture_keys["laser_cursor"] = ("legacy_cursor_ring", 64)
            specs.extend(self._settings_menu_cursor_overlay_specs(cursor_rgba, head))

        if not self._settings_menu.visible:
            cursor_rgba = self._tool_quad_texture_cache.get("laser_cursor")
            if cursor_rgba is None:
                cursor_rgba = build_cursor_rgba(64)
                self._tool_quad_texture_cache["laser_cursor"] = cursor_rgba
                self._tool_quad_texture_keys["laser_cursor"] = ("legacy_cursor_ring", 64)
            specs.extend(self._cursor_overlay_specs(cursor_rgba, screen_pose, head))

        if self._vulkan_controller_proxy_enabled:
            controller_callouts = [
                spec for spec in specs if spec[0] == "controller_proxy_callout"
            ]
            specs = [
                spec for spec in specs if spec[0] != "controller_proxy_callout"
            ] + controller_callouts
        specs_ready = time.perf_counter()
        if self._tool_quads_dead:
            return []
        specs = self._filter_tool_quad_specs_for_runtime(specs)
        if not specs:
            return []
        layers = []
        accepted_specs = []
        foreground = []
        foreground_order = {"screen_crop_handles": 1}
        if screen_osd_active:
            foreground_order["screen_osd"] = 0
        foreground_order.update(
            (key, 2) for key, hit in zip(_WINDOW_CURSOR_QUAD_KEYS, self._window_cursor_hits)
            if hit is not None or menu_handle is not None
        )
        for spec in specs:
            try:
                layer = self._upload_tool_quad(*spec)
            except Exception as exc:
                # VDXR reports RuntimeFailureError from
                # xrEnumerateSwapchainImages after a failed mid-frame
                # allocation. Optional overlays must not end the XR frame or
                # repeat the failing call forever.
                self._tool_quads_dead = True
                print(
                    "[OpenXRViewer] tool-quad swapchain failed; disabling "
                    f"overlays for this session ({type(exc).__name__}: {exc})",
                    flush=True,
                )
                break
            if layer is not None:
                entry = self._overlay_quad_entries.get(spec[0])
                source = None
                content_size = None
                if entry is not None and entry.get("image_index") is not None:
                    image_index = int(entry["image_index"])
                    resources = entry.get("resources") or ()
                    if 0 <= image_index < len(resources):
                        source = resources[image_index]
                        content_size = tuple(
                            entry.get("content_size") or entry.get("size") or (0, 0)
                        )
                preview_spec = (*spec, source, content_size)
                submitted = [item for item in layer if item is not None] if isinstance(layer, list) else [layer]
                rank = foreground_order.get(spec[0])
                if rank is not None:
                    foreground.append((rank, submitted, preview_spec))
                else:
                    layers.extend(submitted)
                    accepted_specs.append(preview_spec)
        foreground.sort(key=lambda item: item[0])
        regular_count = len(layers)
        for _, submitted, preview_spec in foreground:
            layers.extend(submitted)
            accepted_specs.append(preview_spec)
        self._foreground_quad_count = len(layers) - regular_count
        self._last_tool_quad_preview_specs = accepted_specs
        if self._on_breakdown_add_time is not None:
            self._on_breakdown_add_time(
                "openxr_quad_upload", time.perf_counter() - specs_ready
            )
        return layers

    def _cache_head_position(self, views: list[Any]) -> None:
        if len(views) < 2:
            self._head_position_w = None
            self._head_forward_w = None
            self._head_model_matrix = None
            self._head_fovs = ()
            return
        self._head_fovs = (getattr(views[0], "fov", None), getattr(views[1], "fov", None))
        eye_positions = [
            np.asarray(
                (view.pose.position.x, view.pose.position.y, view.pose.position.z),
                dtype=np.float64,
            )
            for view in views[:2]
        ]
        self._head_position_w = (eye_positions[0] + eye_positions[1]) * 0.5
        head_matrix = _xr_view_pose_to_model_mat4(views[0].pose)
        self._head_model_matrix = np.asarray(head_matrix, dtype=np.float64)
        self._head_forward_w = -head_matrix[:3, 2].astype(np.float64)
        if self._head_position_w is not None:
            self._initial_head_y = float(self._head_position_w[1])

    def _report_profile_alignment(self) -> None:
        """Log the calibrated head pose against the authored GLB-local target once."""
        if self._profile_alignment_logged:
            return
        if not self._profile_space_applied:
            return
        if self._profile_head_transform is None or self._head_position_w is None:
            return
        target = np.asarray(self._profile_head_transform[:3, 3], dtype=np.float64)
        actual = np.asarray(self._head_position_w, dtype=np.float64)
        delta = actual - target
        self._profile_alignment_logged = True
        print(
            "[OpenXRViewer] profile head alignment: "
            f"target_glb=({target[0]:.3f},{target[1]:.3f},{target[2]:.3f}) "
            f"actual_xr=({actual[0]:.3f},{actual[1]:.3f},{actual[2]:.3f}) "
            f"delta=({delta[0]:+.3f},{delta[1]:+.3f},{delta[2]:+.3f}) "
            f"reference_space={getattr(self._reference_space_type, 'name', self._reference_space_type)}",
            flush=True,
        )

    def _screen_pose_in_front_of_head(self, screen_pose):
        if (
            screen_pose is None
            or self._head_position_w is None
            or self._head_forward_w is None
        ):
            return screen_pose
        try:
            position, width, height, _rotation = screen_pose
            position = np.asarray(position, dtype=np.float64)
            head = np.asarray(self._head_position_w, dtype=np.float64)
            forward = np.asarray(self._head_forward_w, dtype=np.float64)
        except (TypeError, ValueError):
            return screen_pose
        if (
            position.shape != (3,)
            or head.shape != (3,)
            or forward.shape != (3,)
            or not np.all(np.isfinite(position))
            or not np.all(np.isfinite(head))
            or not np.all(np.isfinite(forward))
        ):
            return screen_pose

        frustum = view_rect(self._head_fovs)
        if frustum is not None and self._head_model_matrix is not None:
            pose = euler_to_mat4(*(math.radians(value) for value in _rotation)).astype(np.float64)
            pose[:3, 3] = position
            recalled = recall_panel(self._head_panel_view_matrix(), frustum, pose, (width, height))
            if recalled is pose:
                return screen_pose
            radial = recalled[:3, 3] - head
            dx, dy, dz = radial / np.linalg.norm(radial)
            rotation = (
                math.degrees(math.atan2(-float(dx), -float(dz))),
                math.degrees(math.asin(max(-1.0, min(1.0, float(dy))))),
                _rotation[2],
            )
            return tuple(map(float, recalled[:3, 3])), width, height, rotation

        forward_xz = forward[[0, 2]].copy()
        forward_length = float(np.linalg.norm(forward_xz))
        if not np.isfinite(forward_length) or forward_length <= 1e-4:
            forward_xz = np.asarray((0.0, -1.0), dtype=np.float64)
        else:
            forward_xz /= forward_length
        offset_xz = position[[0, 2]] - head[[0, 2]]
        forward_distance = float(np.dot(offset_xz, forward_xz))
        if np.isfinite(forward_distance) and forward_distance > 0.05:
            return screen_pose

        distance = float(np.linalg.norm(offset_xz))
        if not np.isfinite(distance) or distance < 0.25 or distance > 50.0:
            try:
                distance = float(self._shortcut_screen_presets[5][2])
            except (IndexError, TypeError, ValueError):
                distance = 2.5
            distance = max(0.25, distance)
        fx, fz = (float(value) for value in forward_xz)
        yaw = math.degrees(math.atan2(-fx, -fz))
        return (
            (
                float(head[0]) + fx * distance,
                float(head[1]),
                float(head[2]) + fz * distance,
            ),
            float(width),
            float(height),
            (yaw, 0.0, 0.0),
        )

    def _initialize_filament_screen_from_head(self) -> None:
        """Initialize a screen pose and repair stale positions behind the head."""
        if (
            self._filament_screen_head_initialized
            or self._filament_screen is None
            or self._head_position_w is None
            or self._head_forward_w is None
        ):
            return
        if not self._filament_screen_profile_authored:
            self._shortcut_screen_preset_index = 5
            self._apply_shortcut_screen_preset(5)
            self._filament_screen_initial = self._filament_screen
            self._apply_persisted_screen_state()
        elif self._filament_screen_initial is None:
            self._filament_screen_initial = self._filament_screen

        if self._filament_screen_initial is not None:
            self._filament_screen_initial = self._screen_pose_in_front_of_head(
                self._filament_screen_initial
            )
        current_screen = self._filament_screen
        front_screen = self._screen_pose_in_front_of_head(current_screen)
        if front_screen is not current_screen:
            self._filament_screen = front_screen
            self._persist_screen_state(force=True)
            print(
                "[OpenXRViewer] Recentered initial screen in front of the headset",
                flush=True,
            )
        if self._filament_screen_last_persisted_signature is None:
            self._filament_screen_last_persisted_signature = self._screen_state_signature()
        self._filament_screen_head_initialized = True

    def _controller_guide_geometry(self):
        """Return the world-space panel geometry for the Projection Layer guide."""
        if self._grip_mat_r is None or self._head_position_w is None:
            self._report_controller_guide_state(
                "geometry", "tracking unavailable", "right grip or head pose missing"
            )
            return None
        grip = np.asarray(self._grip_mat_r, dtype=np.float64)
        head_position = np.asarray(self._head_position_w, dtype=np.float64)
        if (
            grip.shape != (4, 4)
            or head_position.shape != (3,)
            or not np.all(np.isfinite(grip))
            or not np.all(np.isfinite(head_position))
        ):
            self._report_controller_guide_state(
                "geometry", "invalid pose", "expected finite 4x4 grip and 3D head poses"
            )
            return None
        controller_position = grip[:3, 3]
        to_head = head_position - controller_position
        distance = float(np.linalg.norm(to_head))
        if not np.isfinite(distance) or distance <= 1e-6:
            self._report_controller_guide_state(
                "geometry", "invalid distance", f"distance={distance!r}m"
            )
            return None
        if distance > self.config.controller_guide_max_distance:
            self._report_controller_guide_state(
                "geometry", "beyond range",
                f"distance={distance:.2f}m limit={self.config.controller_guide_max_distance:.2f}m",
            )
            return None

        def normalized(vector):
            vector = np.asarray(vector, dtype=np.float64)
            return vector / max(float(np.linalg.norm(vector)), 1e-6)

        button_position = self._controller_b_button_world_position()
        if button_position is None:
            button_position = controller_position
        forward = normalized(head_position - button_position)
        world_up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        right_vector = np.cross(world_up, forward)
        if float(np.linalg.norm(right_vector)) <= 1e-6:
            controller_right = grip[:3, 0]
            right_vector = controller_right - forward * float(np.dot(controller_right, forward))
        if float(np.linalg.norm(right_vector)) <= 1e-6:
            fallback_axis = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
            if abs(float(np.dot(fallback_axis, forward))) > 0.95:
                fallback_axis = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            right_vector = fallback_axis - forward * float(np.dot(fallback_axis, forward))
        right = normalized(right_vector)
        up = normalized(np.cross(forward, right))

        # Keep the Quad head-facing while solving its center from the B button
        # world position and the callout endpoint's local texture coordinate.
        endpoint_x = (540.0 / 1024.0 - 0.5) * 0.34
        endpoint_y = (0.5 - 300.0 / 768.0) * 0.255
        panel_position = (
            button_position
            - right * endpoint_x
            - up * endpoint_y
            + forward * 0.006
        )
        basis = np.column_stack((right, up, forward))
        if not np.all(np.isfinite(basis)):
            self._report_controller_guide_state(
                "geometry", "invalid geometry", "non-finite guide basis"
            )
            return None
        self._report_controller_guide_state(
            "geometry", "visible",
            f"distance={distance:.2f}m limit={self.config.controller_guide_max_distance:.2f}m",
        )
        return (
            tuple(float(value) for value in panel_position),
            (0.34, 0.255),
            basis,
        )

    def _controller_guide_pose(self):
        """Return the legacy pose representation used by geometry tests."""
        geometry = self._controller_guide_geometry()
        if geometry is None:
            return None
        position, size, basis = geometry
        rotation = _mat3_to_quat_xyzw(basis)
        return (
            position,
            size,
            tuple(float(value) for value in rotation),
        )

    def _resolve_controller_b_button_local(
        self, *, force: bool = False
    ) -> np.ndarray | None:
        if force:
            controller_button_local_position.cache_clear()
            self._controller_b_button_local = None
            self._controller_b_button_resolved = False
        if self._vulkan_controller_proxy_enabled:
            self._controller_b_button_local = (
                np.asarray((0.040, 0.040, -0.040), dtype=np.float64)
            )
            self._controller_b_button_resolved = True
            return self._controller_b_button_local
        if self._controller_brand is None:
            self._controller_b_button_local = None
            self._controller_b_button_resolved = True
            return None
        if not self._controller_b_button_resolved:
            if self._controller_brand.right_glb is None:
                return None
            resolved = controller_button_local_position(
                str(self._controller_brand.right_glb), "b_button"
            )
            self._controller_b_button_local = (
                None if resolved is None else np.asarray(resolved, dtype=np.float64)
            )
            self._controller_b_button_resolved = True
        return self._controller_b_button_local

    def _controller_b_button_world_position(self):
        if self._grip_mat_r is None:
            return None
        button_local = self._resolve_controller_b_button_local()
        if button_local is None:
            return None

        model_matrix = np.asarray(self._grip_mat_r, dtype=np.float64)
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = np.asarray(
            self._controller_calibration_offset, dtype=np.float64
        )
        rotation = euler_to_mat4(
            0.0, math.radians(self._controller_calibration_rotation_deg), 0.0
        ).astype(np.float64)
        model_matrix = model_matrix @ rotation @ offset
        local = np.ones(4, dtype=np.float64)
        local[:3] = button_local
        return (model_matrix @ local)[:3]

    def _screen_fps_cylinder_layer(
        self,
        entry: dict[str, Any],
        width: int,
        height: int,
        position,
        size,
        *,
        eye_index: int | None = None,
        exterior: bool = False,
        sub_image_rect: tuple[int, int, int, int] | None = None,
    ):
        if not self._openxr_cylinder_supported or not self._screen_curved:
            return None
        screen = self._effective_filament_screen()
        if screen is None:
            return None
        _, screen_width, _, rotation = screen
        half_angle = self._effective_screen_curve_half_angle()
        panel_width, panel_height = (float(value) for value in size)
        if (
            half_angle <= 1e-6
            or screen_width <= 0.0
            or panel_width <= 0.0
            or panel_height <= 0.0
        ):
            return None

        radius = float(screen_width) / (2.0 * half_angle)
        max_angle = 2.0 * math.pi - 1e-3 if exterior else 2.0 * half_angle
        central_angle = min(panel_width / radius, max_angle)
        if not math.isfinite(radius) or not math.isfinite(central_angle) or central_angle <= 1e-6:
            return None

        screen_pose = euler_to_mat4(*(math.radians(value) for value in rotation)).astype(np.float64)
        flat_position = np.asarray(position, dtype=np.float64)
        # XrCompositionLayerCylinderKHR::pose is the cylinder's view center,
        # not a point on the curved surface. Moving the axis one radius along
        # the flat screen normal keeps the visible arc center exactly aligned
        # with the legacy Quad/projection screen at zero yaw. This matches the
        # composition model used by Khronos implementations and preserves the
        # existing seat/screen compensation.
        surface_normal = screen_pose[:3, 2].astype(np.float64)
        normal_norm = float(np.linalg.norm(surface_normal))
        if normal_norm <= 1e-9:
            return None
        surface_normal /= normal_norm
        pose_matrix = np.eye(4, dtype=np.float64)
        pose_matrix[:3, :3] = screen_pose[:3, :3]
        pose_matrix[:3, 3] = flat_position + surface_normal * (radius + 0.003)
        pose_position, pose_rotation = self._overlay_pose_from_matrix(pose_matrix)
        qx, qy, qz, qw = pose_rotation
        arc_width = radius * central_angle
        eye_visibility = (
            self.xr.EyeVisibility.BOTH
            if eye_index is None
            else (
                self.xr.EyeVisibility.LEFT
                if int(eye_index) == 0
                else self.xr.EyeVisibility.RIGHT
            )
        )
        x, y, span_x, span_y = sub_image_rect or (0, 0, width, height)
        return self.xr.CompositionLayerCylinderKHR(
            layer_flags=(
                self.xr.CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT
                | self.xr.CompositionLayerFlags.UNPREMULTIPLIED_ALPHA_BIT
            ),
            space=self.reference_space,
            eye_visibility=eye_visibility,
            sub_image=self.xr.SwapchainSubImage(
                swapchain=entry["swapchain"],
                image_rect=self.xr.Rect2Di(
                    offset=self.xr.Offset2Di(x=x, y=y),
                    extent=self.xr.Extent2Di(width=span_x, height=span_y),
                ),
                image_array_index=0,
            ),
            pose=self.xr.Posef(
                orientation=self.xr.Quaternionf(x=qx, y=qy, z=qz, w=qw),
                position=self.xr.Vector3f(
                    x=float(pose_position[0]),
                    y=float(pose_position[1]),
                    z=float(pose_position[2]),
                ),
            ),
            radius=radius,
            central_angle=central_angle,
            aspect_ratio=arc_width / panel_height,
        )

    def _make_tool_quad_layer(
        self, entry: dict[str, Any], width: int, height: int,
        position, size, rotation, *, key: str | None = None,
        sub_image_rect: tuple[int, int, int, int] | None = None,
    ):
        # Keyboard poses carry a quaternion; only screen handles follow the cylinder.
        if key == "screen_crop_handles" and self._screen_curved and len(rotation) == 3:
            cylinder = self._screen_fps_cylinder_layer(
                entry, width, height, position, size, exterior=True, sub_image_rect=sub_image_rect,
            )
            if cylinder is not None:
                return cylinder
        if key == "screen_fps" and self._screen_curved:
            # Rebuild the panel from the current screen dimensions each frame;
            # tangent quads preserve the curve while following live resizing.
            segmented_layers = self._screen_fps_segmented_quad_layers(
                entry, width, height, position, size
            )
            if segmented_layers:
                return segmented_layers
        if len(rotation) == 4:
            qx, qy, qz, qw = (float(value) for value in rotation)
        else:
            qx, qy, qz, qw = _euler_degrees_to_quaternion(rotation)
        if sub_image_rect is None:
            rect_x, rect_y, rect_width, rect_height = 0, 0, width, height
        else:
            rect_x, rect_y, rect_width, rect_height = (
                int(value) for value in sub_image_rect
            )
        return self.xr.CompositionLayerQuad(
            layer_flags=(
                self.xr.CompositionLayerFlags.BLEND_TEXTURE_SOURCE_ALPHA_BIT
                | self.xr.CompositionLayerFlags.UNPREMULTIPLIED_ALPHA_BIT
            ),
            space=self.reference_space,
            eye_visibility=self.xr.EyeVisibility.BOTH,
            sub_image=self.xr.SwapchainSubImage(
                swapchain=entry["swapchain"],
                image_rect=self.xr.Rect2Di(
                    offset=self.xr.Offset2Di(x=rect_x, y=rect_y),
                    extent=self.xr.Extent2Di(width=rect_width, height=rect_height),
                ),
                image_array_index=0,
            ),
            pose=self.xr.Posef(
                orientation=self.xr.Quaternionf(x=qx, y=qy, z=qz, w=qw),
                position=self.xr.Vector3f(
                    x=float(position[0]), y=float(position[1]), z=float(position[2])
                ),
            ),
            size=self.xr.Extent2Df(width=float(size[0]), height=float(size[1])),
        )

    def _screen_fps_segmented_quad_layers(
        self,
        entry: dict[str, Any],
        width: int,
        height: int,
        position,
        size,
    ) -> list[Any]:
        screen = self._effective_filament_screen()
        if screen is None:
            return []
        screen_position, screen_width, _screen_height, _screen_rotation = screen
        half_angle = self._effective_screen_curve_half_angle()
        panel_width, panel_height = (float(value) for value in size)
        if (
            half_angle <= 1e-6
            or screen_width <= 0.0
            or panel_width <= 0.0
            or panel_height <= 0.0
        ):
            return []

        radius = float(screen_width) / (2.0 * half_angle)
        total_angle = min(panel_width / radius, 2.0 * half_angle)
        if not math.isfinite(radius) or not math.isfinite(total_angle) or total_angle <= 1e-6:
            return []
        segment_count = max(4, min(8, int(math.ceil(total_angle / 0.08))))
        screen_pose = self._filament_screen_pose_mat4()
        local_position = screen_pose[:3, :3].T @ (
            np.asarray(position, dtype=np.float64) - screen_pose[:3, 3]
        )
        theta_center = float(local_position[0]) / radius
        theta_start = max(
            -half_angle,
            min(half_angle - total_angle, theta_center - total_angle / 2.0),
        )
        layers = []
        for index in range(segment_count):
            x0 = index * width // segment_count
            x1 = (index + 1) * width // segment_count
            if x1 <= x0:
                continue
            theta0 = theta_start + total_angle * (x0 / width)
            theta1 = theta_start + total_angle * (x1 / width)
            delta = theta1 - theta0
            theta = (theta0 + theta1) / 2.0
            tangent = np.asarray(
                (math.cos(theta), 0.0, math.sin(theta)), dtype=np.float64
            )
            up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
            normal = np.cross(tangent, up)
            sagitta = radius * (1.0 - math.cos(delta / 2.0))
            local_midpoint = np.asarray(
                (
                    radius * math.sin(theta),
                    float(local_position[1]),
                    radius * (1.0 - math.cos(theta)),
                ),
                dtype=np.float64,
            ) + normal * (sagitta + 0.003)
            pose_matrix = np.eye(4, dtype=np.float64)
            pose_matrix[:3, :3] = screen_pose[:3, :3] @ np.column_stack(
                (tangent, up, normal)
            )
            pose_matrix[:3, 3] = (
                np.asarray(screen_position, dtype=np.float64)
                + screen_pose[:3, :3] @ local_midpoint
            )
            segment_position, segment_rotation = self._overlay_pose_from_matrix(
                pose_matrix
            )
            segment_width = 2.0 * radius * math.sin(delta / 2.0)
            layers.append(
                self._make_tool_quad_layer(
                    entry,
                    width,
                    height,
                    segment_position,
                    (segment_width, panel_height),
                    segment_rotation,
                    key="screen_fps_segment",
                    sub_image_rect=(x0, 0, x1 - x0, height),
                )
            )
        if layers and not self._fps_curve_mode_logged:
            print(
                "[OpenXRViewer] Curved FPS overlay uses "
                f"{len(layers)} resize-aware tangent quad segments",
                flush=True,
            )
            self._fps_curve_mode_logged = True
        return layers

    def _upload_msdf_tool_quad(self, key, request, position, size, rotation):
        renderer = self._vulkan_msdf_quad_renderer
        if renderer is None:
            raise RuntimeError("Vulkan MSDF Quad renderer is unavailable")
        height, width = int(request.height), int(request.width)
        format_value = self._tool_quad_format()
        if not renderer.supports_destination_format(format_value):
            self._tool_quads_dead = True
            print(
                "[OpenXRViewer] GPU MSDF overlay format is unsupported; "
                "disabling tool quads for this session",
                flush=True,
            )
            return None
        entry = self._overlay_quad_entries.get(key)
        if entry is None or (
            not entry.get("pooled", False)
            and (
                entry["size"] != (width, height)
                or entry.get("format") != format_value
            )
        ) or (
            entry is not None
            and entry.get("pooled", False)
            and (width > entry["size"][0] or height > entry["size"][1])
        ):
            if entry is not None:
                self._destroy_tool_quad_entry(entry)
            swapchain = None
            try:
                swapchain = self.xr.create_swapchain(
                    self.session,
                    self.xr.SwapchainCreateInfo(
                        usage_flags=(
                            self.xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
                            | self.xr.SwapchainUsageFlags.SAMPLED_BIT
                            | self.xr.SwapchainUsageFlags.TRANSFER_DST_BIT
                        ),
                        format=format_value,
                        sample_count=1,
                        width=width,
                        height=height,
                        face_count=1,
                        array_size=1,
                        mip_count=1,
                    ),
                )
                images = list(self.xr.enumerate_swapchain_images(
                    swapchain, self.xr.SwapchainImageVulkan2KHR
                ))
            except Exception:
                if swapchain is not None:
                    try:
                        self.xr.destroy_swapchain(swapchain)
                    except Exception:
                        pass
                raise
            entry = {
                "swapchain": swapchain,
                "size": (width, height),
                "format": format_value,
                "resources": self._register_swapchain_images(
                    images, width, height, format_value
                ),
                "staging": None,
                "image_index": None,
                "content": None,
                "pooled": False,
                "content_size": None,
            }
            self._overlay_quad_entries[key] = entry
        render_width, render_height = entry["size"]
        if entry.get("content") is not request or entry.get("image_index") is None:
            try:
                rendered = renderer.render(
                    request, destination_format=int(entry["format"])
                )
            except Exception as exc:
                self._tool_quads_dead = True
                print(
                    "[OpenXRViewer] GPU MSDF render failed; disabling tool "
                    f"quads for this session ({type(exc).__name__}: {exc})",
                    flush=True,
                )
                return None
            with _acquired_swapchain_image(
                self.xr,
                _EyeSwapchain(
                    entry["swapchain"], [], render_width, render_height,
                    entry["resources"],
                ),
            ) as image_index:
                destination_rect = None
                if (render_width, render_height) != (width, height):
                    destination_rect = (0, 0, width, height)
                timeline = self.vulkan.copy_image(
                    rendered,
                    entry["resources"][image_index],
                    destination_rect=destination_rect,
                )
                renderer.notify_copy_timeline(timeline)
                entry["image_index"] = image_index
            entry["content"] = request
            entry["content_size"] = (width, height)
        # Pooled swapchains may be larger than the populated content. Sample
        # only the rendered sub-rectangle so the compositor does not stretch
        # unused rows into the visible quad.
        sub_image_rect = (
            (0, 0, int(width), int(height))
            if (int(width), int(height)) != (int(render_width), int(render_height))
            else None
        )
        return self._make_tool_quad_layer(
            entry, width, height, position, size, rotation, key=key,
            sub_image_rect=sub_image_rect,
        )

    def _destroy_tool_quad_entry(self, entry: dict[str, Any]) -> None:
        staging = entry.get("staging")
        if staging is not None:
            staging.close()
        for resource in reversed(entry.get("resources", ())):
            self.vulkan.unregister_external_image(resource)
        self.xr.destroy_swapchain(entry["swapchain"])

    def _upload_tool_quad(self, key, rgba, position, size, rotation):
        if isinstance(rgba, VulkanMsdfQuadRequest):
            return self._upload_msdf_tool_quad(key, rgba, position, size, rotation)
        height, width = int(rgba.shape[0]), int(rgba.shape[1])
        format_value = self._tool_quad_format()
        entry = self._overlay_quad_entries.get(key)
        if entry is None or (
            not entry.get("pooled", False)
            and (
                entry["size"] != (width, height)
                or entry.get("format") != format_value
            )
        ) or (
            entry is not None
            and entry.get("pooled", False)
            and (width > entry["size"][0] or height > entry["size"][1])
        ):
            if entry is not None:
                self._destroy_tool_quad_entry(entry)
            swapchain = None
            try:
                swapchain = self.xr.create_swapchain(
                    self.session,
                    self.xr.SwapchainCreateInfo(
                        usage_flags=(
                            self.xr.SwapchainUsageFlags.COLOR_ATTACHMENT_BIT
                            | self.xr.SwapchainUsageFlags.SAMPLED_BIT
                            | self.xr.SwapchainUsageFlags.TRANSFER_DST_BIT
                        ),
                        format=format_value, sample_count=1,
                        width=width, height=height, face_count=1,
                        array_size=1, mip_count=1,
                    ),
                )
                images = list(self.xr.enumerate_swapchain_images(
                    swapchain, self.xr.SwapchainImageVulkan2KHR
                ))
            except Exception:
                if swapchain is not None:
                    try:
                        self.xr.destroy_swapchain(swapchain)
                    except Exception:
                        pass
                raise
            entry = {
                "swapchain": swapchain,
                "size": (width, height),
                "format": format_value,
                "resources": self._register_swapchain_images(
                    images, width, height, format_value
                ),
                "staging": None,
                "image_index": None,
                "content": None,
                "pooled": False,
                "content_size": None,
            }
            self._overlay_quad_entries[key] = entry
        render_width, render_height = entry["size"]
        if width > render_width or height > render_height:
            raise ValueError(
                f"tool-quad content {width}x{height} exceeds pool "
                f"{render_width}x{render_height}"
            )
        if entry.get("staging") is None or entry.get("staging_size") != (width, height):
            if entry.get("staging") is not None:
                entry["staging"].close()
            entry["staging"] = VulkanHostImage(
                self.vulkan, width, height,
                format=format_value, label=f"overlay-{key}",
            )
            entry["staging_size"] = (width, height)
        if entry.get("content") is not rgba or entry.get("image_index") is None:
            entry["staging"].upload(rgba)
            with _acquired_swapchain_image(
                self.xr,
                _EyeSwapchain(
                    entry["swapchain"], [], render_width, render_height,
                    entry["resources"],
                ),
            ) as image_index:
                destination_rect = None
                if (width, height) != (render_width, render_height):
                    destination_rect = (0, 0, width, height)
                self.vulkan.copy_image(
                    entry["staging"].resource,
                    entry["resources"][image_index],
                    destination_rect=destination_rect,
                )
                entry["image_index"] = image_index
            entry["content"] = rgba
            entry["content_size"] = (width, height)
        # Pooled canvases can be taller or wider than their content (the
        # settings menu is 1024x832 in a 1024x1024 pool, and the media browser
        # is 1600x1200 in a 1600x1200 pool). Sample only the populated sub-rect
        # so the UI keeps its aspect and ray hits stay aligned with it.
        sub_image_rect = (
            (0, 0, int(width), int(height))
            if (int(width), int(height)) != (int(render_width), int(render_height))
            else None
        )
        return self._make_tool_quad_layer(
            entry, width, height, position, size, rotation, key=key,
            sub_image_rect=sub_image_rect,
        )

    def _tool_quad_format(self) -> int:
        if self._tool_quad_swapchain_format is None:
            formats = self.xr.enumerate_swapchain_formats(self.session)
            self._tool_quad_swapchain_format = _select_swapchain_format(
                self.vulkan.vk, list(formats), "srgb"
            )
        return int(self._tool_quad_swapchain_format)


def _xr_view_pose_to_model_mat4(pose: Any) -> np.ndarray:
    matrix = _xr_quat_to_mat4(pose.orientation).astype(np.float32)
    matrix[:3, 3] = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    return matrix


def _euler_degrees_to_quaternion(rotation: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Convert legacy profile yaw/pitch/roll degrees to OpenXR xyzw."""
    yaw, pitch, roll = (
        math.radians(float(value)) for value in rotation[:3]
    )
    matrix = euler_to_mat4(yaw, pitch, roll)
    return tuple(float(value) for value in _mat3_to_quat_xyzw(matrix[:3, :3]))


def _update_filament_camera(
    bridge: Any,
    view: Any,
    *,
    near_plane: float = 0.05,
    far_plane: float = 1000.0,
) -> None:
    pose = view.pose
    rotation = _xr_quat_to_mat4(pose.orientation)[:3, :3]
    position = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    forward = rotation @ (0.0, 0.0, -1.0)
    up = rotation @ (0.0, 1.0, 0.0)
    center = tuple(position[index] + float(forward[index]) for index in range(3))
    bridge.set_camera_look_at(position, center, tuple(float(value) for value in up))

    fov = view.fov
    left = math.tan(float(fov.angle_left)) * near_plane
    right = math.tan(float(fov.angle_right)) * near_plane
    bottom = math.tan(float(fov.angle_down)) * near_plane
    top = math.tan(float(fov.angle_up)) * near_plane
    if hasattr(bridge, "set_camera_projection_frustum"):
        bridge.set_camera_projection_frustum(
            left, right, bottom, top,
            near_plane=near_plane,
            far_plane=far_plane,
        )
        return
    horizontal = max(0.01, abs(float(fov.angle_right) - float(fov.angle_left)))
    vertical = max(0.01, abs(float(fov.angle_up) - float(fov.angle_down)))
    aspect = math.tan(horizontal * 0.5) / max(math.tan(vertical * 0.5), 1e-6)
    bridge.set_camera_projection(
        math.degrees(vertical),
        aspect,
        near_plane=near_plane,
        far_plane=far_plane,
    )


def _update_filament_stereo_camera(
    bridge: Any,
    views: list[Any],
    *,
    near_plane: float = 0.05,
    far_plane: float = 1000.0,
) -> None:
    eye_models = [
        _xr_view_pose_to_model_mat4(view.pose) for view in views[:2]
    ]
    head_model = eye_models[0].copy()
    head_model[:3, 3] = 0.5 * (
        eye_models[0][:3, 3] + eye_models[1][:3, 3]
    )
    head_inverse = np.linalg.inv(head_model).astype(np.float32)
    position = tuple(float(value) for value in head_model[:3, 3])
    forward = head_model[:3, :3] @ (0.0, 0.0, -1.0)
    up = head_model[:3, :3] @ (0.0, 1.0, 0.0)
    center = tuple(position[index] + float(forward[index]) for index in range(3))
    bridge.set_camera_look_at(
        position, center, tuple(float(value) for value in up)
    )

    matrices: list[float] = []
    frustums: list[float] = []
    for view, eye_model in zip(views[:2], eye_models):
        matrices.extend(
            float(value)
            for value in (head_inverse @ eye_model).reshape(-1, order="F")
        )
        fov = view.fov
        frustums.extend(
            (
                math.tan(float(fov.angle_left)) * near_plane,
                math.tan(float(fov.angle_right)) * near_plane,
                math.tan(float(fov.angle_down)) * near_plane,
                math.tan(float(fov.angle_up)) * near_plane,
            )
        )
    bridge.set_stereo_camera(
        matrices,
        frustums,
        near_plane=near_plane,
        far_plane=far_plane,
    )


def _import_openxr() -> Any:
    try:
        import xr
    except (ImportError, OSError) as exc:
        raise OpenXrVulkanUnavailableError(
            "pyopenxr or the OpenXR loader is unavailable"
        ) from exc
    return xr


def _get_vulkan_graphics_requirements2(
    xr: Any, instance: Any, system_id: Any
) -> Any:
    function = ctypes.cast(
        xr.get_instance_proc_addr(
            instance.instance, "xrGetVulkanGraphicsRequirements2KHR"
        ),
        xr.platform.PFN_xrGetVulkanGraphicsRequirements2KHR,
    )
    requirements = xr.GraphicsRequirementsVulkan2KHR()
    result = xr.check_result(function(instance, system_id, ctypes.byref(requirements)))
    if result.is_exception():
        raise result
    return requirements


def _select_vulkan_api_version(requirements: Any, requested: int) -> int:
    minimum = make_vulkan_version(
        requirements.min_api_version_supported.major,
        requirements.min_api_version_supported.minor,
        requirements.min_api_version_supported.patch,
    )
    maximum = make_vulkan_version(
        requirements.max_api_version_supported.major,
        requirements.max_api_version_supported.minor,
        requirements.max_api_version_supported.patch,
    )
    if minimum > maximum:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime returned an invalid Vulkan API version range"
        )
    if maximum < MIN_VULKAN_API_VERSION:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime does not support the required Vulkan 1.2 minimum"
        )
    selected = max(minimum, min(int(requested), maximum))
    if selected < MIN_VULKAN_API_VERSION:
        raise OpenXrVulkanUnavailableError(
            "Negotiated Vulkan API version is below the required Vulkan 1.2 minimum"
        )
    return selected


def _select_swapchain_format(
    vk: Any, available_formats: list[int], color_mode: str = "srgb"
) -> int:
    mode = str(color_mode or "srgb").strip().lower()
    if mode not in {"srgb", "auto"}:
        raise ValueError(
            "OpenXR projection swapchain must use sRGB; "
            "linear UNORM output is not supported"
        )

    srgb = (
        vk.VK_FORMAT_R8G8B8A8_SRGB,
        vk.VK_FORMAT_B8G8R8A8_SRGB,
    )
    preferred = srgb
    for candidate in preferred:
        if int(candidate) in available_formats:
            return int(candidate)
    if available_formats:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime exposes no sRGB projection swapchain format; "
            "refusing a color-space-changing UNORM fallback"
        )
    if not available_formats:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime returned no swapchain formats"
        )
    return int(available_formats[0])


def _vulkan_format_name(vk: Any, value: int) -> str:
    names = {
        int(vk.VK_FORMAT_R8G8B8A8_SRGB): "R8G8B8A8_SRGB",
        int(vk.VK_FORMAT_B8G8R8A8_SRGB): "B8G8R8A8_SRGB",
        int(vk.VK_FORMAT_R8G8B8A8_UNORM): "R8G8B8A8_UNORM",
        int(vk.VK_FORMAT_B8G8R8A8_UNORM): "B8G8R8A8_UNORM",
    }
    return names.get(int(value), "runtime-preferred")


def _scaled_dimension(recommended: int, maximum: int, scale: float) -> int:
    return max(1, min(int(maximum), round(int(recommended) * float(scale))))


def _openxr_platform_module(xr: Any) -> Any:
    return importlib.import_module(xr.VulkanInstanceCreateInfoKHR.__module__)


def _load_vulkan_proc_addr(xr: Any) -> tuple[Any, Any]:
    if sys.platform == "win32":
        candidates = ["vulkan-1.dll"]
    elif sys.platform == "darwin":
        candidates = ["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"]
    else:
        candidates = ["libvulkan.so.1", "libvulkan.so"]
    discovered = ctypes.util.find_library("vulkan")
    if discovered:
        candidates.append(discovered)

    platform = _openxr_platform_module(xr)
    errors: list[str] = []
    for candidate in dict.fromkeys(candidates):
        try:
            loader = (
                ctypes.WinDLL(candidate)
                if sys.platform == "win32"
                else ctypes.CDLL(candidate)
            )
            function = ctypes.cast(
                loader.vkGetInstanceProcAddr, platform.PFN_vkGetInstanceProcAddr
            )
            return loader, function
        except (AttributeError, OSError) as exc:
            errors.append(f"{candidate}: {exc}")
    raise OpenXrVulkanUnavailableError(
        "Unable to load vkGetInstanceProcAddr: " + "; ".join(errors)
    )


def _cffi_struct_pointer(vk: Any, value: Any, ctypes_type: Any) -> Any:
    address = int(vk.ffi.cast("uintptr_t", vk.ffi.addressof(value)))
    return ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(ctypes_type))


def _ctypes_handle_to_cffi(vk: Any, type_name: str, handle: Any) -> Any:
    address = _ctypes_handle_address(handle)
    if not address:
        raise OpenXrVulkanUnavailableError(f"OpenXR returned a null {type_name}")
    return vk.ffi.cast(type_name, address)


def _ctypes_handle_address(handle: Any) -> int:
    return int(ctypes.cast(handle, ctypes.c_void_p).value or 0)


def _check_vulkan_result(result: Any, operation: str) -> None:
    value = int(result.value if hasattr(result, "value") else result)
    if value != 0:
        raise OpenXrVulkanUnavailableError(f"{operation} returned VkResult {value}")


def _decode_name(value: Any) -> str:
    if isinstance(value, bytes):
        return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return str(value)


@contextmanager
def _acquired_swapchain_image(xr: Any, eye: _EyeSwapchain):
    """Write only after ownership transfers; serialize access to the XR VkQueue."""
    context = getattr(eye.resources[0], "context", None) if eye.resources else None
    queue_lock = getattr(context, "_lock", nullcontext())
    with queue_lock:
        image_index = xr.acquire_swapchain_image(eye.handle)
    # xrWaitSwapchainImage does not access VkQueue. Keep the queue available
    # to the producer while waiting, and never write or release after timeout.
    xr.wait_swapchain_image(
        eye.handle,
        xr.SwapchainImageWaitInfo(timeout=xr.INFINITE_DURATION),
    )
    try:
        yield image_index
    finally:
        with queue_lock:
            xr.release_swapchain_image(eye.handle)


@contextmanager
def _acquired_swapchain_pair(xr: Any, eyes: tuple[_EyeSwapchain, _EyeSwapchain]):
    """Acquire both eye images first, then release the pair after submission."""
    context = (
        getattr(eyes[0].resources[0], "context", None)
        if eyes[0].resources
        else None
    )
    queue_lock = getattr(context, "_lock", nullcontext())
    acquired: list[tuple[_EyeSwapchain, int]] = []
    waited: list[_EyeSwapchain] = []
    try:
        for eye in eyes:
            with queue_lock:
                image_index = xr.acquire_swapchain_image(eye.handle)
            acquired.append((eye, image_index))
        for eye, _image_index in acquired:
            xr.wait_swapchain_image(
                eye.handle,
                xr.SwapchainImageWaitInfo(timeout=xr.INFINITE_DURATION),
            )
            waited.append(eye)
        yield tuple(image_index for _eye, image_index in acquired)
    finally:
        for eye in reversed(waited):
            with queue_lock:
                xr.release_swapchain_image(eye.handle)


def _xr_view_pose_to_model_mat4(pose: Any) -> np.ndarray:
    matrix = _xr_quat_to_mat4(pose.orientation).astype(np.float32)
    matrix[:3, 3] = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    return matrix


def _euler_degrees_to_quaternion(rotation: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Convert legacy profile yaw/pitch/roll degrees to OpenXR xyzw."""
    yaw, pitch, roll = (
        math.radians(float(value)) for value in rotation[:3]
    )
    matrix = euler_to_mat4(yaw, pitch, roll)
    return tuple(float(value) for value in _mat3_to_quat_xyzw(matrix[:3, :3]))


def _update_filament_camera(
    bridge: Any,
    view: Any,
    *,
    near_plane: float = 0.05,
    far_plane: float = 1000.0,
) -> None:
    pose = view.pose
    rotation = _xr_quat_to_mat4(pose.orientation)[:3, :3]
    position = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    forward = rotation @ (0.0, 0.0, -1.0)
    up = rotation @ (0.0, 1.0, 0.0)
    center = tuple(position[index] + float(forward[index]) for index in range(3))
    bridge.set_camera_look_at(position, center, tuple(float(value) for value in up))

    fov = view.fov
    left = math.tan(float(fov.angle_left)) * near_plane
    right = math.tan(float(fov.angle_right)) * near_plane
    bottom = math.tan(float(fov.angle_down)) * near_plane
    top = math.tan(float(fov.angle_up)) * near_plane
    if hasattr(bridge, "set_camera_projection_frustum"):
        bridge.set_camera_projection_frustum(
            left, right, bottom, top,
            near_plane=near_plane,
            far_plane=far_plane,
        )
        return
    horizontal = max(0.01, abs(float(fov.angle_right) - float(fov.angle_left)))
    vertical = max(0.01, abs(float(fov.angle_up) - float(fov.angle_down)))
    aspect = math.tan(horizontal * 0.5) / max(math.tan(vertical * 0.5), 1e-6)
    bridge.set_camera_projection(
        math.degrees(vertical),
        aspect,
        near_plane=near_plane,
        far_plane=far_plane,
    )


def _update_filament_stereo_camera(
    bridge: Any,
    views: list[Any],
    *,
    near_plane: float = 0.05,
    far_plane: float = 1000.0,
) -> None:
    eye_models = [
        _xr_view_pose_to_model_mat4(view.pose) for view in views[:2]
    ]
    head_model = eye_models[0].copy()
    head_model[:3, 3] = 0.5 * (
        eye_models[0][:3, 3] + eye_models[1][:3, 3]
    )
    head_inverse = np.linalg.inv(head_model).astype(np.float32)
    position = tuple(float(value) for value in head_model[:3, 3])
    forward = head_model[:3, :3] @ (0.0, 0.0, -1.0)
    up = head_model[:3, :3] @ (0.0, 1.0, 0.0)
    center = tuple(position[index] + float(forward[index]) for index in range(3))
    bridge.set_camera_look_at(
        position, center, tuple(float(value) for value in up)
    )

    matrices: list[float] = []
    frustums: list[float] = []
    for view, eye_model in zip(views[:2], eye_models):
        matrices.extend(
            float(value)
            for value in (head_inverse @ eye_model).reshape(-1, order="F")
        )
        fov = view.fov
        frustums.extend(
            (
                math.tan(float(fov.angle_left)) * near_plane,
                math.tan(float(fov.angle_right)) * near_plane,
                math.tan(float(fov.angle_down)) * near_plane,
                math.tan(float(fov.angle_up)) * near_plane,
            )
        )
    bridge.set_stereo_camera(
        matrices,
        frustums,
        near_plane=near_plane,
        far_plane=far_plane,
    )


def _import_openxr() -> Any:
    try:
        import xr
    except (ImportError, OSError) as exc:
        raise OpenXrVulkanUnavailableError(
            "pyopenxr or the OpenXR loader is unavailable"
        ) from exc
    return xr


def _get_vulkan_graphics_requirements2(
    xr: Any, instance: Any, system_id: Any
) -> Any:
    function = ctypes.cast(
        xr.get_instance_proc_addr(
            instance.instance, "xrGetVulkanGraphicsRequirements2KHR"
        ),
        xr.platform.PFN_xrGetVulkanGraphicsRequirements2KHR,
    )
    requirements = xr.GraphicsRequirementsVulkan2KHR()
    result = xr.check_result(function(instance, system_id, ctypes.byref(requirements)))
    if result.is_exception():
        raise result
    return requirements


def _select_vulkan_api_version(requirements: Any, requested: int) -> int:
    minimum = make_vulkan_version(
        requirements.min_api_version_supported.major,
        requirements.min_api_version_supported.minor,
        requirements.min_api_version_supported.patch,
    )
    maximum = make_vulkan_version(
        requirements.max_api_version_supported.major,
        requirements.max_api_version_supported.minor,
        requirements.max_api_version_supported.patch,
    )
    if minimum > maximum:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime returned an invalid Vulkan API version range"
        )
    if maximum < MIN_VULKAN_API_VERSION:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime does not support the required Vulkan 1.2 minimum"
        )
    selected = max(minimum, min(int(requested), maximum))
    if selected < MIN_VULKAN_API_VERSION:
        raise OpenXrVulkanUnavailableError(
            "Negotiated Vulkan API version is below the required Vulkan 1.2 minimum"
        )
    return selected


def _select_swapchain_format(
    vk: Any, available_formats: list[int], color_mode: str = "srgb"
) -> int:
    mode = str(color_mode or "srgb").strip().lower()
    if mode not in {"srgb", "auto"}:
        raise ValueError(
            "OpenXR projection swapchain must use sRGB; "
            "linear UNORM output is not supported"
        )

    srgb = (
        vk.VK_FORMAT_R8G8B8A8_SRGB,
        vk.VK_FORMAT_B8G8R8A8_SRGB,
    )
    preferred = srgb
    for candidate in preferred:
        if int(candidate) in available_formats:
            return int(candidate)
    if available_formats:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime exposes no sRGB projection swapchain format; "
            "refusing a color-space-changing UNORM fallback"
        )
    if not available_formats:
        raise OpenXrVulkanUnavailableError(
            "OpenXR runtime returned no swapchain formats"
        )
    return int(available_formats[0])


def _vulkan_format_name(vk: Any, value: int) -> str:
    names = {
        int(vk.VK_FORMAT_R8G8B8A8_SRGB): "R8G8B8A8_SRGB",
        int(vk.VK_FORMAT_B8G8R8A8_SRGB): "B8G8R8A8_SRGB",
        int(vk.VK_FORMAT_R8G8B8A8_UNORM): "R8G8B8A8_UNORM",
        int(vk.VK_FORMAT_B8G8R8A8_UNORM): "B8G8R8A8_UNORM",
    }
    return names.get(int(value), "runtime-preferred")


def _scaled_dimension(recommended: int, maximum: int, scale: float) -> int:
    return max(1, min(int(maximum), round(int(recommended) * float(scale))))


def _openxr_platform_module(xr: Any) -> Any:
    return importlib.import_module(xr.VulkanInstanceCreateInfoKHR.__module__)


def _load_vulkan_proc_addr(xr: Any) -> tuple[Any, Any]:
    if sys.platform == "win32":
        candidates = ["vulkan-1.dll"]
    elif sys.platform == "darwin":
        candidates = ["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"]
    else:
        candidates = ["libvulkan.so.1", "libvulkan.so"]
    discovered = ctypes.util.find_library("vulkan")
    if discovered:
        candidates.append(discovered)

    platform = _openxr_platform_module(xr)
    errors: list[str] = []
    for candidate in dict.fromkeys(candidates):
        try:
            loader = (
                ctypes.WinDLL(candidate)
                if sys.platform == "win32"
                else ctypes.CDLL(candidate)
            )
            function = ctypes.cast(
                loader.vkGetInstanceProcAddr, platform.PFN_vkGetInstanceProcAddr
            )
            return loader, function
        except (AttributeError, OSError) as exc:
            errors.append(f"{candidate}: {exc}")
    raise OpenXrVulkanUnavailableError(
        "Unable to load vkGetInstanceProcAddr: " + "; ".join(errors)
    )


def _cffi_struct_pointer(vk: Any, value: Any, ctypes_type: Any) -> Any:
    address = int(vk.ffi.cast("uintptr_t", vk.ffi.addressof(value)))
    return ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(ctypes_type))


def _ctypes_handle_to_cffi(vk: Any, type_name: str, handle: Any) -> Any:
    address = _ctypes_handle_address(handle)
    if not address:
        raise OpenXrVulkanUnavailableError(f"OpenXR returned a null {type_name}")
    return vk.ffi.cast(type_name, address)


def _ctypes_handle_address(handle: Any) -> int:
    return int(ctypes.cast(handle, ctypes.c_void_p).value or 0)


def _check_vulkan_result(result: Any, operation: str) -> None:
    value = int(result.value if hasattr(result, "value") else result)
    if value != 0:
        raise OpenXrVulkanUnavailableError(f"{operation} returned VkResult {value}")


def _decode_name(value: Any) -> str:
    if isinstance(value, bytes):
        return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return str(value)
