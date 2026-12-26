"""Native Vulkan local viewer for packed SBS frames.

The OpenXR presenter has its own projection swapchain.  Local Viewer uses this
separate GLFW/Vulkan swapchain and never creates an OpenGL context.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from media_ui import (
    MEDIA_BAR_HOVER_REDRAW_INTERVAL_S,
    MEDIA_BAR_TEXTURE_SIZE,
    MEDIA_BROWSER_LAYOUT_SIZE,
    MEDIA_BROWSER_TEXTURE_SIZE,
    MEDIA_POINTER_IDLE_SECONDS,
    BackgroundPanelPaint,
    MediaHoverAnimation,
    build_media_bar_rgba,
    build_media_browser_rgba,
    build_pointer_rgba,
    media_bar_hit,
    media_bar_rect_for_eye,
    media_bar_value_fraction,
    media_browser_font_scale,
    media_browser_hit,
    media_browser_rect_for_eye,
    media_browser_scroll_metrics,
    media_browser_scrollbar_offset,
    media_control_enabled,
    media_hover_visual_key,
)
from utils.display_info import resolve_glfw_monitor_index
from utils.queue_utils import (
    _release_item,
    media_frame_depth_ready_for_presentation,
)
from utils.sys_load import format_load_fields

from viewer.cuda_vulkan_interop import CudaVulkanImageImporter, bind_cuda_device_for_luid
from viewer.direct_sink import (
    DIRECT_SINK,
    direct_staging_enabled,
    native_pack_error_is_recoverable,
)
from viewer.source_pointer import (
    send_screen_pointer_click,
    send_screen_pointer_move,
    send_window_pointer_click,
    send_window_pointer_move,
    source_pointer_point,
)
from viewer.vulkan_context import _query_adapter_luid
from viewer.vulkan_fps_overlay import (
    VulkanFpsOverlay,
    build_fps_panel_rgba,
)
from viewer.vulkan_resources import (
    VulkanExportableBuffer,
    VulkanExportableImage,
    VulkanExportableSemaphore,
)
from viewer.window_control import (
    capture_cursor_snapshot,
    cursor_overlay_rects,
    cursor_screen_position,
    cursor_snapshot_key,
    hide_window_from_capture,
    pin_macos_viewer_window,
    set_window_mouse_passthrough,
    show_window_in_capture,
    update_native_cursor_suppression,
)

LOCAL_VIEWER_SOURCE_FORMAT = "VK_FORMAT_R8G8B8A8_SRGB"
LOCAL_VIEWER_SRGB_SURFACE_FORMATS = (
    "VK_FORMAT_R8G8B8A8_SRGB",
    "VK_FORMAT_B8G8R8A8_SRGB",
)
DIRECT_DISPLAY_INSTANCE_EXTENSIONS = (
    "VK_KHR_display",
    "VK_EXT_direct_mode_display",
)
DIRECT_DISPLAY_WIN32_DEVICE_EXTENSION = "VK_NV_acquire_winrt_display"
FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION = "VK_KHR_get_surface_capabilities2"
FULL_SCREEN_EXCLUSIVE_DEVICE_EXTENSION = "VK_EXT_full_screen_exclusive"
FIFO_LATEST_READY_DEVICE_EXTENSIONS = (
    "VK_KHR_present_mode_fifo_latest_ready",
    "VK_EXT_present_mode_fifo_latest_ready",
)
VK_PRESENT_MODE_FIFO_LATEST_READY = 1000361000
VK_EXT_METAL_OBJECTS = "VK_EXT_metal_objects"
VK_EXPORT_METAL_BUFFER_OBJECT = 0x00000004
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
LOCAL_VIEWER_ICON_PATH = Path(__file__).resolve().parents[1] / "icon2.ico"


class _VkExportMetalObjectCreateInfoEXT(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("exportObjectType", ctypes.c_int32),
    ]


class _VkExportMetalBufferInfoEXT(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
        ("memory", ctypes.c_uint64),
        ("mtlBuffer", ctypes.c_void_p),
    ]


class _VkExportMetalObjectsInfoEXT(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", ctypes.c_void_p),
    ]


def direct_display_capability(
    instance_extensions: Any,
    device_extensions: Any = (),
    *,
    platform: str = sys.platform,
) -> tuple[bool, tuple[str, ...]]:
    """Check raw-display requirements in the correct Vulkan extension scopes."""
    available_instance = set(instance_extensions)
    available_device = set(device_extensions)
    missing = [
        name
        for name in DIRECT_DISPLAY_INSTANCE_EXTENSIONS
        if name not in available_instance
    ]
    if (
        platform == "win32"
        and DIRECT_DISPLAY_WIN32_DEVICE_EXTENSION not in available_device
    ):
        missing.append(DIRECT_DISPLAY_WIN32_DEVICE_EXTENSION)
    return not missing, tuple(missing)


def full_screen_exclusive_capability(
    instance_extensions: Any,
    device_extensions: Any,
    *,
    platform: str = sys.platform,
) -> tuple[bool, tuple[str, ...]]:
    """Check the Win32 swapchain-exclusive prerequisites."""
    if platform != "win32":
        return False, ("Windows",)
    missing = []
    if FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION not in set(instance_extensions):
        missing.append(FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION)
    if FULL_SCREEN_EXCLUSIVE_DEVICE_EXTENSION not in set(device_extensions):
        missing.append(FULL_SCREEN_EXCLUSIVE_DEVICE_EXTENSION)
    return not missing, tuple(missing)


def should_request_full_screen_exclusive(
    fullscreen: bool,
    capture_compatible_fullscreen: bool,
) -> bool:
    return bool(fullscreen and not capture_compatible_fullscreen)


def choose_srgb_surface_format(formats: Any, vk: Any) -> tuple[Any, bool]:
    """Prefer an sRGB surface format for display-referred runtime frames."""
    for name in LOCAL_VIEWER_SRGB_SURFACE_FORMATS:
        value = getattr(vk, name)
        selected = next((item for item in formats if item.format == value), None)
        if selected is not None:
            return selected, True
    return formats[0], False


def _paint_media_browser(state: dict, **options) -> bytes:
    """Paint the browser panel; runs off the presentation thread."""
    return build_media_browser_rgba(
        state, width=MEDIA_BROWSER_TEXTURE_SIZE[0], height=MEDIA_BROWSER_TEXTURE_SIZE[1], **options
    ).tobytes()


def choose_present_mode(
    modes: Any,
    vk: Any,
    *,
    vsync: bool,
    full_screen_exclusive: bool,
    ordered: bool = False,
) -> Any:
    """Keep selected media frames FIFO; desktop content can favor latest-ready."""
    available = set(modes)
    if vsync:
        latest_ready = getattr(
            vk,
            "VK_PRESENT_MODE_FIFO_LATEST_READY_KHR",
            VK_PRESENT_MODE_FIFO_LATEST_READY,
        )
        if latest_ready in available and not ordered:
            return latest_ready
        return vk.VK_PRESENT_MODE_FIFO_KHR
    preferred = (
        vk.VK_PRESENT_MODE_IMMEDIATE_KHR
        if full_screen_exclusive
        else vk.VK_PRESENT_MODE_MAILBOX_KHR
    )
    if preferred in available:
        return preferred
    if not vsync and vk.VK_PRESENT_MODE_IMMEDIATE_KHR in available:
        return vk.VK_PRESENT_MODE_IMMEDIATE_KHR
    return vk.VK_PRESENT_MODE_FIFO_KHR


def _drain_pending_media_items(runtime_q: Any) -> tuple[Any, ...]:
    """Drain available realtime media results in queue order."""
    if bool(getattr(runtime_q, "_d2s_ordered", False)):
        return ()
    items = []
    while True:
        try:
            items.append(runtime_q.get_nowait())
        except queue.Empty:
            break
    return tuple(items)


def _resolve_media_presentation_deadline(metadata: Any, clock: Any) -> float | None:
    if not isinstance(metadata, dict):
        return None
    if isinstance(clock, dict) and clock.get("generation") == metadata.get("media_generation"):
        try:
            anchor_at = float(clock["anchor_at"])
            anchor_pts = float(clock["anchor_pts"])
            source_pts = float(metadata["source_pts"])
            deadline = anchor_at + source_pts - anchor_pts
        except (KeyError, TypeError, ValueError):
            deadline = None
        if deadline is not None and math.isfinite(deadline) and deadline > 0.0:
            metadata["media_presentation_deadline"] = deadline
    try:
        deadline = float(metadata.get("media_presentation_deadline"))
    except (TypeError, ValueError):
        return None
    return deadline if math.isfinite(deadline) and deadline > 0.0 else None


def is_exclusive_fullscreen_toggle(key: int, action: int, mods: int, glfw: Any) -> bool:
    return (
        key == glfw.KEY_ENTER
        and action == glfw.PRESS
        and bool(mods & glfw.MOD_ALT)
    )


def should_restore_persistent_fullscreen(
    fullscreen: bool, visible: bool, iconic: bool, topmost: bool
) -> bool:
    return bool(fullscreen and (not visible or iconic or not topmost))


def configure_taskbar_window_style(extended_style: int, *, show_taskbar_button: bool) -> int:
    """Return the Win32 extended style for the requested taskbar behavior."""
    style = int(extended_style)
    if show_taskbar_button:
        style &= ~WS_EX_TOOLWINDOW
        style |= WS_EX_APPWINDOW
    else:
        style |= WS_EX_TOOLWINDOW
        style &= ~WS_EX_APPWINDOW
    return style


def load_glfw_window_icons(icon_path: Path = LOCAL_VIEWER_ICON_PATH) -> tuple[Any, ...]:
    """Load useful ICO resolutions for GLFW's native window-icon API."""
    try:
        from PIL import Image

        with Image.open(icon_path) as icon:
            available_sizes = (
                icon.ico.sizes() if getattr(icon, "ico", None) is not None else {icon.size}
            )
            preferred_sizes = ((16, 16), (32, 32), (48, 48), (256, 256))
            return tuple(
                icon.ico.getimage(size).convert("RGBA")
                for size in preferred_sizes
                if size in available_sizes
            ) or (icon.convert("RGBA").copy(),)
    except Exception:
        return ()


def configure_glfw_taskbar_icon(
    glfw: Any,
    window: Any,
    *,
    show_taskbar_button: bool,
) -> bool:
    """Apply Desktop2Stereo's icon only to the LSFG-visible taskbar window."""
    if not show_taskbar_button:
        return False
    icons = load_glfw_window_icons()
    if not icons:
        return False
    try:
        glfw.set_window_icon(window, len(icons), icons)
    except Exception:
        return False
    return True


def configure_glfw_window_hints(
    glfw: Any,
    *,
    fullscreen: bool,
    initially_hidden: bool = False,
) -> None:
    """Reset process-global GLFW hints before creating each viewer window."""
    glfw.default_window_hints()
    glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
    glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
    glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
    glfw.window_hint(glfw.DECORATED, glfw.TRUE)
    glfw.window_hint(glfw.FLOATING, glfw.FALSE)
    if sys.platform == "darwin":
        # Same-monitor SBS is a non-activating accessory overlay. Let the
        # source application keep its fullscreen Space and focus.
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
    else:
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.TRUE)
    if (fullscreen or initially_hidden) and sys.platform == "win32":
        # Create the output hidden so the final taskbar style is applied before
        # Windows shows the fullscreen window.
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.FLOATING, glfw.TRUE)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)


FPS_REPORT_INTERVAL_SECONDS = 5.0


def present_fps_if_due(
    frames: int,
    elapsed: float,
    interval: float = FPS_REPORT_INTERVAL_SECONDS,
) -> float | None:
    if frames <= 0 or elapsed < interval:
        return None
    return frames / max(elapsed, 1e-6)


def display_refresh_warning_needed(
    refresh_hz: float,
    sbs_fps: float,
    minimum_refresh_hz: float = 60.0,
) -> bool:
    """Return whether the selected SBS display cannot show the produced rate."""
    refresh = float(refresh_hz)
    produced = float(sbs_fps)
    if refresh <= 0.0 or produced <= 0.0:
        return False
    return refresh + 3 < produced or refresh + 3 < minimum_refresh_hz


def capture_refresh_warning_needed(refresh_hz: float, capture_target: int) -> bool:
    """Return whether the input display is slower than adaptive capture."""
    refresh = float(refresh_hz)
    target = int(capture_target)
    if refresh <= 0.0 or target <= 0:
        return False
    return refresh + 0.5 < target


def fit_rect(source: tuple[int, int], target: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return an aspect-correct, centered destination rectangle."""
    sw, sh = source
    tw, th = target
    if min(sw, sh, tw, th) <= 0:
        return 0, 0, 0, 0
    scale = min(tw / sw, th / sh)
    width, height = max(1, round(sw * scale)), max(1, round(sh * scale))
    return (tw - width) // 2, (th - height) // 2, width, height


def normalize_display_fit_mode(value: Any) -> str:
    normalized = str(value or "contain").strip().casefold().replace("-", "_")
    aliases = {
        "contain": "contain",
        "complete": "contain",
        "fit": "contain",
        "keep ratio (complete)": "contain",
        "保持比例（完整）": "contain",
        "保持比例(完整)": "contain",
        "cover": "cover",
        "fill": "cover",
        "keep ratio (fill)": "cover",
        "保持比例（铺满）": "cover",
        "保持比例(铺满)": "cover",
        "stretch": "stretch",
        "stretch to fill": "stretch",
        "拉伸铺满": "stretch",
    }
    return aliases.get(normalized, "contain")


def _cover_crop_rect(
    source: tuple[int, int], target_aspect: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Return a centered source crop matching the requested aspect ratio."""
    sw, sh = source
    tw, th = target_aspect
    if min(sw, sh, tw, th) <= 0:
        return 0, 0, max(0, sw), max(0, sh)
    if sw * th > sh * tw:
        width = max(1, min(sw, round(sh * tw / th)))
        return (sw - width) // 2, 0, width, sh
    height = max(1, min(sh, round(sw * th / tw)))
    return 0, (sh - height) // 2, sw, height


def local_viewer_fast_present_enabled() -> bool:
    """Master switch for output-preserving Local Viewer present optimisations.

    Set ``D2S_LOCAL_VIEWER_FAST_PRESENT=0`` to A/B against the original record
    path on the same hardware. Nothing here changes depth, disparity, blend,
    blit geometry or the swapchain present mode.
    """
    return os.environ.get("D2S_LOCAL_VIEWER_FAST_PRESENT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def local_viewer_precise_barriers_enabled() -> bool:
    """Switch for narrowing layout-transition barriers to TRANSFER stages.

    Set ``D2S_LOCAL_VIEWER_PRECISE_BARRIERS=0`` if a driver shows flicker or
    device loss with the narrower stage masks. Independent of the fast-present
    switch so the two can be isolated during A/B runs.
    """
    return os.environ.get("D2S_LOCAL_VIEWER_PRECISE_BARRIERS", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def blit_destinations_cover_target(
    blit_regions: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], ...],
    target_extent: tuple[int, int],
) -> bool:
    """Return True when the blits overwrite every swapchain destination pixel.

    A full-coverage blit makes ``vkCmdClearColorImage`` redundant: every pixel
    is written by ``vkCmdBlitImage`` afterwards. Letterboxed/cropped layouts
    keep the clear so the untouched bars stay black. This is an exact rectangle
    coverage test; it never changes the blit rectangles themselves.
    """
    width, height = int(target_extent[0]), int(target_extent[1])
    if width <= 0 or height <= 0 or not blit_regions:
        return False
    rects: list[tuple[int, int, int, int]] = []
    for _source_rect, destination_rect in blit_regions:
        x0, y0, x1, y1 = (int(value) for value in destination_rect)
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > width or y1 > height:
            return False
        rects.append((x0, y0, x1, y1))
    edges = sorted({0, height, *(y for _x0, y0, _x1, y1 in rects for y in (y0, y1))})
    for top, bottom in zip(edges, edges[1:]):
        if bottom <= top:
            continue
        spans = sorted((x0, x1) for x0, y0, x1, y1 in rects if y0 <= top and y1 >= bottom)
        covered = 0
        for x0, x1 in spans:
            if x0 > covered:
                break
            covered = max(covered, x1)
        if covered < width:
            return False
    return True


def image_layout_barrier_sync(vk: Any, old: int, new: int) -> tuple[int, int, int, int]:
    """Return (src_stage, src_access, dst_stage, dst_access) for a transition.

    Local Viewer presentation only issues transfer operations between these
    layouts, so ALL_COMMANDS on both sides drains every GPU stage four times
    per frame. GENERAL is kept conservative because an external CUDA/HIP
    producer owns that layout. Presentation-engine reads are already ordered
    by the acquire semaphore, which is waited at the TRANSFER stage.
    """
    all_commands = int(vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
    transfer = int(vk.VK_PIPELINE_STAGE_TRANSFER_BIT)
    top = int(getattr(vk, "VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT", 0))
    memory_access = int(getattr(vk, "VK_ACCESS_MEMORY_READ_BIT", 0)) | int(
        getattr(vk, "VK_ACCESS_MEMORY_WRITE_BIT", 0)
    )
    transfer_read = int(getattr(vk, "VK_ACCESS_TRANSFER_READ_BIT", 0))
    transfer_write = int(getattr(vk, "VK_ACCESS_TRANSFER_WRITE_BIT", 0))
    undefined = int(vk.VK_IMAGE_LAYOUT_UNDEFINED)
    general = int(vk.VK_IMAGE_LAYOUT_GENERAL)
    transfer_dst = int(vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    transfer_src = int(vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    present_src = int(vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)

    if old == undefined:
        src_stage, src_access = top, 0
    elif old == general:
        src_stage, src_access = all_commands, memory_access
    elif old == transfer_dst:
        src_stage, src_access = transfer, transfer_write
    elif old == transfer_src:
        src_stage, src_access = transfer, transfer_read
    elif old == present_src:
        src_stage, src_access = transfer, 0
    else:
        src_stage, src_access = all_commands, memory_access

    if new == general:
        dst_stage, dst_access = all_commands, memory_access
    elif new == transfer_dst:
        dst_stage, dst_access = transfer, transfer_write
    elif new == transfer_src:
        dst_stage, dst_access = transfer, transfer_read
    elif new == present_src:
        dst_stage, dst_access = transfer, 0
    else:
        dst_stage, dst_access = all_commands, memory_access
    return src_stage, src_access, dst_stage, dst_access


def presentation_blit_regions(
    source: tuple[int, int],
    target: tuple[int, int],
    fit_mode: str,
    display_mode: str = "Half-SBS",
    input_size: tuple[int, int] | None = None,
) -> tuple[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], ...]:
    """Resolve source/destination blits without mixing the two packed eyes.

    ``input_size`` is the original capture WxH (monitor or window) before
    packing, used so the left/right eye ratio stays dynamic with input
    (tex_w,tex_h in legacy viewer). When not provided, falls back to
    deriving eye size from packed ``source``.
    """
    sw, sh = source
    tw, th = target
    if min(sw, sh, tw, th) <= 0:
        return ()
    mode = normalize_display_fit_mode(fit_mode)
    full_source = (0, 0, sw, sh)
    full_target = (0, 0, tw, th)
    packed_mode = str(display_mode or "").strip().casefold().replace("_", "-")

    if packed_mode in {"half-sbs", "full-sbs", "half-tab", "full-tab"}:
        # Keep packed eyes separate; do not mix them in one blit.
        is_sbs = packed_mode.endswith("sbs")
        is_half = packed_mode.startswith("half-")
        if is_sbs:
            source_split = sw // 2
            encoded_eye_size = (source_split, sh)
            logical_eye_size = (source_split * (2 if is_half else 1), sh)
            source_origins = ((0, 0), (source_split, 0))
        else:
            source_split = sh // 2
            encoded_eye_size = (sw, source_split)
            logical_eye_size = (sw, source_split * (2 if is_half else 1))
            source_origins = ((0, 0), (0, source_split))

        # Local-mode SBS/TAB presentation. Per the updated spec, "contain"
        # (keep ratio complete) must center the capture view in each half and
        # expand its long side to fill that half's height (or width when the
        # capture is narrower). Stretch fills each half; cover crops.
        if mode == "stretch":
            half_w, half_h = (tw // 2, th) if is_sbs else (tw, th // 2)
            if is_sbs:
                destinations = ((0, 0, half_w, th), (half_w, 0, tw, th))
            else:
                destinations = ((0, 0, tw, half_h), (0, half_h, tw, th))
            regions = []
            for (ox, oy), dest in zip(source_origins, destinations):
                ew, eh = encoded_eye_size
                regions.append(((ox, oy, ox + ew, oy + eh), dest))
            return tuple(regions)
        if mode == "contain":
            half_w, half_h = (tw // 2, th) if is_sbs else (tw, th // 2)
            # Dynamic eye ratio from original capture (tex_w,tex_h).
            # Keep original W/2 etc. for Half, then fit long side to half
            # with black bars (limit to half complete, avoid zoom/crop).
            if input_size is not None:
                iw, ih = input_size
                if is_sbs:
                    eye_fit_size = (max(1, iw // 2), ih) if is_half else (iw, ih)
                else:
                    eye_fit_size = (iw, max(1, ih // 2)) if is_half else (iw, ih)
            else:
                eye_fit_size = encoded_eye_size
            x, y, w, h = fit_rect(eye_fit_size, (half_w, half_h))
            if is_sbs:
                left_dest = (x, y, x + w, y + h)
                right_dest = (half_w + x, y, half_w + x + w, y + h)
                destinations = (left_dest, right_dest)
            else:
                top_dest = (x, y, x + w, y + h)
                bottom_dest = (x, half_h + y, x + w, half_h + y + h)
                destinations = (top_dest, bottom_dest)
            regions = []
            for (ox, oy), dest in zip(source_origins, destinations):
                ew, eh = encoded_eye_size
                regions.append(((ox, oy, ox + ew, oy + eh), dest))
            return tuple(regions)

        # cover ("铺满"): short side expands to half, cropping long side,
        # keeping fixed eye ratios: FullSBS WxH, HalfSBS W/2xH, etc., dynamic
        # with original input (tex_w,tex_h). Map eye crop to packed eye coords.
        if mode == "cover":
            half_w, half_h = (tw // 2, th) if is_sbs else (tw, th // 2)
            if input_size is not None:
                iw, ih = input_size
                if is_sbs:
                    eye_size = (max(1, iw // 2), ih) if is_half else (iw, ih)
                else:
                    eye_size = (iw, max(1, ih // 2)) if is_half else (iw, ih)
            else:
                eye_size = encoded_eye_size
            cx_eye, cy_eye, cw_eye, ch_eye = _cover_crop_rect(
                eye_size, (half_w, half_h)
            )
            # Map eye crop to packed eye coords (encoded is stretched eye)
            if eye_size != encoded_eye_size:
                sx = encoded_eye_size[0] / eye_size[0] if eye_size[0] else 1.0
                sy = encoded_eye_size[1] / eye_size[1] if eye_size[1] else 1.0
                crop_x = int(round(cx_eye * sx))
                crop_y = int(round(cy_eye * sy))
                crop_w = int(round(cw_eye * sx))
                crop_h = int(round(ch_eye * sy))
            else:
                crop_x, crop_y, crop_w, crop_h = cx_eye, cy_eye, cw_eye, ch_eye
            if is_sbs:
                destinations = ((0, 0, half_w, th), (half_w, 0, tw, th))
            else:
                destinations = ((0, 0, tw, half_h), (0, half_h, tw, th))
            regions = []
            for (ox, oy), dest in zip(source_origins, destinations):
                regions.append((
                    (ox + crop_x, oy + crop_y, ox + crop_x + crop_w, oy + crop_y + crop_h),
                    dest,
                ))
            return tuple(regions)

        # fallback (should not reach for packed modes)
        crop_x, crop_y = 0, 0
        crop_w, crop_h = encoded_eye_size
        target_box = full_target
        tx0, ty0, tx1, ty1 = target_box
        if is_sbs:
            target_split = tx0 + (tx1 - tx0) // 2
            destination_regions = (
                (tx0, ty0, target_split, ty1),
                (target_split, ty0, tx1, ty1),
            )
        else:
            target_split = ty0 + (ty1 - ty0) // 2
            destination_regions = (
                (tx0, ty0, tx1, target_split),
                (tx0, target_split, tx1, ty1),
            )
        regions = []
        for (origin_x, origin_y), destination_rect in zip(
            source_origins, destination_regions
        ):
            regions.append((
                (
                    origin_x + crop_x,
                    origin_y + crop_y,
                    origin_x + crop_x + crop_w,
                    origin_y + crop_y + crop_h,
                ),
                destination_rect,
            ))
        return tuple(regions)

    if mode == "stretch":
        return ((full_source, full_target),)
    if mode == "contain":
        x, y, width, height = fit_rect(source, target)
        return ((full_source, (x, y, x + width, y + height)),)
    crop_x, crop_y, crop_w, crop_h = _cover_crop_rect(source, target)
    return (((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h), full_target),)


def frame_to_rgba_bytes(frame: Any) -> tuple[bytes, int, int]:
    """Convert a CHW/HWC torch or numpy frame to tightly packed RGBA8."""
    import numpy as np

    image = frame.detach() if hasattr(frame, "detach") else frame
    # Accelerator tensors (CUDA, MPS, ...) must be copied to host memory
    # before numpy conversion. Quantize floating frames on-device first:
    # shipping float32 makes the transfer ~4x larger and turns every
    # present into slow per-frame NumPy math.
    if hasattr(image, "device") and getattr(image.device, "type", "cpu") != "cpu":
        if callable(getattr(image, "is_floating_point", None)) and image.is_floating_point():
            import torch

            image = (image.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        image = image.cpu()
    if hasattr(image, "numpy"):
        image = image.numpy()
    image = np.asarray(image)
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"unsupported local viewer frame shape: {image.shape!r}")
    # Prefer HWC when its trailing channel dimension is explicit.  Runtime
    # tensors are normally CHW with a wide final image dimension.
    if image.shape[-1] not in (1, 3, 4) and image.shape[0] in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    height, width, channels = image.shape
    if channels not in (1, 3, 4):
        raise ValueError(f"unsupported local viewer channels: {channels}")
    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    if channels == 3:
        image = np.concatenate((image, np.full((height, width, 1), 255, dtype=np.uint8)), axis=2)
    return np.ascontiguousarray(image).tobytes(), int(width), int(height)


def pack_frame_to_rgba8(frame: Any) -> tuple[Any, int, int] | None:
    """Pack an accelerator frame to HWC RGBA8 entirely on its device.

    Quantization, CHW->HWC layout, and alpha expansion run on the GPU before
    one device->host copy, so the host receives tightly packed upload-ready
    bytes (numpy supports the buffer protocol and can be handed to Metal's
    replaceRegion without another copy). Returns ``None`` when the input is
    not a supported accelerator tensor; callers fall back to
    ``frame_to_rgba_bytes``.
    """
    import numpy as np

    image = frame.detach() if hasattr(frame, "detach") else frame
    if not (hasattr(image, "device") and getattr(image.device, "type", "cpu") != "cpu"):
        return None
    try:
        import torch

        if image.ndim == 4:
            image = image[0]
        if image.ndim != 3:
            return None
        channels_first = image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4)
        if channels_first:
            image = image.permute(1, 2, 0)
        channels = int(image.shape[-1])
        if channels not in (1, 3, 4):
            return None
        if image.is_floating_point():
            image = (image.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        elif image.dtype != torch.uint8:
            return None
        height, width = int(image.shape[0]), int(image.shape[1])
        if channels == 1:
            image = image.expand(height, width, 3)
            channels = 3
        if channels == 3:
            alpha = torch.full(
                (height, width, 1), 255, dtype=torch.uint8, device=image.device
            )
            image = torch.cat((image, alpha), dim=2)
        if not image.is_contiguous():
            image = image.contiguous()
        host = image.cpu().numpy()
        return host, int(width), int(height)
    except Exception:
        return None


def _has_gpu_present_source(frame: Any, config: Any) -> bool:
    """Return whether a frame satisfies the local viewer's present contract."""
    if (
        getattr(frame, "viewer_frame_direct", None) is not None
        or getattr(frame, "viewer_frame_cuda", None) is not None
        or getattr(frame, "viewer_native", None) is not None
        or bool(getattr(frame, "is_cuda", False))
    ):
        return True
    capture_mode = str(getattr(config, "capture_mode", "") or "").strip().casefold()
    return (
        capture_mode in {"file", "video"}
        and getattr(frame, "viewer_frame_np", None) is not None
    )


def is_media_capture_mode(capture_mode: Any) -> bool:
    """Return whether the Local Viewer is presenting interactive media."""
    return str(capture_mode or "").strip().casefold() in {
        "file", "video", "image", "media player",
    }


def frame_to_cuda_rgba(frame: Any) -> Any | None:
    """Return an HxWx4 CUDA uint8 tensor, without a host round trip."""
    image = frame.detach() if hasattr(frame, "detach") else frame
    if not bool(getattr(image, "is_cuda", False)):
        return None
    try:
        import torch

        if image.ndim == 4:
            image = image[0]
        if image.ndim != 3:
            return None
        if (
            image.dtype in (torch.float32, torch.uint8)
            and image.shape[0] == 3
            and image.shape[-1] not in (1, 3, 4)
        ):
            try:
                from stereo_runtime.output_triton import make_chw_rgb_to_hwc_rgba_u8

                return make_chw_rgb_to_hwc_rgba_u8(image.unsqueeze(0))
            except Exception:
                pass
        if image.shape[-1] not in (1, 3, 4) and image.shape[0] in (1, 3, 4):
            image = image.permute(1, 2, 0)
        if int(image.shape[-1]) not in (1, 3, 4):
            return None
        if image.dtype != torch.uint8:
            image = image.clamp(0.0, 1.0).mul(255.0).to(torch.uint8)
        if int(image.shape[-1]) == 1:
            image = image.expand(-1, -1, 3)
        if int(image.shape[-1]) == 3:
            alpha = torch.full(
                (*image.shape[:2], 1), 255, dtype=torch.uint8, device=image.device
            )
            image = torch.cat((image, alpha), dim=2)
        return image.contiguous()
    except Exception:
        return None


def depth_to_red_blue_rgb(depth: Any) -> Any:
    """Map normalized inverse depth to blue/cyan/green/yellow/red RGB."""
    import torch

    value = depth.float().clamp(0.0, 1.0)
    red = (4.0 * value - 2.0).clamp(0.0, 1.0)
    green = torch.minimum(4.0 * value, 4.0 - 4.0 * value).clamp(0.0, 1.0)
    blue = (2.0 - 4.0 * value).clamp(0.0, 1.0)
    return torch.cat((red, green, blue), dim=1)


def depth_to_effective_disparity(depth: Any, depth_strength: float) -> Any:
    """Center depth colors on strength while retaining maximum detail at 0.25."""
    center = max(0.0, min(0.5, float(depth_strength))) / 0.5
    depth_contrast = 4.0 * center * (1.0 - center)
    normalized_depth = depth.float().clamp(0.0, 1.0)
    return (center + (normalized_depth - 0.5) * depth_contrast).clamp(0.0, 1.0)


def effective_disparity_to_red_blue_rgb(disparity: Any) -> Any:
    """Linearly mix blue and red so the midpoint is purple."""
    import torch

    value = disparity.float().clamp(0.0, 1.0)
    return torch.cat((value, torch.zeros_like(value), 1.0 - value), dim=1)


def depth_preview_frame(result: Any) -> Any | None:
    """Return hot-reloaded depth strength on the effective-disparity color scale."""
    debug_info = getattr(result, "debug_info", None) or {}
    depth = debug_info.get("output_depth")
    if depth is None:
        depth = getattr(result, "depth", None)
    if depth is None:
        return None

    size = getattr(result, "output_eye_size", None)
    if isinstance(size, (tuple, list)) and len(size) == 2:
        width, height = int(size[0]), int(size[1])
    else:
        shape = tuple(int(value) for value in getattr(depth, "shape", ()))
        if len(shape) < 2:
            return None
        height, width = shape[-2], shape[-1]

    from stereo_runtime.depth_postprocess import depth_display_response
    from stereo_runtime.output import match_depth

    matched = match_depth(depth, height, width)
    if int(matched.shape[1]) != 1:
        matched = matched[:, :1]
    matched = depth_display_response(
        matched,
        gamma=float(getattr(result, "display_gamma", 1.0) or 1.0),
    )
    depth_strength = float(debug_info.get("depth_strength", 1.0))
    effective_disparity = depth_to_effective_disparity(matched, depth_strength)
    return effective_disparity_to_red_blue_rgb(effective_disparity)


def _choose_present_device_candidate(
    candidates: list[tuple[Any, str, int, int]],
    inference_gpu_name: str | None,
    inference_gpu_luid: int | None = None,
) -> tuple[tuple[Any, str, int, int] | None, bool]:
    """Prefer the inference adapter and allow interop only for an exact LUID match."""
    if not candidates:
        return None, False
    expected_luid = int(inference_gpu_luid or 0)
    if expected_luid:
        for candidate in candidates:
            if int(candidate[3] or 0) == expected_luid:
                return candidate, True
    preferred = str(inference_gpu_name or "").strip().casefold()
    if preferred:
        for candidate in candidates:
            if candidate[1].strip().casefold() == preferred:
                return candidate, False
        return candidates[0], False
    return candidates[0], not expected_luid


@dataclass(frozen=True, slots=True)
class VulkanLocalViewerConfig:
    title: str = "Desktop2Stereo Vulkan Viewer"
    monitor_index: int = 0
    fullscreen: bool = False
    capture_compatible_fullscreen: bool = False
    window_preview: bool = False
    preview_monitor_index: int | None = None
    manage_glfw_lifecycle: bool = True
    exclude_from_capture: bool = False
    on_capture_window_exclusion: Callable[[int, bool], bool] | None = None
    show_taskbar_button: bool = False
    show_in_app_switcher: bool = False
    cursor_passthrough: bool = False
    cursor_overlay_uses_source_uv: bool = False
    # Original capture size (tex_w,tex_h in legacy viewer) for dynamic eye ratio.
    # When set, HalfSBS uses W/2×H etc. based on this, not packed sw/sh.
    # Kept for startup fallback; per-frame size is queried dynamically.
    input_size: tuple[int, int] | None = None
    capture_mode: str = "Monitor"
    window_title: str | None = None
    window_handle: int | None = None
    media_state_path: str | None = None
    media_session_id: str | None = None
    media_action_callback: Callable[[str, object], bool] | None = None
    on_stop_requested: Callable[[], None] | None = None
    pointer_mapping_enabled: bool = False
    locale: str = "EN"
    vsync: bool = True
    show_fps: bool = False
    show_fps_provider: Callable[[], bool] | None = None
    fps_report_interval_seconds: float = FPS_REPORT_INTERVAL_SECONDS
    display_mode: str = "Half-SBS"
    display_fit_mode: str = "contain"
    display_fit_mode_provider: Callable[[], str] | None = None
    display_fit_enabled: bool = True
    on_sbs_fps: Callable[[float, int], int] | None = None
    on_display_refresh_warning: Callable[[int, float], None] | None = None
    on_capture_refresh_warning: Callable[[int, int], None] | None = None
    on_media_presented: Callable[[dict, float], None] | None = None
    on_breakdown_inc: Callable[[str, int | float], None] | None = None
    on_breakdown_add_time: Callable[[str, float], None] | None = None
    direct_staging: bool = True
    inference_gpu_name: str | None = None
    inference_gpu_luid: int | None = None
    window_width: int = 1280
    window_height: int = 720
    match_frame_aspect: bool = False
    on_capture_windows_initialized: Callable[[], None] | None = None
    hide_cursor_overlay: bool = False


class _LocalInteropContext:
    """Small VulkanContext-compatible surface for CUDA external images.

    Local presentation needs a GLFW present queue, unlike OpenXR's presentation
    context.  This adapter deliberately exposes only the shared exporter API.
    """

    def __init__(self, owner: "VulkanLocalViewer") -> None:
        self.owner = owner
        self.vk = owner.vk
        self.device = owner.device
        self.physical_device = owner.physical_device
        self.queue_family_index = owner.queue_family
        self.compute_queue_family_index = owner.queue_family
        self._resources: set[int] = set()

    def register_external_image(self, resource: Any) -> None:
        self._resources.add(id(resource))

    def unregister_external_image(self, resource: Any) -> None:
        self._resources.discard(id(resource))

    def prepare_external_image_for_producer(self, resource: Any) -> int:
        """Prepare an exportable image for any GPU producer backend (HIP too)."""
        return self.prepare_external_image_for_cuda(resource)

    def prepare_external_image_for_cuda(self, resource: Any) -> int:
        """Transition once into GENERAL, the layout CUDA owns between frames."""
        vk, owner = self.vk, self.owner
        vk.vkWaitForFences(owner.device, 1, [owner.fence], True, 1_000_000_000)
        vk.vkResetFences(owner.device, 1, [owner.fence])
        cmd = owner.command_buffer
        vk.vkResetCommandBuffer(cmd, 0)
        vk.vkBeginCommandBuffer(
            cmd,
            vk.VkCommandBufferBeginInfo(
                sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
            ),
        )
        _TransferSource.transition_image(
            vk,
            cmd,
            resource.image,
            vk.VK_IMAGE_LAYOUT_UNDEFINED,
            vk.VK_IMAGE_LAYOUT_GENERAL,
        )
        vk.vkEndCommandBuffer(cmd)
        vk.vkQueueSubmit(
            owner.queue,
            1,
            [
                vk.VkSubmitInfo(
                    sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    commandBufferCount=1,
                    pCommandBuffers=[cmd],
                )
            ],
            owner.fence,
        )
        vk.vkWaitForFences(owner.device, 1, [owner.fence], True, 1_000_000_000)
        return 0


class VulkanLocalViewer:
    """Transfer-only Vulkan renderer for a GLFW surface."""

    def __init__(self, config: VulkanLocalViewerConfig) -> None:
        self.config = config
        self.glfw = self.vk = None
        self.window = self.instance = self.surface = None
        self.physical_device = self.device = self.queue = None
        self.queue_family = None
        self._gpu_interop_allowed = True
        self._gpu_preview_strict_unavailable_logged = False
        self._adapter_luid = 0
        self.command_pool = self.command_buffer = None
        self.swapchain = None
        self.swap_images: list[Any] = []
        self._swap_image_initialized: list[bool] = []
        self.extent = (0, 0)
        self.source_format: int | None = None
        self.image_available = self.fence = None
        self.render_finished: list[Any] = []
        self._source: _TransferSource | None = None
        self._direct_sources: list[_TransferSource] = []
        self._interop_extensions: tuple[str, ...] = ()
        self._metal_objects_enabled = False
        self._metal_export_notice_reported = False
        self._target_monitor = None
        self._exclusive_fullscreen = False
        self._full_screen_exclusive_enabled = False
        self._full_screen_exclusive_requested = False
        self._full_screen_exclusive_acquired = False
        self._full_screen_exclusive_notice_reported = False
        self._surface_capabilities_owner = None
        self._win32_hwnd = 0
        self._win32_hmonitor = 0
        self._win32_user32 = None
        self._capture_window_registration_pending = bool(
            sys.platform in {"win32", "darwin"}
            and config.on_capture_window_exclusion is not None
        )
        self._capture_window_registered = False
        self._last_visibility_enforce = 0.0
        self._windowed_rect = (40, 40, config.window_width, config.window_height)
        self._matched_frame_size: tuple[int, int] | None = None
        self._fps_frames = 0
        self._fps_started = time.perf_counter()
        self._output_refresh_hz = 0
        self._input_refresh_hz = 0
        self._display_refresh_warning_reported = False
        self._capture_refresh_warning_reported = False
        self._presentation_geometry_reported = False
        self._last_presentation_geometry = None
        self._fps_overlay: VulkanFpsOverlay | None = None
        self._fps_overlay_reported = False
        self._fps_overlay_swapchain_supported = False
        self._cursor_texture_overlay: VulkanFpsOverlay | None = None
        self._cursor_overlay_fallback_active = False
        self._media_bar_overlay: VulkanFpsOverlay | None = None
        self._media_browser_overlay: VulkanFpsOverlay | None = None
        self._media_state: dict[str, Any] = {}
        self._media_state_read_at = 0.0
        self._media_last_activity = 0.0
        self._media_last_cursor_position: tuple[float, float] | None = None
        self._media_bar_hover: str | None = None
        self._media_hover_animation = MediaHoverAnimation()
        self._media_browser_paint = BackgroundPanelPaint()
        self._media_hover_hit: str | None = None
        self._media_hover_progress = 0.0
        self._media_bar_rects: tuple[tuple[int, int, int, int], ...] = ()
        self._media_browser_rects: tuple[tuple[int, int, int, int], ...] = ()
        self._media_eye_rects: tuple[tuple[int, int, int, int], ...] = ()
        self._media_bar_texture_key: tuple[Any, ...] | None = None
        self._media_bar_texture_base_key: tuple[Any, ...] | None = None
        self._media_bar_hover_upload_at = 0.0
        self._media_browser_texture_key: tuple[Any, ...] | None = None
        self._media_browser_scroll = 0
        self._media_browser_scroll_drag = False
        self._media_pointer_uv: tuple[float, float] | None = (
            (0.5, 0.5)
            if bool(getattr(config, "pointer_mapping_enabled", False))
            else None
        )
        self._media_hit_uv: tuple[float, float] | None = None
        self._media_pointer_overlay: VulkanFpsOverlay | None = None
        self._media_pointer_texture_key: tuple[Any, ...] | None = None
        self._media_interactive_passthrough = False
        self._media_panel_hovered = False
        self._media_drag_action: str | None = None
        self._media_drag_last_sent_at = 0.0
        self._cursor_snapshot = None
        self._cursor_snapshot_key = None
        # Frame-available -> successful present, on the capture perf_counter
        # clock. Missing availability stamps retain the legacy poll anchor.
        self._latency_anchor = "poll"
        self._last_latency_ms = 0.0
        self._latency_history: list[float] = []
        self._latency_history_max = 300
        self._latency_stage_history: list[dict[str, float]] = []
        self._latency_stage_history_max = 300
        self._present_ready_phases: list[float] = []
        self._present_queue_wait_ms: list[float] = []
        self._present_phase_adjustment_ms = 0.0
        self._present_phase_target_ms: float | None = None
        self._present_total = 0
        self._present_reused = 0
        self._content_frame_count = 0
        self._present_cumulative_total = 0
        self._reuse_cumulative_total = 0
        self._present_window_start = time.perf_counter()
        self._content_fps = 0.0
        self.upstream_fps_provider = None
        self._upstream_fps = 0.0
        self.sys_load_provider = None
        self._load_snapshot: dict[str, Any] = {}
        self._gpu_util = None
        self._gpu_util_max = None
        self._reuse_ratio = 0.0

    def initialize(self) -> None:
        if sys.platform == "darwin":
            # MoltenVK can wait for CAMetalLayer drawables while encoding a
            # submit. Dispatch encoding off the NSApp thread so window events
            # keep flowing; the existing fence still protects staging memory.
            os.environ.setdefault("MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS", "0")
        # Without DPI awareness the OS scales the fullscreen window's
        # framebuffer down (e.g. 1920x1200 -> 1280x800 at 150%), leaving the
        # swapchain at the scaled extent and the image in the top-left corner.
        if sys.platform == "win32":
            from windows_dpi import set_per_monitor_dpi_v2

            # Per-monitor v2 (not v1) is required: v1 still lets GLFW scale the
            # window to the primary/system scale on a mixed-DPI desktop, which
            # prints as a reduced swapchain_extent (e.g. 1280x800) and leaves
            # the SBS image in the top-left.
            set_per_monitor_dpi_v2()
        import glfw
        try:
            import vulkan as vk
        except OSError as exc:
            if sys.platform == "darwin":
                raise RuntimeError(
                    "Vulkan loader not found on macOS. Install MoltenVK with "
                    "`brew install molten-vk` (or the LunarG Vulkan SDK), then restart."
                ) from exc
            raise

        self.glfw, self.vk = glfw, vk
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed for Vulkan local viewer")
        configure_glfw_window_hints(
            glfw,
            fullscreen=self.config.fullscreen,
            initially_hidden=self._capture_window_registration_pending,
        )
        monitors = glfw.get_monitors() or []
        monitor = (
            monitors[resolve_glfw_monitor_index(self.config.monitor_index, glfw)]
            if monitors
            else None
        )
        self._target_monitor = monitor
        input_capture_index = (
            self.config.preview_monitor_index
            if self.config.preview_monitor_index is not None
            else self.config.monitor_index
        )
        if monitors:
            input_monitor = monitors[
                resolve_glfw_monitor_index(input_capture_index, glfw)
            ]
            input_mode = glfw.get_video_mode(input_monitor)
            self._input_refresh_hz = int(input_mode.refresh_rate)
        width, height = self.config.window_width, self.config.window_height
        x, y = 40, 40
        if monitor is not None:
            mx, my = glfw.get_monitor_pos(monitor)
            x, y = int(mx) + 40, int(my) + 40
            self._windowed_rect = (mx + 40, my + 40, width, height)
        if self.config.fullscreen and monitor is not None:
            mode = glfw.get_video_mode(monitor)
            self._output_refresh_hz = int(mode.refresh_rate)
            width, height = int(mode.size.width), int(mode.size.height)
            x, y = int(mx), int(my)
            self._exclusive_fullscreen = True
            glfw.window_hint(glfw.DECORATED, glfw.FALSE)
        self.window = glfw.create_window(
            width,
            height,
            self.config.title,
            None,
            None,
        )
        if not self.window:
            raise RuntimeError("could not create Vulkan local viewer window")
        configure_glfw_taskbar_icon(
            glfw,
            self.window,
            show_taskbar_button=self.config.show_taskbar_button,
        )
        if self._exclusive_fullscreen and sys.platform != "darwin":
            self._configure_persistent_fullscreen()
            glfw.poll_events()
        glfw.set_window_pos(self.window, x, y)
        if sys.platform == "darwin":
            pin_macos_viewer_window(
                self.window,
                fullscreen=self._exclusive_fullscreen,
                show_in_app_switcher=self.config.show_in_app_switcher,
            )
            if self._exclusive_fullscreen:
                glfw.show_window(self.window)
        if self.config.cursor_passthrough:
            set_window_mouse_passthrough(
                self.window,
                True,
                hide_cursor_overlay=False,
            )
        if (
            self.config.on_capture_window_exclusion is not None
            and sys.platform in {"win32", "darwin"}
        ):
            try:
                hwnd = self._capture_window_id()
                if hwnd <= 0:
                    raise RuntimeError("GLFW returned an invalid native window ID")
                self._capture_window_registered = bool(
                    self.config.on_capture_window_exclusion(hwnd, True)
                )
            except Exception as exc:
                self._capture_window_registered = False
                print(
                    "[VulkanLocalViewer] Per-session capture exclusion failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            if self._capture_window_registered and sys.platform == "win32":
                if not show_window_in_capture(self.window):
                    if self.config.exclude_from_capture:
                        hide_window_from_capture(self.window)
                        print(
                            "[VulkanLocalViewer] Could not reset display affinity; "
                            "using global capture exclusion",
                            flush=True,
                        )
            elif sys.platform == "win32" and self.config.exclude_from_capture:
                hide_window_from_capture(self.window)
                print(
                    "[VulkanLocalViewer] SBS output uses global capture exclusion; "
                    "remote desktop capture will not show it.",
                    flush=True,
                )
            elif sys.platform == "darwin" and not self._capture_window_registered:
                raise RuntimeError(
                    "ScreenCaptureKit capture exclusion rejected the Cocoa window"
                )
        elif sys.platform == "win32" and self.config.exclude_from_capture:
            hide_window_from_capture(self.window)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_scroll_callback(self.window, self._on_scroll)
        self._create_device()
        self._init_vulkan_overlays()
        self._create_swapchain()
        self._create_sync()
        if self._capture_window_registered:
            # The capture backend receives the visible native WindowId before
            # its first session starts. The capture gate keeps that session
            # from running until on_capture_windows_initialized() releases it.
            glfw.show_window(self.window)
            self._capture_window_registration_pending = False
            if self._exclusive_fullscreen:
                self._set_win32_topmost(True)
        if sys.platform == "darwin":
            # Showing a GLFW Cocoa window can cause AppKit to recompute its
            # Space membership. Reapply the auxiliary/all-Spaces policy after
            # the first show, before the source capture session starts.
            pin_macos_viewer_window(
                self.window,
                fullscreen=self._exclusive_fullscreen,
                show_in_app_switcher=self.config.show_in_app_switcher,
            )
        if self.config.cursor_passthrough:
            set_window_mouse_passthrough(
                self.window,
                True,
                hide_cursor_overlay=self._cursor_overlay_ready(),
            )
        # Do not include Vulkan setup time in the first measured FPS window.
        self._fps_started = time.perf_counter()
        self._present_window_start = self._fps_started
        if self._exclusive_fullscreen:
            mode = glfw.get_video_mode(self._target_monitor)
            print(
                "[VulkanLocalViewer] Display fullscreen active on 2D display: "
                f"{int(mode.size.width)}x{int(mode.size.height)}@{int(mode.refresh_rate)}Hz "
                "(Alt+Enter)",
                flush=True,
            )

    def _init_vulkan_overlays(self) -> None:
        """Initialize the same Vulkan overlays on every supported GPU vendor."""
        self._init_fps_overlay()
        self._init_cursor_texture_overlay()
        self._init_media_overlays()

    def _cursor_overlay_ready(self) -> bool:
        overlay = self._cursor_texture_overlay
        return bool(
            self.config.cursor_passthrough
            and self.config.hide_cursor_overlay
            and overlay is not None
            and getattr(overlay, "available", False)
        )

    def _restore_system_cursor_without_overlay(self) -> None:
        if self._cursor_overlay_fallback_active:
            return
        set_window_mouse_passthrough(
            self.window,
            not self._media_interactive_passthrough,
            hide_cursor_overlay=False,
        )
        self._cursor_overlay_fallback_active = True

    def _init_cursor_texture_overlay(self) -> None:
        capture_mode = str(self.config.capture_mode or "").strip().casefold()
        self._cursor_overlay_fallback_active = False
        if (
            sys.platform not in {"win32", "darwin"}
            or not self.config.cursor_passthrough
            or not self.config.hide_cursor_overlay
            or (
                sys.platform == "darwin"
                and (
                    capture_mode != "monitor"
                    or not self.config.cursor_overlay_uses_source_uv
                )
            )
        ):
            return
        try:
            self._cursor_texture_overlay = VulkanFpsOverlay(self)
        except Exception as exc:
            self._cursor_texture_overlay = None
            print(
                "[VulkanLocalViewer] Cursor texture overlay unavailable: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return
        if not self._cursor_texture_overlay.available:
            print(
                "[VulkanLocalViewer] Cursor texture overlay unavailable: "
                f"{self._cursor_texture_overlay.reason}",
                flush=True,
            )
            self._cursor_texture_overlay.close()
            self._cursor_texture_overlay = None

    def _update_cursor_texture_overlay(self, eye_rects):
        overlay = self._cursor_texture_overlay
        capture_mode = str(self.config.capture_mode or "").strip().casefold()
        if overlay is None or (
            sys.platform == "darwin"
            and (
                capture_mode != "monitor"
                or not self.config.cursor_overlay_uses_source_uv
            )
        ):
            return ()
        if not getattr(overlay, "available", False):
            self._restore_system_cursor_without_overlay()
            return ()
        key = cursor_snapshot_key(self.config.display_mode)
        if key is None:
            return ()
        if key != self._cursor_snapshot_key or self._cursor_snapshot is None:
            snapshot = capture_cursor_snapshot(self.config.display_mode)
            if snapshot is None:
                self._cursor_snapshot = None
                self._cursor_snapshot_key = None
                return ()
            self._cursor_snapshot = snapshot
            self._cursor_snapshot_key = key
            overlay.set_rgba(snapshot.rgba, (snapshot.width, snapshot.height))
        owner_window = (
            int(self._win32_hwnd or self.glfw.get_win32_window(self.window))
            if sys.platform == "win32"
            else self._cocoa_window_object()
        )
        return cursor_overlay_rects(
            owner_window,
            eye_rects,
            self._cursor_snapshot,
            cursor_screen_position(),
            self.config.display_mode,
            bool(getattr(self.config, "cursor_overlay_uses_source_uv", False)),
        )

    def _init_media_overlays(self) -> None:
        for attr, label in (
            ("_media_bar_overlay", "media bar"),
            ("_media_browser_overlay", "media browser"),
        ):
            try:
                overlay = VulkanFpsOverlay(self)
            except Exception as exc:
                print(
                    f"[VulkanLocalViewer] {label} overlay unavailable: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue
            if not overlay.available:
                overlay.close()
                print(
                    f"[VulkanLocalViewer] {label} overlay unavailable: {overlay.reason}",
                    flush=True,
                )
                continue
            setattr(self, attr, overlay)
        if (
            self.config.pointer_mapping_enabled
            and is_media_capture_mode(self.config.capture_mode)
        ):
            try:
                pointer = VulkanFpsOverlay(self)
                if pointer.available:
                    rgba = build_pointer_rgba(48)
                    pointer.set_rgba(rgba.tobytes(), (48, 48))
                    self._media_pointer_overlay = pointer
                    self._media_pointer_texture_key = ("pointer",)
                else:
                    pointer.close()
            except Exception as exc:
                print(
                    "[VulkanLocalViewer] media pointer overlay unavailable: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _read_media_state(self, *, force: bool = False) -> dict[str, Any]:
        path = str(getattr(self.config, "media_state_path", "") or "").strip()
        session = str(getattr(self.config, "media_session_id", "") or "")
        now = time.monotonic()
        if not path or (not force and now - self._media_state_read_at < 0.1):
            return self._media_state
        self._media_state_read_at = now
        try:
            with open(path, "r", encoding="utf-8") as stream:
                state = json.load(stream)
        except (OSError, ValueError):
            return self._media_state
        if not isinstance(state, dict) or (session and state.get("session") != session):
            return self._media_state
        if self._media_drag_action == "seek":
            state = {**state, "position": self._media_state.get("position", state.get("position"))}
        elif self._media_drag_action == "volume":
            state = {**state, "volume": self._media_state.get("volume", state.get("volume"))}
        if state != self._media_state:
            had_state = bool(self._media_state)
            was_browser_visible = self._media_browser_visible()
            self._media_state = state
            if (
                not had_state
                or (
                    bool(state.get("browser_visible"))
                    and not was_browser_visible
                )
            ):
                self._media_last_activity = now
        return self._media_state

    def _media_browser_visible(self) -> bool:
        return bool(self._media_state.get("browser_visible"))

    def _media_bar_visible(self) -> bool:
        return bool(self._media_state)

    def _media_bar_expanded(self) -> bool:
        last_activity = float(getattr(self, "_media_last_activity", 0.0) or 0.0)
        return (
            self._media_browser_visible()
            or time.monotonic() - last_activity <= 3.0
        )

    def _media_pointer_visible(self) -> bool:
        last_activity = float(getattr(self, "_media_last_activity", 0.0) or 0.0)
        return (
            last_activity <= 0.0
            or time.monotonic() - last_activity <= MEDIA_POINTER_IDLE_SECONDS
        )

    def _media_rect_for_eye(
        self,
        eye_rect: tuple[int, int, int, int],
        *,
        browser: bool = False,
    ) -> tuple[int, int, int, int]:
        if not browser:
            return media_bar_rect_for_eye(
                eye_rect,
                str(getattr(getattr(self, "config", None), "display_mode", "")),
            )
        return media_browser_rect_for_eye(
            eye_rect,
            str(getattr(getattr(self, "config", None), "display_mode", "")),
        )

    def _media_bar_texture_base_key_value(self) -> tuple[Any, ...]:
        state = self._media_state
        return (
            self._media_bar_expanded(),
            state.get("mode"),
            state.get("ready"),
            state.get("playing"),
            state.get("muted"),
            int(float(state.get("position", 0.0) or 0.0)),
            int(float(state.get("duration", 0.0) or 0.0)),
            round(float(state.get("volume", 1.0) or 0.0), 2),
            state.get("audio_enabled"),
            getattr(self.config, "locale", "EN"),
        )

    def _media_bar_texture_key_value(self) -> tuple[Any, ...]:
        return (
            *self._media_bar_texture_base_key_value(),
            self._media_hover_hit,
            round(self._media_hover_progress * 8) / 8,
        )

    def _media_browser_texture_key_value(self) -> tuple[Any, ...]:
        state = self._media_state
        return (
            state.get("browser_revision"),
            state.get("browser_visible"),
            state.get("browser_path"),
            state.get("browser_parent"),
            state.get("browser_selection"),
            media_hover_visual_key(getattr(self, "_media_bar_hover", None)),
            self._media_browser_scroll,
            tuple(
                (entry.get("path"), entry.get("kind"))
                for entry in (state.get("browser_entries") or [])
            ),
            tuple(
                (entry.get("path"), entry.get("kind"))
                for entry in (state.get("browser_mounts") or [])
            ),
            tuple(
                (entry.get("path"), entry.get("kind"))
                for entry in (state.get("playlist_entries") or [])
            ),
            tuple(
                (entry.get("path"), entry.get("kind"))
                for entry in (state.get("recent_entries") or [])
            ),
            state.get("playlist_index"),
            state.get("browser_error"),
            getattr(self.config, "locale", "EN"),
            round(self._media_browser_font_scale(), 3),
        )

    def _media_browser_font_scale(self) -> float:
        eye_rects = getattr(self, "_media_eye_rects", ())
        if not eye_rects:
            try:
                width, height = self.extent
            except (AttributeError, TypeError, ValueError):
                return 1.0
            eye_rects = ((0, 0, int(width) // 2, int(height)),)
        panel = self._media_rect_for_eye(eye_rects[0], browser=True)
        return media_browser_font_scale(panel[3] - panel[1])

    def _refresh_media_textures(self) -> None:
        language = "CN" if getattr(self.config, "locale", "EN") == "CN" else "EN"
        now = time.perf_counter()
        animator = getattr(self, "_media_hover_animation", None)
        if animator is None:
            self._media_hover_hit = media_hover_visual_key(
                getattr(self, "_media_bar_hover", None)
            )
            self._media_hover_progress = 1.0 if self._media_hover_hit else 0.0
        else:
            self._media_hover_hit, self._media_hover_progress = animator.update(
                getattr(self, "_media_bar_hover", None), now
            )
        media_bar_overlay = getattr(self, "_media_bar_overlay", None)
        if media_bar_overlay is not None and self._media_bar_visible():
            base_key = self._media_bar_texture_base_key_value()
            key = self._media_bar_texture_key_value()
            if key != self._media_bar_texture_key:
                hover_only = (
                    getattr(self, "_media_bar_texture_base_key", None) == base_key
                )
                if (
                    hover_only
                    and now - getattr(self, "_media_bar_hover_upload_at", 0.0)
                    < MEDIA_BAR_HOVER_REDRAW_INTERVAL_S
                ):
                    # Coalesce seek-preview motion. The next poll_events() call
                    # will pick up the newest pointer position once the small
                    # UI-only interval expires.
                    pass
                else:
                    rgba = build_media_bar_rgba(
                        self._media_state,
                        width=MEDIA_BAR_TEXTURE_SIZE[0],
                        height=MEDIA_BAR_TEXTURE_SIZE[1],
                        hover=self._media_hover_hit,
                        hover_progress=self._media_hover_progress,
                        lang=language,
                        collapsed=not self._media_bar_expanded(),
                    )
                    media_bar_overlay.set_rgba(rgba.tobytes(), MEDIA_BAR_TEXTURE_SIZE)
                    self._media_bar_texture_key = key
                    self._media_bar_texture_base_key = base_key
                    self._media_bar_hover_upload_at = now
        media_browser_overlay = getattr(self, "_media_browser_overlay", None)
        if media_browser_overlay is not None and self._media_browser_visible():
            key = self._media_browser_texture_key_value()
            paint = partial(
                _paint_media_browser,
                dict(self._media_state),
                hover=media_hover_visual_key(getattr(self, "_media_bar_hover", None)),
                scroll_offset=self._media_browser_scroll,
                lang=language,
                font_scale=self._media_browser_font_scale(),
            )
            if self._media_browser_texture_key is None:
                painted = (key, paint())
            else:
                painted = self._media_browser_paint.poll(key, self._media_browser_texture_key, paint)
            if painted is not None:
                self._media_browser_texture_key, pixels = painted
                media_browser_overlay.set_rgba(pixels, MEDIA_BROWSER_TEXTURE_SIZE)

    def _media_hit(self, u: float, v: float) -> str | None:
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        if self._media_browser_visible():
            hit = media_browser_hit(
                u, v, self._media_state, scroll_offset=self._media_browser_scroll
            )
            if hit is not None:
                return f"{hit[0]}:{hit[1]}" if hit[1] is not None else hit[0]
            return "browser"
        return media_bar_hit(
            u,
            v,
            self._media_state,
            collapsed=not self._media_bar_expanded(),
        )

    def _media_action(self, action: str, value=None) -> bool:
        callback = getattr(self.config, "media_action_callback", None)
        if not callable(callback):
            return False
        return bool(callback(action, value))

    def _dispatch_media_hit(self, hit: str | None) -> None:
        if not hit:
            return
        if hit == "viewer_stop":
            callback = getattr(self.config, "on_stop_requested", None)
            if callable(callback):
                callback()
            return
        if hit.startswith("entry:"):
            path = hit.split(":", 1)[1]
            self._media_state = {
                **self._media_state,
                "browser_selection": path,
                "browser_revision": int(
                    self._media_state.get("browser_revision", 0) or 0
                ) + 1,
            }
            refresh = getattr(self, "_refresh_media_textures", None)
            if callable(refresh):
                refresh()
            self._media_action("browse_open", {"path": path})
            return
        if hit.startswith("mount:"):
            self._media_action("browse", hit.split(":", 1)[1])
            return
        action, _, path = hit.partition(":")
        if action == "browser_scroll":
            try:
                self._media_browser_scroll = int(path or 0)
            except (TypeError, ValueError):
                return
            self._refresh_media_textures()
            return
        if action in {"playlist_add", "playlist_remove"} and path:
            self._media_action(action, {"path": path})
            return
        if action in {"playlist_move_up", "playlist_move_down"} and path:
            self._media_action("playlist_move", {"path": path, "offset": -1 if action == "playlist_move_up" else 1})
            return
        if hit == "playlist_sort":
            self._media_action(
                "playlist_sort", {"descending": self._media_state.get("playlist_sort_descending") is False}
            )
            return
        if hit == "browser_sort":
            self._media_action(
                "browser_sort",
                {"descending": self._media_state.get("browser_sort_descending") is not True},
            )
            return
        if hit in {"playlist_page_previous", "playlist_page_next"}:
            self._media_action("playlist_page", -4 if hit == "playlist_page_previous" else 4)
            return
        if hit.startswith("playlist_select:"):
            self._media_action("playlist_select", {"path": hit.split(":", 1)[1]})
            return
        if hit.startswith("seek:"):
            try:
                fraction = max(0.0, min(1.0, float(hit.split(":", 1)[1])))
            except (TypeError, ValueError):
                return
            duration = float(self._media_state.get("duration", 0.0) or 0.0)
            if duration > 0.0 and media_control_enabled("seek", self._media_state):
                self._media_state = {**self._media_state, "position": fraction * duration}
                self._media_action("seek", fraction * duration)
            return
        if hit.startswith("volume:"):
            try:
                volume = max(0.0, min(1.0, float(hit.split(":", 1)[1])))
            except (TypeError, ValueError):
                return
            if media_control_enabled("volume", self._media_state):
                self._media_state = {**self._media_state, "volume": volume}
                self._media_action("volume", volume)
            return
        if hit == "wake":
            self._media_last_activity = time.monotonic()
            return
        if hit.startswith("browse_open:"):
            self._media_action("browse_open", {"path": hit.split(":", 1)[1]})
            return
        if hit.startswith("recent_remove:"):
            self._media_action("recent_remove", {"path": hit.split(":", 1)[1]})
            return
        if hit.startswith("recent:"):
            self._media_action("browse_open", {"path": hit.split(":", 1)[1]})
            return
        if hit == "browse":
            self._media_action("browse", None)
        elif hit == "browse_disc":
            self._media_action("browse", {"mode": "disc"})
        elif hit == "browser_up":
            self._media_action("browse_up")
        elif hit == "browser_refresh":
            self._media_action("browse_refresh")
        elif hit == "media_exit":
            self._media_browser_scroll = 0
            self._media_browser_scroll_drag = False
            self._media_action("media_exit")
        elif hit == "playlist_previous":
            self._media_action("playlist_previous")
        elif hit == "playlist_next":
            self._media_action("playlist_next")
        elif hit == "playlist_clear":
            self._media_action("playlist_clear")
        elif hit == "mute":
            if media_control_enabled("mute", self._media_state):
                self._media_action("mute", not bool(self._media_state.get("muted", False)))
        elif hit == "play":
            if media_control_enabled("play", self._media_state):
                was_playing = bool(self._media_state.get("playing", False))
                action = "pause" if was_playing else "play"
                if self._media_action(action):
                    # Keep the in-viewer control responsive while the media
                    # publisher round-trips through media.state.json. The next
                    # state poll will replace this optimistic value with the
                    # decoder's authoritative state.
                    self._media_state = {
                        **self._media_state,
                        "playing": not was_playing,
                    }
                    self._media_bar_texture_key = None
            return
        elif hit.startswith("seek_relative:"):
            try:
                value = float(hit.split(":", 1)[1])
            except (TypeError, ValueError):
                return
            if media_control_enabled(hit.split(":", 1)[0], self._media_state):
                self._media_action("seek_relative", value)
        elif hit == "browser_close":
            self._media_action("browse_close")

    def _update_media_drag(self, u: float, *, commit: bool = False) -> None:
        now = time.monotonic()
        if now - self._media_drag_last_sent_at < 0.05:
            return
        action = str(self._media_drag_action or "")
        fraction = media_bar_value_fraction(u, action=action)
        if fraction is None:
            return
        if action == "seek":
            duration = float(self._media_state.get("duration", 0.0) or 0.0)
            if duration <= 0.0 or not media_control_enabled("seek", self._media_state):
                return
            position = fraction * duration
            self._media_state = {**self._media_state, "position": position}
            if commit:
                self._media_action("seek", position)
        elif action == "volume":
            if not media_control_enabled("volume", self._media_state):
                return
            self._media_state = {**self._media_state, "volume": fraction}
            self._media_action("volume", fraction)
        else:
            return
        self._media_drag_last_sent_at = now
        self._refresh_media_textures()

    def _poll_media_pointer(self) -> None:
        """Poll GLFW coordinates so click-through windows still reveal controls."""
        try:
            xpos, ypos = self.glfw.get_cursor_pos(self.window)
        except Exception:
            return
        position = (float(xpos), float(ypos))
        if position == self._media_last_cursor_position:
            return
        self._media_last_cursor_position = position
        client_w, client_h = self.glfw.get_window_size(self.window)
        if 0.0 <= position[0] < client_w and 0.0 <= position[1] < client_h:
            self._on_cursor_pos(self.window, position[0], position[1])

    def _on_cursor_pos(self, _window: Any, xpos: float, ypos: float) -> None:
        self._media_last_cursor_position = (float(xpos), float(ypos))
        self._media_last_activity = time.monotonic()
        self._media_panel_hovered = False
        eye_rects = self._media_eye_rects
        if not eye_rects:
            self._media_pointer_uv = None
            self._media_hit_uv = None
            return
        client_w, client_h = self.glfw.get_window_size(self.window)
        extent_w, extent_h = self.extent
        x = float(xpos) * extent_w / max(1, client_w)
        y = float(ypos) * extent_h / max(1, client_h)
        expanded = self._media_bar_expanded()
        panels = (
            self._media_browser_rects
            if self._media_browser_visible()
            else self._media_bar_rects
        )
        display_mode = str(getattr(self.config, "display_mode", ""))
        packed_mode = display_mode.strip().casefold().replace("_", "-")
        frame_left = min(rect[0] for rect in eye_rects)
        frame_top = min(rect[1] for rect in eye_rects)
        frame_right = max(rect[2] for rect in eye_rects)
        frame_bottom = max(rect[3] for rect in eye_rects)
        shared_u = shared_v = None
        if frame_left <= x < frame_right and frame_top <= y < frame_bottom:
            if packed_mode.endswith("sbs"):
                common_top = max(rect[1] for rect in eye_rects)
                common_bottom = min(rect[3] for rect in eye_rects)
                if common_bottom <= common_top:
                    common_top, common_bottom = frame_top, frame_bottom
                shared_u = (x - frame_left) / max(1, frame_right - frame_left)
                shared_v = (y - common_top) / max(1, common_bottom - common_top)
            elif packed_mode.endswith("tab"):
                common_left = max(rect[0] for rect in eye_rects)
                common_right = min(rect[2] for rect in eye_rects)
                if common_right <= common_left:
                    common_left, common_right = frame_left, frame_right
                shared_u = (x - common_left) / max(1, common_right - common_left)
                shared_v = (y - frame_top) / max(1, frame_bottom - frame_top)
        for index, rect in enumerate(eye_rects):
            left, top, right, bottom = rect
            if not (left <= x < right and top <= y < bottom):
                continue
            # The ray is measured in the complete packed frame. For SBS the
            # horizontal axis spans both eyes; for TAB the vertical axis does.
            if shared_u is None or shared_v is None:
                u = (x - left) / max(1, right - left)
                v = (y - top) / max(1, bottom - top)
            else:
                u, v = shared_u, shared_v
            self._media_pointer_uv = (u, v)
            panel = panels[min(index, len(panels) - 1)] if panels else None
            if panel is None:
                self._media_hit_uv = None
                self._media_bar_hover = None
                if self.config.pointer_mapping_enabled:
                    self._map_pointer_move(u, v)
                return
            p_left, p_top, p_right, p_bottom = panel
            # The visible pointer uses the shared packed-frame coordinates,
            # projected into each eye. Hit-test that same projected position.
            if self.config.pointer_mapping_enabled and is_media_capture_mode(getattr(self.config, "capture_mode", "")):
                pointer_x = left + u * (right - left)
                pointer_y = top + v * (bottom - top)
            else:
                pointer_x, pointer_y = x, y
            hit_u = (pointer_x - p_left) / max(1, p_right - p_left)
            hit_v = (pointer_y - p_top) / max(1, p_bottom - p_top)
            self._media_hit_uv = (hit_u, hit_v)
            hit = self._media_hit(hit_u, hit_v)
            if (
                self._media_browser_scroll_drag
                and self._media_browser_visible()
                and hit
                and hit.startswith("browser_scroll:")
            ):
                self._media_browser_scroll = media_browser_scrollbar_offset(
                    self._media_state,
                    hit_v * MEDIA_BROWSER_LAYOUT_SIZE[1],
                )
            self._media_panel_hovered = expanded and 0.0 <= hit_u <= 1.0 and 0.0 <= hit_v <= 1.0
            if not expanded and hit == "wake":
                self._media_last_activity = time.monotonic()
                self._media_panel_hovered = True
            self._media_bar_hover = hit
            if self._media_drag_action is not None and self._media_panel_hovered:
                self._update_media_drag(hit_u)
            if not self._media_panel_hovered and self.config.pointer_mapping_enabled:
                self._map_pointer_move(u, v)
            return
        self._media_pointer_uv = None
        self._media_hit_uv = None
        self._media_bar_hover = None

    def _on_mouse_button(self, _window: Any, button: int, action: int, _mods: int) -> None:
        left_button = int(getattr(self.glfw, "MOUSE_BUTTON_LEFT", 0))
        right_button = int(getattr(self.glfw, "MOUSE_BUTTON_RIGHT", 1))
        release = int(getattr(self.glfw, "RELEASE", 0))
        if action == release:
            self._media_browser_scroll_drag = False
            if self._media_drag_action is not None and self._media_hit_uv is not None:
                self._media_drag_last_sent_at = 0.0
                self._update_media_drag(self._media_hit_uv[0], commit=self._media_drag_action == "seek")
            self._media_drag_action = None
            return
        if action != self.glfw.PRESS or button not in {left_button, right_button}:
            return
        if button != left_button:
            if (
                not self._media_panel_hovered
                and self.config.pointer_mapping_enabled
                and self._media_pointer_uv is not None
            ):
                self._map_pointer_click(*self._media_pointer_uv, button=1)
            return
        hit = self._media_bar_hover
        if hit == "browser":
            self._media_action("browse_close")
            self._media_last_activity = time.monotonic()
            return
        if hit and self._media_hit_uv is not None:
            if hit.startswith("browser_scroll:"):
                self._media_browser_scroll_drag = True
            now = time.monotonic()
            if hit.startswith("seek:"):
                self._media_drag_action = "seek"
                self._media_drag_last_sent_at = now
                self._update_media_drag(self._media_hit_uv[0])
            else:
                self._dispatch_media_hit(hit)
            if hit.startswith("volume:"):
                self._media_drag_action = hit.split(":", 1)[0]
                self._media_drag_last_sent_at = now
            self._media_last_activity = now
            return
        if not self._media_panel_hovered and self.config.pointer_mapping_enabled and self._media_pointer_uv is not None:
            self._map_pointer_click(*self._media_pointer_uv, button=button)

    def _on_scroll(self, _window: Any, _xoffset: float, yoffset: float) -> None:
        if not self._media_browser_visible() or not self._media_panel_hovered:
            return
        step, _visible, maximum = media_browser_scroll_metrics(self._media_state)
        self._media_browser_scroll = max(
            0,
            min(
                maximum,
                self._media_browser_scroll + (-step * 3 if yoffset > 0 else step * 3),
            ),
        )
        self._media_last_activity = time.monotonic()
        self._refresh_media_textures()

    def _sync_media_passthrough(self) -> None:
        if not self.config.cursor_passthrough:
            return
        want = self._media_panel_hovered or self._media_drag_action is not None
        if want == self._media_interactive_passthrough:
            return
        self._media_interactive_passthrough = want
        set_window_mouse_passthrough(
            self.window,
            not want,
            hide_cursor_overlay=not want and self._cursor_overlay_ready(),
        )

    def _pointer_window_handle(self) -> int:
        hwnd = int(self.config.window_handle or 0)
        if not hwnd and self.config.window_title and sys.platform == "win32":
            try:
                import win32gui

                hwnd = int(win32gui.FindWindow(None, self.config.window_title))
            except Exception:
                hwnd = 0
        return hwnd

    def _pointer_monitor_point(self, u: float, v: float) -> tuple[int, int] | None:
        try:
            from utils.display_info import enumerate_displays

            index = int(
                self.config.preview_monitor_index
                if self.config.preview_monitor_index is not None
                else self.config.monitor_index
            )
            display = next(
                item for item in enumerate_displays()
                if int(item.capture_index) == index
            )
            return source_pointer_point(
                u,
                v,
                monitor_rect=(
                    int(display.left), int(display.top),
                    int(display.width), int(display.height),
                ),
            )
        except Exception:
            return None

    def _map_pointer_move(self, u: float, v: float) -> None:
        capture_mode = str(self.config.capture_mode or "").strip().casefold()
        if capture_mode == "window":
            send_window_pointer_move(self._pointer_window_handle(), u, v)
        elif capture_mode == "monitor":
            send_screen_pointer_move(self._pointer_monitor_point(u, v))

    def _map_pointer_click(self, u: float, v: float, *, button: int) -> None:
        """Forward a click from either SBS eye to the captured source."""
        capture_mode = str(self.config.capture_mode or "").strip().casefold()
        if capture_mode == "window":
            send_window_pointer_click(
                self._pointer_window_handle(), u, v, button=button
            )
        elif capture_mode == "monitor":
            send_screen_pointer_click(
                self._pointer_monitor_point(u, v), button=button
            )

    def _media_overlay_instances(self):
        items = (
            getattr(self, "_media_bar_overlay", None),
            getattr(self, "_media_browser_overlay", None),
            getattr(self, "_media_pointer_overlay", None),
        )
        return tuple(item for item in items if item is not None)

    def _record_media_overlays(
        self,
        cmd: Any,
        swapchain_image: Any,
        swap_image_index: int,
        eye_rects,
        *,
        source_layout: int,
    ) -> tuple[bool, int]:
        self._media_eye_rects = tuple(
            tuple(int(value) for value in rect) for rect in eye_rects
        )
        self._media_bar_rects = tuple(
            self._media_rect_for_eye(rect) for rect in self._media_eye_rects
        )
        self._media_browser_rects = tuple(
            self._media_rect_for_eye(rect, browser=True)
            for rect in self._media_eye_rects
        )
        # _media_rect_for_eye returns absolute (left, top, right, bottom)
        # bounds for hit testing. VulkanFpsOverlay.record_rects consumes
        # viewport rectangles (x, y, width, height), so convert explicitly.
        # Passing absolute bounds here makes the viewport extend past the
        # bottom/right edge and clips most of the controls on 16:10 displays.
        media_bar_viewports = self._media_overlay_viewport_rects(
            self._media_bar_rects
        )
        media_browser_viewports = self._media_overlay_viewport_rects(
            self._media_browser_rects
        )
        layout = int(source_layout)
        drawn = False
        if self._media_browser_overlay is not None and self._media_browser_visible():
            if self._media_browser_overlay.record_rects(
                cmd,
                swapchain_image,
                swap_image_index,
                media_browser_viewports,
                source_layout=layout,
            ):
                drawn = True
                layout = self.vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        elif self._media_bar_overlay is not None and self._media_bar_visible():
            if self._media_bar_overlay.record_rects(
                cmd,
                swapchain_image,
                swap_image_index,
                media_bar_viewports,
                source_layout=layout,
            ):
                drawn = True
                layout = self.vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        if (
            self._media_pointer_overlay is not None
            and is_media_capture_mode(self.config.capture_mode)
            and self.config.pointer_mapping_enabled
            and self._media_pointer_visible()
            and self._media_pointer_uv is not None
            and self._media_eye_rects
        ):
            u, v = self._media_pointer_uv
            packed_mode = str(
                getattr(self.config, "display_mode", "")
            ).strip().casefold().replace("_", "-")
            pointer_width = 24 if packed_mode == "half-sbs" else 48
            pointer_rects = []
            for left, top, right, bottom in self._media_eye_rects:
                x = int(left + u * (right - left)) - pointer_width // 2
                y = int(top + v * (bottom - top)) - 24
                pointer_rects.append((x, y, pointer_width, 48))
            if self._media_pointer_overlay.record_rects(
                cmd,
                swapchain_image,
                swap_image_index,
                tuple(pointer_rects),
                source_layout=layout,
            ):
                drawn = True
                layout = self.vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        return drawn, layout

    @staticmethod
    def _media_overlay_viewport_rects(
        rects: tuple[tuple[int, int, int, int], ...]
        | list[tuple[int, int, int, int]],
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Convert absolute media rectangles to Vulkan viewport rectangles."""
        return tuple(
            (
                int(left),
                int(top),
                max(1, int(right) - int(left)),
                max(1, int(bottom) - int(top)),
            )
            for left, top, right, bottom in rects
        )

    def _init_fps_overlay(self) -> None:
        """Prepare an optional panel without making Vulkan setup fatal."""
        if self._fps_overlay is not None:
            return
        provider = self.config.show_fps_provider
        show_fps = bool(provider()) if provider is not None else self.config.show_fps
        # Keep it prepared when a live provider exists so toggling Show FPS
        # later can enable the panel without rebuilding the swapchain.
        if not show_fps and provider is None:
            return
        try:
            self._fps_overlay = VulkanFpsOverlay(self)
        except Exception as exc:
            self._fps_overlay = None
            print(
                "[VulkanLocalViewer] On-screen FPS overlay unavailable: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return
        if not self._fps_overlay.available:
            print(
                "[VulkanLocalViewer] On-screen FPS overlay unavailable: "
                f"{self._fps_overlay.reason}",
                flush=True,
            )
            self._fps_overlay.close()
            self._fps_overlay = None

    def _on_key(self, _window: Any, key: int, _scancode: int, action: int, mods: int) -> None:
        if is_exclusive_fullscreen_toggle(key, action, mods, self.glfw):
            self._set_exclusive_fullscreen(not self._exclusive_fullscreen)

    def _capture_window_id(self) -> int:
        """Return the native ID understood by the active capture backend."""
        if self.window is None or self.glfw is None:
            return 0
        if sys.platform == "win32":
            return int(self.glfw.get_win32_window(self.window))
        if sys.platform == "darwin":
            ptr = self.glfw.get_cocoa_window(self.window)
            if not ptr:
                return 0
            import objc

            ns_window = objc.objc_object(c_void_p=ptr)
            return int(ns_window.windowNumber())
        return 0

    def _cocoa_window_object(self):
        if self.window is None or self.glfw is None:
            return None
        ptr = self.glfw.get_cocoa_window(self.window)
        if not ptr:
            return None
        import objc

        return objc.objc_object(c_void_p=ptr)

    def _hide_windows_system_cursor(self) -> None:
        """Keep the OS pointer hidden over the Local Viewer window."""
        if (
            sys.platform != "win32"
            or self.window is None
            or self.config.cursor_passthrough
        ):
            return
        cursor_attr = getattr(self.glfw, "CURSOR", None)
        hidden_mode = getattr(self.glfw, "CURSOR_HIDDEN", None)
        if cursor_attr is None or hidden_mode is None:
            return
        try:
            self.glfw.set_input_mode(self.window, cursor_attr, hidden_mode)
        except Exception:
            pass

    def poll_events(self) -> None:
        self._read_media_state()
        self.glfw.poll_events()
        self._poll_media_pointer()
        self._refresh_media_textures()
        if self.glfw.window_should_close(self.window):
            raise StopIteration
        self._keep_fullscreen_visible()
        if sys.platform == "darwin" and self._exclusive_fullscreen:
            pin_macos_viewer_window(
                self.window,
                fullscreen=True,
                show_in_app_switcher=self.config.show_in_app_switcher,
            )
        self._sync_media_passthrough()
        self._hide_windows_system_cursor()
        if self.config.cursor_passthrough and self._cursor_overlay_ready():
            update_native_cursor_suppression()

    def _configure_persistent_fullscreen(self) -> None:
        if sys.platform != "win32" or self.window is None:
            return
        try:
            import ctypes
            from ctypes import wintypes

            self._win32_hwnd = int(self.glfw.get_win32_window(self.window))
            self._win32_user32 = ctypes.windll.user32
            self._win32_user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            self._win32_user32.SetWindowPos.restype = wintypes.BOOL
            self._win32_user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
            self._win32_user32.ShowWindowAsync.restype = wintypes.BOOL
            self._win32_user32.IsIconic.argtypes = [wintypes.HWND]
            self._win32_user32.IsIconic.restype = wintypes.BOOL
            self._win32_user32.IsWindowVisible.argtypes = [wintypes.HWND]
            self._win32_user32.IsWindowVisible.restype = wintypes.BOOL
            self._win32_user32.MonitorFromWindow.argtypes = [
                wintypes.HWND,
                wintypes.DWORD,
            ]
            self._win32_user32.MonitorFromWindow.restype = wintypes.HANDLE
            self._win32_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            self._win32_user32.GetWindowLongW.restype = ctypes.c_long
            self._win32_user32.SetWindowLongW.argtypes = [
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_long,
            ]
            self._win32_user32.SetWindowLongW.restype = ctypes.c_long
            style = self._win32_user32.GetWindowLongW(self._win32_hwnd, -16)
            style &= ~(0x00020000 | 0x00010000)
            self._win32_user32.SetWindowLongW(self._win32_hwnd, -16, style)
            extended_style = self._win32_user32.GetWindowLongW(
                self._win32_hwnd, -20
            )
            extended_style |= 0x00000008 | 0x08000000
            extended_style = configure_taskbar_window_style(
                extended_style,
                show_taskbar_button=self.config.show_taskbar_button,
            )
            if self.config.cursor_passthrough:
                extended_style |= 0x00000020  # WS_EX_TRANSPARENT for cursor passthrough
            self._win32_user32.SetWindowLongW(
                self._win32_hwnd, -20, extended_style
            )
            self._refresh_win32_monitor()
            self._set_win32_topmost(self._exclusive_fullscreen)
            if self.config.cursor_passthrough:
                set_window_mouse_passthrough(
                    self.window,
                    True,
                    hide_cursor_overlay=self._cursor_overlay_ready(),
                )
        except Exception as exc:
            self._win32_hwnd = 0
            self._win32_hmonitor = 0
            self._win32_user32 = None
            print(
                "[VulkanLocalViewer] Persistent fullscreen unavailable: "
                f"{type(exc).__name__}",
                flush=True,
            )

    def _refresh_win32_monitor(self) -> int:
        if not self._win32_hwnd or self._win32_user32 is None:
            self._win32_hmonitor = 0
            return 0
        handle = self._win32_user32.MonitorFromWindow(self._win32_hwnd, 2)
        self._win32_hmonitor = int(handle or 0)
        return self._win32_hmonitor

    def _set_win32_topmost(self, enabled: bool) -> None:
        if not self._win32_hwnd or self._win32_user32 is None:
            return
        import ctypes

        insert_after = -1 if enabled else -2
        flags = 0x0001 | 0x0002 | 0x0010 | 0x0020 | 0x0200
        if not self._capture_window_registration_pending:
            flags |= 0x0040  # SWP_SHOWWINDOW
        self._win32_user32.SetWindowPos(
            ctypes.c_void_p(self._win32_hwnd),
            ctypes.c_void_p(insert_after),
            0,
            0,
            0,
            0,
            flags,
        )

    def show_capture_window_after_first_present(self) -> None:
        if not self._capture_window_registration_pending or self.window is None:
            return
        self.glfw.show_window(self.window)
        self._capture_window_registration_pending = False
        if self.config.cursor_passthrough:
            set_window_mouse_passthrough(
                self.window,
                True,
                hide_cursor_overlay=self._cursor_overlay_ready(),
            )
        if self._exclusive_fullscreen:
            self._set_win32_topmost(True)

    def _keep_fullscreen_visible(self) -> None:
        if not self._exclusive_fullscreen or not self._win32_hwnd:
            return
        if self._capture_window_registration_pending:
            # The output window stays hidden until the first presented frame;
            # the WGC session starts with it in its exclusion list.
            return
        now = time.perf_counter()
        if now - self._last_visibility_enforce < 0.1:
            return
        self._last_visibility_enforce = now
        user32 = self._win32_user32
        hwnd = self._win32_hwnd
        visible = bool(user32.IsWindowVisible(hwnd))
        iconic = bool(user32.IsIconic(hwnd))
        topmost = bool(user32.GetWindowLongW(hwnd, -20) & 0x00000008)
        if should_restore_persistent_fullscreen(
            self._exclusive_fullscreen, visible, iconic, topmost
        ):
            if iconic or not visible:
                user32.ShowWindowAsync(hwnd, 4)
            self._set_win32_topmost(True)

    def _set_exclusive_fullscreen(self, enabled: bool) -> None:
        glfw = self.glfw
        if self.window is None or self._target_monitor is None:
            return
        if enabled:
            if self._exclusive_fullscreen:
                return
            x, y = glfw.get_window_pos(self.window)
            width, height = glfw.get_window_size(self.window)
            self._windowed_rect = (int(x), int(y), int(width), int(height))
            mode = glfw.get_video_mode(self._target_monitor)
            monitor_x, monitor_y = glfw.get_monitor_pos(self._target_monitor)
            glfw.set_window_attrib(self.window, glfw.DECORATED, glfw.FALSE)
            glfw.set_window_pos(self.window, int(monitor_x), int(monitor_y))
            glfw.set_window_size(
                self.window, int(mode.size.width), int(mode.size.height)
            )
            self._exclusive_fullscreen = True
            if not self._win32_hwnd:
                self._configure_persistent_fullscreen()
            self._refresh_win32_monitor()
            self._set_win32_topmost(True)
            if self.config.cursor_passthrough:
                set_window_mouse_passthrough(
                    self.window,
                    True,
                    hide_cursor_overlay=self._cursor_overlay_ready(),
                )
        else:
            if not self._exclusive_fullscreen:
                return
            self._exclusive_fullscreen = False
            self._set_win32_topmost(False)
            x, y, width, height = self._windowed_rect
            glfw.set_window_attrib(self.window, glfw.DECORATED, glfw.TRUE)
            glfw.set_window_pos(self.window, x, y)
            glfw.set_window_size(self.window, width, height)
        if sys.platform == "darwin":
            pin_macos_viewer_window(
                self.window,
                fullscreen=enabled,
                show_in_app_switcher=self.config.show_in_app_switcher,
            )
        if self.device is not None:
            self.recreate_swapchain()
        print(
            f"[VulkanLocalViewer] Display fullscreen: {'on' if enabled else 'off'} "
            "(Alt+Enter)",
            flush=True,
        )

    def _report_present_fps(self, fps: float, frame_count: int) -> int | None:
        self._refresh_content_rate()
        capture_target = (
            self.config.on_sbs_fps(
                self._content_fps, self._content_frame_count
            )
            if self.config.on_sbs_fps is not None
            else None
        )
        if (
            not self._display_refresh_warning_reported
            and self._exclusive_fullscreen
            and display_refresh_warning_needed(self._output_refresh_hz, fps)
        ):
            self._display_refresh_warning_reported = True
            callback = self.config.on_display_refresh_warning
            if callback is not None:
                callback(self._output_refresh_hz, fps)
        if (
            not self._capture_refresh_warning_reported
            and capture_target is not None
            and capture_refresh_warning_needed(
                self._input_refresh_hz, capture_target
            )
        ):
            self._capture_refresh_warning_reported = True
            callback = self.config.on_capture_refresh_warning
            if callback is not None:
                callback(self._input_refresh_hz, int(capture_target))
        show_fps = (
            bool(self.config.show_fps_provider())
            if self.config.show_fps_provider is not None
            else self.config.show_fps
        )
        if self._fps_overlay is not None:
            self._fps_overlay.set_enabled(
                show_fps and self._fps_overlay_swapchain_supported
            )
        upstream_provider = getattr(self, "upstream_fps_provider", None)
        if callable(upstream_provider):
            try:
                self._upstream_fps = max(0.0, float(upstream_provider()))
            except (TypeError, ValueError, RuntimeError):
                self._upstream_fps = 0.0
        load_provider = getattr(self, "sys_load_provider", None)
        if callable(load_provider):
            try:
                load = load_provider()
                self._load_snapshot = dict(load) if load else {}
                self._gpu_util = load.get("gpu")
                self._gpu_util_max = load.get("gpu_max")
            except (AttributeError, RuntimeError, TypeError, ValueError):
                self._load_snapshot = {}
                self._gpu_util = None
                self._gpu_util_max = None
        benchmark_fps = os.environ.get("D2S_BENCHMARK", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not show_fps and not benchmark_fps:
            return capture_target
        target_text = (
            f" capture_target={capture_target}" if capture_target is not None else ""
        )
        print(
            f"[VulkanLocalViewer] Present FPS: {fps:.1f}{target_text}",
            flush=True,
        )
        if show_fps:
            self._refresh_fps_overlay(fps, capture_target)
            self._log_present_metrics(fps, capture_target)
        if not self._exclusive_fullscreen:
            self.glfw.set_window_title(
                self.window, f"{self.config.title} | {fps:.1f} FPS"
            )
        return capture_target

    def _log_present_metrics(
        self, fps: float, capture_target: int | None
    ) -> None:
        """Emit stable key/value playback metrics for offline analysis."""
        latency = sorted(self._latency_history)
        parts = [
            f"present_fps={float(fps):.2f}",
            f"content_fps={self.content_fps():.2f}",
            f"present_unique_fps={float(fps) * (1.0 - self.reuse_ratio()):.2f}",
            f"present_repeat_fps={float(fps) * self.reuse_ratio():.2f}",
            f"reuse={self.reuse_ratio():.4f}",
            f"latency_ms={self.latency_ms():.2f}",
            f"avg_latency_ms={self.avg_latency_ms():.2f}",
            f"latency_samples={len(self._latency_history)}",
            f"latency_anchor={self._latency_anchor}",
            f"display_hz={int(self._output_refresh_hz)}",
        ]
        if self._upstream_fps > 0.0:
            parts.append(f"upstream_fps={self._upstream_fps:.2f}")
        parts.extend(format_load_fields(self._load_snapshot))
        if latency:
            parts.extend(
                (
                    f"latency_p50_ms={self._sample_percentile(latency, 0.50):.2f}",
                    f"latency_p95_ms={self._sample_percentile(latency, 0.95):.2f}",
                    f"latency_p99_ms={self._sample_percentile(latency, 0.99):.2f}",
                    f"latency_max_ms={latency[-1]:.2f}",
                )
            )
        thread_counts = {
            int(item["metal_warp_threads"])
            for item in self._latency_stage_history
            if item.get("metal_warp_threads", 0) > 0
        }
        if len(thread_counts) == 1:
            parts.append(f"metal_warp_threads={next(iter(thread_counts))}")
        if self._latency_stage_history:
            alias_samples = [
                item["native_coreml_metal_vulkan_alias"]
                for item in self._latency_stage_history
                if "native_coreml_metal_vulkan_alias" in item
            ]
            if alias_samples:
                parts.append(
                    f"metal_vulkan_alias_ratio={sum(alias_samples) / len(alias_samples):.3f}"
                )
                parts.append(
                    "metal_vulkan_ring_fallbacks="
                    f"{sum(item.get('native_coreml_ring_fallback', 0.0) for item in self._latency_stage_history)}"
                )
        if self._present_phase_target_ms is not None:
            parts.extend(
                (
                    f"present_phase_target_ms={self._present_phase_target_ms:.2f}",
                    f"present_phase_adjustment_ms={self._present_phase_adjustment_ms:.3f}",
                )
            )
        if self._latency_stage_history:
            source_time = self._latency_stage_history[-1].get(
                "sck_presentation_time"
            )
            if source_time is not None:
                parts.append(f"sck_presentation_time={source_time:.6f}")
        for name in (
            "capture_to_runtime_start_ms",
            "capture_to_runtime_ready_ms",
            "capture_wait_ms",
            "sck_callback_to_runtime_ms",
            "runtime_execution_ms",
            "runtime_gpu_wait_ms",
            "runtime_completion_ms",
            "depth_total_ms",
            "depth_preprocess_ms",
            "depth_model_ms",
            "depth_postprocess_ms",
            "synthesis_ms",
            "pack_ms",
            "openxr_render_ms",
            "depth_age_ms",
            "metal_synthesis_gpu_ms",
            "metal_handoff_copy_ms",
            "viewer_queue_ms",
            "present_call_ms",
            "viewer_ready_wait_ms",
            "vk_fence_wait_ms",
            "vk_acquire_ms",
            "vk_upload_ms",
            "vk_record_ms",
            "vk_record_cpu_ms",
            "vk_monitor_size_ms",
            "vk_overlay_ms",
            "vk_overlay_upload_ms",
            "vk_submit_ms",
            "vk_submit_cpu_ms",
            "vk_present_ms",
            "vk_total_ms",
        ):
            samples = sorted(
                item[name]
                for item in self._latency_stage_history
                if name in item
            )
            if samples:
                parts.append(
                    f"{name}_p95={self._sample_percentile(samples, 0.95):.2f}"
                )
        if capture_target is not None:
            parts.append(f"capture_target={int(capture_target)}")
        parts.extend(
            (
                f"present_total={self._present_cumulative_total}",
                f"reuse_total={self._reuse_cumulative_total}",
            )
        )
        print(f"[D2S_METRICS] {' '.join(parts)}", flush=True)

    @staticmethod
    def _sample_percentile(samples: list[float], quantile: float) -> float:
        if not samples:
            return 0.0
        position = (len(samples) - 1) * min(1.0, max(0.0, float(quantile)))
        lower = int(position)
        upper = min(lower + 1, len(samples) - 1)
        fraction = position - lower
        return samples[lower] + (samples[upper] - samples[lower]) * fraction

    def record_frame_latency(
        self,
        capture_start_time: float | None,
        *,
        stage_timing: dict[str, float] | None = None,
        anchor_time: float | None = None,
    ) -> None:
        """Record frame availability through successful present submission.

        Callback/return stamps must share capture's perf_counter clock and lie
        within the capture-start/present interval. D2S_LATENCY_ANCHOR=poll (or
        start/legacy) keeps the old start anchor for comparable A/B samples.
        Changing the metric anchor does not establish a performance improvement.
        """
        if capture_start_time is None:
            return
        try:
            started = float(capture_start_time)
        except (TypeError, ValueError):
            return
        if not (started > 0.0) or started != started or started == float("inf"):
            return
        now = time.perf_counter()
        timing = stage_timing or {}
        try:
            presented_at = float(timing.get("presented_at", now))
        except (TypeError, ValueError):
            presented_at = now
        if math.isfinite(presented_at) and started <= presented_at <= now:
            now = presented_at
        if now < started:
            return
        label = "poll"
        if os.environ.get("D2S_LATENCY_ANCHOR", "callback").strip().lower() not in {"poll", "start", "legacy"}:
            for candidate_label, value in (
                ("sck_callback", timing.get("sck_callback_time")),
                ("capture_return", timing.get("capture_poll_returned_at")),
                ("callback", anchor_time),
            ):
                try:
                    candidate = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(candidate) and started <= candidate <= now:
                    started, label = candidate, candidate_label
                    break
        latency_ms = (now - started) * 1000.0
        if not (latency_ms > 0.0) or latency_ms > 10_000.0:
            return
        if label != self._latency_anchor:
            # Never label percentiles from a previous clock anchor as new data.
            self._latency_history.clear()
        self._latency_anchor = label
        self._last_latency_ms = latency_ms
        self._latency_history.append(latency_ms)
        if len(self._latency_history) > self._latency_history_max:
            del self._latency_history[0]
        if stage_timing:
            sample = {}
            for key in (
                "capture_to_runtime_start_ms",
                "capture_to_runtime_ready_ms",
                "capture_wait_ms",
                "sck_callback_to_runtime_ms",
                "runtime_execution_ms",
                "runtime_gpu_wait_ms",
                "runtime_completion_ms",
                "depth_total_ms",
                "depth_preprocess_ms",
                "depth_model_ms",
                "depth_postprocess_ms",
                "synthesis_ms",
                "pack_ms",
                "openxr_render_ms",
                "depth_age_ms",
                "metal_synthesis_gpu_ms",
                "metal_handoff_copy_ms",
                "metal_warp_threads",
                "native_coreml_metal_vulkan_alias",
                "native_coreml_ring_fallback",
                "native_coreml_host_handoff_copy_count",
                "native_coreml_gpu_copy_count",
                "sck_presentation_time",
                "viewer_queue_ms",
                "present_call_ms",
                "viewer_ready_wait_ms",
                "vk_fence_wait_ms",
                "vk_acquire_ms",
                "vk_upload_ms",
                "vk_record_ms",
                "vk_record_cpu_ms",
                "vk_monitor_size_ms",
                "vk_overlay_ms",
                "vk_overlay_upload_ms",
                "vk_submit_ms",
                "vk_submit_cpu_ms",
                "vk_present_ms",
                "vk_total_ms",
            ):
                try:
                    value = float(stage_timing[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if value >= 0.0 and value < 10_000.0:
                    sample[key] = value
            if sample:
                self._latency_stage_history.append(sample)
                if len(self._latency_stage_history) > self._latency_stage_history_max:
                    del self._latency_stage_history[0]
                if "viewer_queue_ms" in sample:
                    self._present_queue_wait_ms.append(sample["viewer_queue_ms"])
                    if len(self._present_queue_wait_ms) > 120:
                        del self._present_queue_wait_ms[0]
                ready_at = stage_timing.get("viewer_ready_at")
                if ready_at is not None:
                    try:
                        phase = float(ready_at) % (1.0 / 60.0)
                    except (TypeError, ValueError):
                        phase = None
                    if phase is not None:
                        self._present_ready_phases.append(phase)
                        if len(self._present_ready_phases) > 120:
                            del self._present_ready_phases[0]

    def calibrate_present_deadline(
        self,
        next_deadline: float,
        refresh_hz: float = 60.0,
    ) -> float:
        """Nudge deadline phase toward the recent producer phase when needed."""
        if len(self._present_ready_phases) < 120 or len(self._present_queue_wait_ms) < 120:
            return next_deadline
        queue_wait_p95 = self._sample_percentile(
            sorted(self._present_queue_wait_ms), 0.95
        )
        if queue_wait_p95 <= 2.0:
            return next_deadline
        interval = 1.0 / max(20.0, float(refresh_hz))
        angles = [phase * (2.0 * math.pi / interval) for phase in self._present_ready_phases]
        sine = sum(math.sin(angle) for angle in angles)
        cosine = sum(math.cos(angle) for angle in angles)
        if math.hypot(sine, cosine) / len(angles) < 0.1:
            return next_deadline
        ready_phase = (math.atan2(sine, cosine) % (2.0 * math.pi)) * interval / (
            2.0 * math.pi
        )
        # Target the recent 99th-percentile preparation phase instead of the
        # circular mean. A lower percentile can leave late frames just past
        # the deadline, forcing a full refresh of added latency.
        phase_offsets = sorted(
            (phase - ready_phase + interval / 2.0) % interval - interval / 2.0
            for phase in self._present_ready_phases
        )
        ready_p99 = self._sample_percentile(phase_offsets, 0.99)
        target_phase = (ready_phase + ready_p99 + 0.001) % interval
        self._present_phase_target_ms = target_phase * 1000.0
        current_phase = next_deadline % interval
        if current_phase < 1e-9 or interval - current_phase < 1e-9:
            current_phase = 0.0
        delta = (target_phase - current_phase + interval / 2.0) % interval - interval / 2.0
        adjustment = min(0.0001, max(-0.0001, delta))
        self._present_phase_adjustment_ms = adjustment * 1000.0
        return next_deadline + adjustment

    def record_present(self, reused: bool) -> None:
        """Count successful submissions and those that replay cached content."""
        self._present_total += 1
        self._present_cumulative_total += 1
        if reused:
            self._present_reused += 1
            self._reuse_cumulative_total += 1

    def content_fps(self) -> float:
        """Return the rate of presents carrying new content."""
        return self._content_fps

    def reuse_ratio(self) -> float:
        """Return the recent fraction of presents that reused a cached frame."""
        return self._reuse_ratio

    def _refresh_content_rate(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._present_window_start
        if elapsed < 0.5:
            return
        total = self._present_total
        fresh = total - self._present_reused
        self._content_fps = fresh / elapsed
        self._content_frame_count = fresh
        self._reuse_ratio = self._present_reused / total if total else 0.0
        self._present_total = 0
        self._present_reused = 0
        self._present_window_start = now

    def latency_ms(self) -> float:
        return self._last_latency_ms

    def avg_latency_ms(self) -> float:
        if not self._latency_history:
            return 0.0
        return sum(self._latency_history) / len(self._latency_history)

    def _refresh_fps_overlay(
        self, fps: float, capture_target: int | None
    ) -> None:
        overlay = self._fps_overlay
        if overlay is None or not overlay.available or not overlay.enabled:
            return
        panel = build_fps_panel_rgba(
            present_fps=fps,
            capture_target=capture_target,
            latency_ms=self.latency_ms(),
            avg_latency_ms=self.avg_latency_ms(),
            content_fps=self.content_fps(),
            reuse_ratio=self.reuse_ratio(),
            source_fps=self._upstream_fps if self._upstream_fps > 0.0 else None,
            gpu_util=self._gpu_util,
            gpu_util_max=self._gpu_util_max,
        )
        if panel is None:
            return
        overlay.set_panel(panel)
        if not self._fps_overlay_reported:
            self._fps_overlay_reported = True
            print("[VulkanLocalViewer] On-screen FPS overlay active", flush=True)

    def _create_device(self) -> None:
        vk, glfw = self.vk, self.glfw
        extensions = list(glfw.get_required_instance_extensions() or [])
        available_instance_extensions = {
            prop.extensionName for prop in vk.vkEnumerateInstanceExtensionProperties(None)
        }
        properties2_extension = "VK_KHR_get_physical_device_properties2"
        if (
            properties2_extension in available_instance_extensions
            and properties2_extension not in extensions
        ):
            extensions.append(properties2_extension)
        request_full_screen_exclusive = should_request_full_screen_exclusive(
            self.config.fullscreen,
            self.config.capture_compatible_fullscreen,
        )
        if (
            request_full_screen_exclusive
            and sys.platform == "win32"
            and FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION
            in available_instance_extensions
            and FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION not in extensions
        ):
            extensions.append(FULL_SCREEN_EXCLUSIVE_INSTANCE_EXTENSION)
        # Through a Vulkan loader, MoltenVK physical devices are only listed
        # when portability enumeration is explicitly enabled.
        instance_flags = 0
        if (
            sys.platform == "darwin"
            and "VK_KHR_portability_enumeration" in available_instance_extensions
        ):
            extensions.append("VK_KHR_portability_enumeration")
            instance_flags = 0x00000001  # VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        app_info = vk.VkApplicationInfo(
            sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=self.config.title,
            applicationVersion=1,
            pEngineName="Desktop2Stereo",
            engineVersion=1,
            apiVersion=vk.VK_API_VERSION_1_0,
        )
        self.instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            flags=instance_flags,
            pApplicationInfo=app_info,
            enabledExtensionCount=len(extensions),
            ppEnabledExtensionNames=extensions,
        ), None)
        surface_ptr = vk.ffi.new("VkSurfaceKHR *")
        result = glfw.create_window_surface(self.instance, self.window, None, surface_ptr)
        if result != vk.VK_SUCCESS:
            raise RuntimeError(f"glfwCreateWindowSurface failed ({result})")
        self.surface = surface_ptr[0]
        present_candidates: list[tuple[Any, str, int, int]] = []
        for candidate in vk.vkEnumeratePhysicalDevices(self.instance):
            available = {prop.extensionName for prop in vk.vkEnumerateDeviceExtensionProperties(candidate, None)}
            if "VK_KHR_swapchain" not in available:
                continue
            for index, props in enumerate(vk.vkGetPhysicalDeviceQueueFamilyProperties(candidate)):
                if props.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT and self._surface_support(candidate, index):
                    name = str(vk.vkGetPhysicalDeviceProperties(candidate).deviceName)
                    adapter_luid = _query_adapter_luid(vk, candidate)
                    present_candidates.append(
                        (candidate, name, index, int(adapter_luid or 0))
                    )
                    break
        selected, self._gpu_interop_allowed = _choose_present_device_candidate(
            present_candidates,
            self.config.inference_gpu_name,
            self.config.inference_gpu_luid,
        )
        if selected is not None:
            (
                self.physical_device,
                selected_name,
                self.queue_family,
                self._adapter_luid,
            ) = selected
            inference_name = str(self.config.inference_gpu_name or "").strip()
            inference_luid = int(self.config.inference_gpu_luid or 0)
            if (inference_name or inference_luid) and not self._gpu_interop_allowed:
                expected_text = (
                    f"0x{inference_luid:016x}" if inference_luid else "unknown"
                )
                selected_text = (
                    f"0x{self._adapter_luid:016x}"
                    if self._adapter_luid
                    else "unknown"
                )
                print(
                    "[VulkanLocalViewer] Inference/presentation adapter identity "
                    f"not matched (inference_luid={expected_text}, "
                    f"presentation_luid={selected_text}, "
                    f"inference_gpu='{inference_name or 'unknown'}', "
                    f"presentation_gpu='{selected_name}'); using host upload",
                    flush=True,
                )
            else:
                selected_text = (
                    f"0x{self._adapter_luid:016x}"
                    if self._adapter_luid
                    else "unknown"
                )
                print(
                    f"[VulkanLocalViewer] Selected Vulkan adapter: {selected_name} "
                    f"luid={selected_text}"
                    + (" (matches inference GPU)" if inference_luid else ""),
                    flush=True,
                )
        if self.physical_device is None:
            raise RuntimeError("no Vulkan graphics/present queue available for local viewer")
        available = {
            prop.extensionName
            for prop in vk.vkEnumerateDeviceExtensionProperties(self.physical_device, None)
        }
        interop = (
            *VulkanExportableImage.required_device_extensions(),
            *VulkanExportableSemaphore.required_device_extensions(),
        )
        self._interop_extensions = tuple(name for name in interop if name in available)
        self._metal_objects_enabled = bool(
            sys.platform == "darwin" and VK_EXT_METAL_OBJECTS in available
        )
        exclusive_capable, exclusive_missing = full_screen_exclusive_capability(
            available_instance_extensions,
            available,
        )
        self._full_screen_exclusive_enabled = bool(
            request_full_screen_exclusive and exclusive_capable
        )
        direct_display_supported, direct_display_missing = direct_display_capability(
            available_instance_extensions,
            available,
        )
        if not direct_display_supported:
            if self.config.fullscreen and self._full_screen_exclusive_enabled:
                fallback_mode = "Win32 Vulkan full-screen exclusive"
            elif self.config.fullscreen:
                fallback_mode = "persistent borderless Vulkan fullscreen"
            else:
                fallback_mode = "Vulkan window preview"
            print(
                "[VulkanLocalViewer] Vulkan raw direct-display unavailable: missing "
                f"{', '.join(direct_display_missing)}; using {fallback_mode}",
                flush=True,
            )
        if self.config.fullscreen and self.config.capture_compatible_fullscreen:
            print(
                "[VulkanLocalViewer] Capture-compatible DWM borderless fullscreen "
                "active; VK_EXT_full_screen_exclusive disabled",
                flush=True,
            )
        elif self.config.fullscreen and not self._full_screen_exclusive_enabled:
            print(
                "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive unavailable: "
                f"missing {', '.join(exclusive_missing)}; using persistent borderless "
                "fullscreen",
                flush=True,
            )
        enabled_extensions = ["VK_KHR_swapchain", *self._interop_extensions]
        if self._metal_objects_enabled:
            enabled_extensions.append(VK_EXT_METAL_OBJECTS)
        latest_ready_extension = next(
            (name for name in FIFO_LATEST_READY_DEVICE_EXTENSIONS if name in available),
            None,
        )
        if latest_ready_extension is not None:
            enabled_extensions.append(latest_ready_extension)
        if self._full_screen_exclusive_enabled:
            enabled_extensions.append(FULL_SCREEN_EXCLUSIVE_DEVICE_EXTENSION)
        queue_info = vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
            queueCount=1,
            pQueuePriorities=[1.0],
        )
        self.device = vk.vkCreateDevice(self.physical_device, vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount=1,
            pQueueCreateInfos=[queue_info],
            enabledExtensionCount=len(enabled_extensions),
            ppEnabledExtensionNames=enabled_extensions,
        ), None)
        self.queue = vk.vkGetDeviceQueue(self.device, self.queue_family, 0)
        self.command_pool = vk.vkCreateCommandPool(self.device, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        ), None)
        self.command_buffer = vk.vkAllocateCommandBuffers(self.device, vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.command_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        ))[0]

    def _instance_function(self, name: bytes, signature: str) -> Any:
        proc = self.vk.lib.vkGetInstanceProcAddr(self.instance, name)
        if proc == self.vk.ffi.NULL:
            raise RuntimeError(f"Vulkan instance function unavailable: {name.decode()}")
        return self.vk.ffi.cast(signature, proc)

    def _device_function(self, name: bytes, signature: str) -> Any:
        proc = self.vk.lib.vkGetDeviceProcAddr(self.device, name)
        if proc == self.vk.ffi.NULL:
            raise RuntimeError(f"Vulkan device function unavailable: {name.decode()}")
        return self.vk.ffi.cast(signature, proc)

    def _surface_support(self, physical_device: Any, queue_family: int) -> bool:
        output = self.vk.ffi.new("VkBool32 *")
        function = self._instance_function(
            b"vkGetPhysicalDeviceSurfaceSupportKHR",
            "VkResult(*)(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32 *)",
        )
        if int(function(physical_device, queue_family, self.surface, output)) != int(self.vk.VK_SUCCESS):
            return False
        return bool(output[0])

    def _full_screen_exclusive_chain(self) -> Any | None:
        if (
            not self._full_screen_exclusive_enabled
            or not self._exclusive_fullscreen
            or not self._refresh_win32_monitor()
        ):
            return None
        vk = self.vk
        win32_info = vk.VkSurfaceFullScreenExclusiveWin32InfoEXT(
            hmonitor=vk.ffi.cast("HMONITOR", self._win32_hmonitor),
        )
        return vk.VkSurfaceFullScreenExclusiveInfoEXT(
            pNext=win32_info,
            fullScreenExclusive=vk.VK_FULL_SCREEN_EXCLUSIVE_APPLICATION_CONTROLLED_EXT,
        )

    def _query_surface_capabilities(self) -> tuple[Any, Any | None]:
        vk = self.vk
        exclusive_chain = self._full_screen_exclusive_chain()
        if exclusive_chain is not None:
            support = vk.VkSurfaceCapabilitiesFullScreenExclusiveEXT()
            caps2 = vk.VkSurfaceCapabilities2KHR(pNext=support)
            surface_info = vk.VkPhysicalDeviceSurfaceInfo2KHR(
                pNext=exclusive_chain,
                surface=self.surface,
            )
            try:
                get_caps2 = self._instance_function(
                    b"vkGetPhysicalDeviceSurfaceCapabilities2KHR",
                    "VkResult(*)(VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR *, VkSurfaceCapabilities2KHR *)",
                )
                result = int(
                    get_caps2(
                        self.physical_device,
                        vk.ffi.addressof(surface_info),
                        vk.ffi.addressof(caps2),
                    )
                )
                if result == int(vk.VK_SUCCESS) and bool(
                    support.fullScreenExclusiveSupported
                ):
                    self._full_screen_exclusive_requested = True
                    selected_caps = caps2.surfaceCapabilities
                    if (
                        int(selected_caps.currentExtent.width) > 0
                        and int(selected_caps.currentExtent.height) > 0
                    ):
                        self._surface_capabilities_owner = (
                            caps2,
                            support,
                            surface_info,
                            exclusive_chain,
                        )
                        return selected_caps, exclusive_chain
                    # Some Win32 drivers briefly return a zero extent while the
                    # newly shown fullscreen window is settling. Keep the
                    # exclusive policy but use the legacy surface extent.
                    self.glfw.poll_events()
                    caps = vk.ffi.new("VkSurfaceCapabilitiesKHR *")
                    get_caps = self._instance_function(
                        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
                        "VkResult(*)(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR *)",
                    )
                    if int(
                        get_caps(self.physical_device, self.surface, caps)
                    ) == int(vk.VK_SUCCESS):
                        self._surface_capabilities_owner = (
                            caps,
                            caps2,
                            support,
                            surface_info,
                            exclusive_chain,
                        )
                        return caps[0], exclusive_chain
                reason = (
                    f"surface query failed ({result})"
                    if result != int(vk.VK_SUCCESS)
                    else "selected display does not support exclusive access"
                )
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            if not self._full_screen_exclusive_notice_reported:
                self._full_screen_exclusive_notice_reported = True
                print(
                    "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive "
                    f"unavailable for this surface: {reason}; using persistent "
                    "borderless fullscreen",
                    flush=True,
                )

        self._full_screen_exclusive_requested = False
        caps = vk.ffi.new("VkSurfaceCapabilitiesKHR *")
        get_caps = self._instance_function(
            b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
            "VkResult(*)(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR *)",
        )
        if int(get_caps(self.physical_device, self.surface, caps)) != int(
            vk.VK_SUCCESS
        ):
            raise RuntimeError("could not query Vulkan surface capabilities")
        self._surface_capabilities_owner = caps
        return caps[0], None

    def _create_swapchain(self) -> None:
        vk = self.vk
        caps, exclusive_chain = self._query_surface_capabilities()
        get_formats = self._instance_function(b"vkGetPhysicalDeviceSurfaceFormatsKHR", "VkResult(*)(VkPhysicalDevice, VkSurfaceKHR, uint32_t *, VkSurfaceFormatKHR *)")
        format_count = vk.ffi.new("uint32_t *")
        get_formats(self.physical_device, self.surface, format_count, vk.ffi.NULL)
        formats = vk.ffi.new("VkSurfaceFormatKHR[]", int(format_count[0]))
        get_formats(self.physical_device, self.surface, format_count, formats)
        get_modes = self._instance_function(b"vkGetPhysicalDeviceSurfacePresentModesKHR", "VkResult(*)(VkPhysicalDevice, VkSurfaceKHR, uint32_t *, VkPresentModeKHR *)")
        mode_count = vk.ffi.new("uint32_t *")
        get_modes(self.physical_device, self.surface, mode_count, vk.ffi.NULL)
        modes = vk.ffi.new("VkPresentModeKHR[]", int(mode_count[0]))
        get_modes(self.physical_device, self.surface, mode_count, modes)
        fmt, is_srgb = choose_srgb_surface_format(formats, vk)
        self.swapchain_format = int(fmt.format)
        self.source_format = getattr(
            vk,
            LOCAL_VIEWER_SOURCE_FORMAT if is_srgb else "VK_FORMAT_R8G8B8A8_UNORM",
        )
        if int(self.source_format) != self.swapchain_format:
            print(
                "[VulkanLocalViewer] Source/swapchain formats differ; using "
                "format-converting blit "
                f"(source={int(self.source_format)}, swapchain={self.swapchain_format})",
                flush=True,
            )
        if not is_srgb:
            print(
                "[VulkanLocalViewer] Surface has no sRGB format; using UNORM "
                "source fallback to preserve display-referred bytes",
                flush=True,
            )
        present_mode = choose_present_mode(
            modes,
            vk,
            vsync=self.config.vsync,
            full_screen_exclusive=self._full_screen_exclusive_requested,
            ordered=str(self.config.capture_mode).casefold() in {"file", "video"},
        )
        present_mode_name = {
            int(getattr(vk, "VK_PRESENT_MODE_FIFO_KHR", -1)): "FIFO",
            int(getattr(vk, "VK_PRESENT_MODE_FIFO_RELAXED_KHR", -1)): "FIFO_RELAXED",
            int(getattr(vk, "VK_PRESENT_MODE_MAILBOX_KHR", -1)): "MAILBOX",
            int(getattr(vk, "VK_PRESENT_MODE_IMMEDIATE_KHR", -1)): "IMMEDIATE",
            int(getattr(vk, "VK_PRESENT_MODE_FIFO_LATEST_READY_KHR", VK_PRESENT_MODE_FIFO_LATEST_READY)):
                "FIFO_LATEST_READY",
        }.get(int(present_mode), str(int(present_mode)))
        print(
            "[VulkanLocalViewer] Present mode: "
            f"{present_mode_name} vsync={bool(self.config.vsync)}",
            flush=True,
        )
        if caps.currentExtent.width != 0xFFFFFFFF:
            extent = caps.currentExtent
        else:
            width, height = self.glfw.get_framebuffer_size(self.window)
            extent = vk.VkExtent2D(
                width=max(caps.minImageExtent.width, min(caps.maxImageExtent.width, width)),
                height=max(caps.minImageExtent.height, min(caps.maxImageExtent.height, height)),
            )
        count = max(2, caps.minImageCount + 1)
        if caps.maxImageCount:
            count = min(count, caps.maxImageCount)
        image_usage = vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT
        overlay_supported = True
        overlay = self._fps_overlay
        cursor_overlay = self._cursor_texture_overlay
        available_overlays = tuple(
            item
            for item in (overlay, cursor_overlay, *self._media_overlay_instances())
            if item is not None and item.available
        )
        if available_overlays:
            supported_usage = int(getattr(caps, "supportedUsageFlags", 0))
            if supported_usage & int(vk.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT):
                image_usage |= int(vk.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
            else:
                overlay_supported = False
                for item in available_overlays:
                    item.set_enabled(False)
                print(
                    "[VulkanLocalViewer] Overlay unavailable: surface "
                    "lacks COLOR_ATTACHMENT usage",
                    flush=True,
                )
        self._fps_overlay_swapchain_supported = False
        info = vk.VkSwapchainCreateInfoKHR(
            sType=vk.VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            pNext=exclusive_chain,
            surface=self.surface,
            minImageCount=count,
            imageFormat=fmt.format,
            imageColorSpace=fmt.colorSpace,
            imageExtent=extent,
            imageArrayLayers=1,
            imageUsage=image_usage,
            imageSharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
            preTransform=caps.currentTransform,
            compositeAlpha=vk.VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            presentMode=present_mode,
            clipped=True,
            oldSwapchain=vk.ffi.NULL,
        )
        output = vk.ffi.new("VkSwapchainKHR *")
        create = self._device_function(b"vkCreateSwapchainKHR", "VkResult(*)(VkDevice, const VkSwapchainCreateInfoKHR *, const VkAllocationCallbacks *, VkSwapchainKHR *)")
        result = int(create(self.device, vk.ffi.addressof(info), vk.ffi.NULL, output))
        if result != int(vk.VK_SUCCESS):
            raise RuntimeError(
                f"could not create Vulkan local-viewer swapchain ({result})"
            )
        self.swapchain = output[0]
        get_images = self._device_function(b"vkGetSwapchainImagesKHR", "VkResult(*)(VkDevice, VkSwapchainKHR, uint32_t *, VkImage *)")
        image_count = vk.ffi.new("uint32_t *")
        get_images(self.device, self.swapchain, image_count, vk.ffi.NULL)
        images = vk.ffi.new("VkImage[]", int(image_count[0]))
        get_images(self.device, self.swapchain, image_count, images)
        self.swap_images = list(images)
        self._swap_image_initialized = [False] * len(self.swap_images)
        if self.image_available is not None:
            self._create_render_finished_semaphores()
        self.extent = int(extent.width), int(extent.height)
        if available_overlays and overlay_supported:
            for item in available_overlays:
                item.on_swapchain_recreated(self.swap_images, int(fmt.format))
        if overlay is not None:
            if overlay.available and overlay_supported:
                self._fps_overlay_swapchain_supported = overlay.available
            if self._fps_overlay_swapchain_supported:
                provider = self.config.show_fps_provider
                show_fps = bool(provider()) if provider is not None else self.config.show_fps
                overlay.set_enabled(show_fps)
            elif overlay_supported and not overlay.available:
                print(
                    "[VulkanLocalViewer] On-screen FPS overlay disabled: "
                    f"{overlay.reason}",
                    flush=True,
                )
        self._acquire_full_screen_exclusive()

    def _acquire_full_screen_exclusive(self) -> bool:
        if not self._full_screen_exclusive_requested or self.swapchain is None:
            self._full_screen_exclusive_acquired = False
            return False
        try:
            acquire = self._device_function(
                b"vkAcquireFullScreenExclusiveModeEXT",
                "VkResult(*)(VkDevice, VkSwapchainKHR)",
            )
            result = int(acquire(self.device, self.swapchain))
            if result == int(self.vk.VK_SUCCESS):
                self._full_screen_exclusive_acquired = True
                print(
                    "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive active",
                    flush=True,
                )
                return True
            reason = f"Vulkan result {result}"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        self._full_screen_exclusive_acquired = False
        print(
            "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive acquisition "
            f"failed: {reason}; continuing with persistent borderless fullscreen",
            flush=True,
        )
        return False

    def _release_full_screen_exclusive(self) -> None:
        if not self._full_screen_exclusive_acquired or self.swapchain is None:
            self._full_screen_exclusive_acquired = False
            return
        try:
            release = self._device_function(
                b"vkReleaseFullScreenExclusiveModeEXT",
                "VkResult(*)(VkDevice, VkSwapchainKHR)",
            )
            result = int(release(self.device, self.swapchain))
            if result != int(self.vk.VK_SUCCESS):
                print(
                    "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive release "
                    f"returned {result}",
                    flush=True,
                )
        except Exception as exc:
            print(
                "[VulkanLocalViewer] Win32 Vulkan full-screen exclusive release "
                f"failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
        finally:
            self._full_screen_exclusive_acquired = False

    def _destroy_swapchain(self) -> None:
        # Cached submit/present structs hold swapchain image indices and
        # render-finished semaphore handles, both of which are rebuilt here.
        for source in [self._source, *self._direct_sources]:
            if source is not None and hasattr(source, "invalidate_present_caches"):
                source.invalidate_present_caches()
        self._destroy_render_finished_semaphores()
        if self.swapchain is not None:
            if self._fps_overlay is not None:
                self._fps_overlay.on_swapchain_destroyed()
            if self._cursor_texture_overlay is not None:
                self._cursor_texture_overlay.on_swapchain_destroyed()
            for media_overlay in self._media_overlay_instances():
                media_overlay.on_swapchain_destroyed()
            self._release_full_screen_exclusive()
            self._device_function(
                b"vkDestroySwapchainKHR",
                "void(*)(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks *)",
            )(self.device, self.swapchain, self.vk.ffi.NULL)
        self.swapchain = None
        self.swap_images = []
        self._swap_image_initialized = []
        self._full_screen_exclusive_requested = False

    def recreate_swapchain(self) -> bool:
        """Rebuild an out-of-date window swapchain without touching CUDA images."""
        width, height = self.glfw.get_framebuffer_size(self.window)
        if int(width) <= 0 or int(height) <= 0:
            return False
        self.vk.vkDeviceWaitIdle(self.device)
        self._destroy_swapchain()
        self._create_swapchain()
        print(
            f"[VulkanLocalViewer] Swapchain recreated: {self.extent[0]}x{self.extent[1]}",
            flush=True,
        )
        return True

    def is_swapchain_recreate_result(self, result: int) -> bool:
        return int(result) in {
            int(getattr(self.vk, "VK_ERROR_OUT_OF_DATE_KHR", -1000001004)),
            int(getattr(self.vk, "VK_SUBOPTIMAL_KHR", 1000001003)),
            int(
                getattr(
                    self.vk,
                    "VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT",
                    -1000255000,
                )
            ),
        }

    def is_swapchain_out_of_date(self, result: int) -> bool:
        return int(result) == int(
            getattr(self.vk, "VK_ERROR_OUT_OF_DATE_KHR", -1000001004)
        )

    def _create_sync(self) -> None:
        vk = self.vk
        sem_info = vk.VkSemaphoreCreateInfo(sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
        self.image_available = vk.vkCreateSemaphore(self.device, sem_info, None)
        self._create_render_finished_semaphores()
        self.fence = vk.vkCreateFence(self.device, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            flags=vk.VK_FENCE_CREATE_SIGNALED_BIT,
        ), None)

    def _create_render_finished_semaphores(self) -> None:
        vk = self.vk
        sem_info = vk.VkSemaphoreCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
        )
        self.render_finished = [
            vk.vkCreateSemaphore(self.device, sem_info, None)
            for _image in self.swap_images
        ]

    def _destroy_render_finished_semaphores(self) -> None:
        if self.device is None or self.vk is None:
            self.render_finished = []
            return
        for semaphore in self.render_finished:
            self.vk.vkDestroySemaphore(self.device, semaphore, None)
        self.render_finished = []

    def wait_for_present_ready(self) -> bool:
        """Keep events responsive and leave queued frames replaceable until the GPU is ready."""
        self.poll_events()
        if self.fence is None:
            return True
        vk = self.vk
        try:
            value = vk.vkWaitForFences(self.device, 1, [self.fence], True, 1_000_000)
        except vk.VkTimeout:
            return False
        result = int(vk.VK_SUCCESS if value is None else value)
        if result == int(vk.VK_TIMEOUT):
            return False
        if result != int(vk.VK_SUCCESS):
            raise RuntimeError(f"Vulkan local-viewer fence failed ({result})")
        # Retire only completed submissions. This also makes direct-staging
        # slots available to the packer before waiting for its next result.
        for source in [self._source, *self._direct_sources]:
            if source is not None:
                source._complete_direct()
        return True

    def observe_media_presentation(self, result: Any) -> None:
        """Publish display cadence to the source's measured adaptive controller."""
        metadata = getattr(result, "debug_info", None)
        if isinstance(metadata, dict):
            metadata["media_display_fps"] = float(self._output_refresh_hz)
            metadata["media_display_vsync"] = bool(self.config.vsync)

    def _match_window_to_frame_size(self, width: int, height: int) -> None:
        """Set the resizable preview window to a 16:9 frame aspect."""
        if (
            not self.config.match_frame_aspect
            or self.glfw is None
            or self.window is None
            or width <= 0
            or height <= 0
        ):
            return
        frame_size = (int(width), int(height))
        if frame_size == self._matched_frame_size:
            return
        aspect_width, aspect_height = 16, 9
        target_aspect = float(aspect_width) / float(aspect_height)
        current_size = tuple(int(value) for value in self.glfw.get_window_size(self.window))
        get_framebuffer_size = getattr(self.glfw, "get_framebuffer_size", None)
        framebuffer_size = current_size
        if callable(get_framebuffer_size):
            try:
                framebuffer_size = tuple(
                    int(value) for value in get_framebuffer_size(self.window)
                )
            except Exception:
                framebuffer_size = current_size
        framebuffer_matches = (
            framebuffer_size[0] > 0
            and framebuffer_size[1] > 0
            and abs(framebuffer_size[0] / framebuffer_size[1] - target_aspect)
            <= 1.0 / max(1, framebuffer_size[1])
        )
        monitor = self.glfw.get_window_monitor(self.window)
        if not monitor:
            get_monitors = getattr(self.glfw, "get_monitors", None)
            monitors = get_monitors() if callable(get_monitors) else ()
            monitor = next((candidate for candidate in (monitors or ()) if candidate), None)
        work_area = None
        if monitor:
            get_work_area = getattr(self.glfw, "get_monitor_workarea", None)
            if callable(get_work_area):
                try:
                    work_area = tuple(int(value) for value in get_work_area(monitor))
                except Exception:
                    work_area = None
        if framebuffer_matches:
            self._matched_frame_size = frame_size
            print(
                "[VulkanLocalViewer] preview window matched 16:9 "
                f"frame={frame_size[0]}x{frame_size[1]} "
                f"framebuffer={framebuffer_size[0]}x{framebuffer_size[1]}",
                flush=True,
            )
            return
        target_width = max(320, int(self.config.window_width))
        target_height = max(180, int(round(target_width / target_aspect)))
        if work_area is not None and len(work_area) >= 4:
            # Leave room for decorations/taskbar while retaining 16:9.
            max_width = max(320, work_area[2] - 32)
            max_height = max(180, work_area[3] - 64)
            scale = min(1.0, max_width / target_width, max_height / target_height)
            target_width = max(320, int(round(target_width * scale)))
            target_height = max(180, int(round(target_width * aspect_height / aspect_width)))
        current_size = tuple(int(value) for value in self.glfw.get_window_size(self.window))
        set_aspect_ratio = getattr(self.glfw, "set_window_aspect_ratio", None)
        if callable(set_aspect_ratio):
            set_aspect_ratio(self.window, aspect_width, aspect_height)
        desired_size = (target_width, target_height)
        if (
            framebuffer_size[0] > 0
            and framebuffer_size[1] > 0
            and current_size[1] > 0
            and not framebuffer_matches
        ):
            # Decorations and fractional DPI scaling can leave the drawable a
            # few pixels shorter than the requested 16:9 client area. Adjust
            # the client height using the observed framebuffer scale so contain
            # presentation does not introduce permanent side bars.
            scale_y = float(framebuffer_size[1]) / float(current_size[1])
            desired_framebuffer_height = max(
                1, int(round(float(framebuffer_size[0]) / target_aspect))
            )
            desired_size = (
                current_size[0],
                max(180, int(round(desired_framebuffer_height / max(scale_y, 1e-6)))),
            )
        if current_size != desired_size:
            x, y = (int(value) for value in self.glfw.get_window_pos(self.window))
            if work_area is not None and len(work_area) >= 4:
                work_x, work_y, work_width, work_height = work_area[:4]
                x = max(work_x, min(x, work_x + work_width - desired_size[0]))
                y = max(work_y, min(y, work_y + work_height - desired_size[1]))
            self.glfw.set_window_size(self.window, *desired_size)
            if work_area is not None and len(work_area) >= 4:
                self.glfw.set_window_pos(self.window, x, y)
            self._windowed_rect = (x, y, *desired_size)
            request_key = (frame_size, desired_size)
            if getattr(self, "_frame_aspect_requested_for", None) != request_key:
                self._frame_aspect_requested_for = request_key
                print(
                    "[VulkanLocalViewer] preview window set to 16:9 "
                    f"frame={frame_size[0]}x{frame_size[1]} -> "
                    f"{desired_size[0]}x{desired_size[1]} "
                    f"framebuffer={framebuffer_size[0]}x{framebuffer_size[1]}",
                    flush=True,
                )
            # Window-manager resize delivery can lag the request. Confirm the
            # next client/framebuffer size before treating the frame as matched.
            return
        self._matched_frame_size = frame_size
        print(
            "[VulkanLocalViewer] preview window matched 16:9 "
            f"frame={frame_size[0]}x{frame_size[1]} "
            f"framebuffer={framebuffer_size[0]}x{framebuffer_size[1]}",
            flush=True,
        )

    def _record_viewer_release(self, frame: Any, device: Any | None = None) -> None:
        """Record completion on the GPU stream, never by synchronizing the host."""
        release_event = getattr(frame, "viewer_release_event", None)
        if release_event is None:
            return
        try:
            import torch

            stream = torch.cuda.current_stream(device=device)
            release_event.record(stream)
        except Exception:
            pass

    def _window_is_iconified(self) -> bool:
        """Return whether no desktop pixels can currently become visible."""
        get_attrib = getattr(self.glfw, "get_window_attrib", None)
        iconified = getattr(self.glfw, "ICONIFIED", None)
        if not callable(get_attrib) or iconified is None or self.window is None:
            return False
        try:
            return bool(get_attrib(self.window, iconified))
        except Exception:
            return False

    def present(self, frame: Any) -> bool:
        if self.window is None:
            raise RuntimeError("Vulkan local viewer has not been initialized")
        self.poll_events()
        provided_cuda = getattr(frame, "viewer_frame_cuda", None)
        if self._window_is_iconified():
            # Release an imported GPU slot without acquiring or rendering a
            # swapchain image that no desktop pixels can display.
            self._record_viewer_release(
                frame, getattr(provided_cuda, "device", None)
            )
            return False
        strict_gpu_preview = provided_cuda is not None
        if provided_cuda is not None:
            ready_event = getattr(frame, "viewer_ready_event", None)
            if ready_event is not None:
                try:
                    import torch

                    # Do not call Event.synchronize() here. The producer's
                    # Vulkan -> CUDA copy is already asynchronous; make the
                    # consumer stream wait on it so the desktop window never
                    # stalls the presenter or reads pixels back to the CPU.
                    stream = torch.cuda.current_stream(
                        device=getattr(provided_cuda, "device", None)
                    )
                    stream.wait_event(ready_event)
                except Exception:
                    self._record_viewer_release(
                        frame, getattr(provided_cuda, "device", None)
                    )
                    return False
            provided_cuda = frame_to_cuda_rgba(provided_cuda)
            if provided_cuda is None:
                self._record_viewer_release(frame)
                return False
        debug_info = getattr(frame, "debug_info", None)
        if isinstance(debug_info, dict):
            try:
                xr_fps = float(debug_info.get("xr_present_fps", 0.0) or 0.0)
            except (TypeError, ValueError):
                xr_fps = 0.0
            if xr_fps > 0.0 and math.isfinite(xr_fps):
                self._upstream_fps = xr_fps
            try:
                xr_latency_ms = float(debug_info.get("xr_latency_ms", 0.0) or 0.0)
            except (TypeError, ValueError):
                xr_latency_ms = 0.0
            if 0.0 < xr_latency_ms < 10000.0:
                self._last_latency_ms = xr_latency_ms
        # macOS local presentation is always GPU-only. This protects direct
        # viewer users as well as the runtime path that sets the environment
        # flag from CaptureConfig.gpu_required.
        gpu_required = (
            strict_gpu_preview
            or sys.platform == "darwin"
            or os.environ.get("D2S_GPU_IMAGE_PIPELINE_REQUIRED", "0") == "1"
        )
        direct_source = getattr(frame, "viewer_frame_direct", None)
        native_frame = getattr(frame, "viewer_native", None)
        if gpu_required and not _has_gpu_present_source(frame, self.config):
            raise RuntimeError(
                "GPU-only Vulkan presentation requires a CUDA tensor, native frame, "
                "direct GPU frame source, or a packed media frame"
            )
        if native_frame is not None and direct_source is None:
            try:
                from stereo_runtime._fused_warp_mps import pack_target

                output_format = str(
                    getattr(frame, "output_format", "half_sbs") or "half_sbs"
                )
                output_size = getattr(frame, "output_eye_size", None)
                if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
                    output_size = getattr(native_frame, "source_size", None)
                if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
                    raise RuntimeError("native CoreML result has no output dimensions")
                target_size = pack_target(
                    int(output_size[0]), int(output_size[1]), output_format
                )
                # Native frames arrive before the first viewer frame has
                # initialized the transfer ring. Create/register the direct
                # Vulkan sources before asking the registry for a slot.
                if (
                    self._source is None
                    or self._source.size != tuple(target_size)
                    or self._source.format != self.source_format
                ):
                    self._reset_sources(*target_size)
                pack_started = time.perf_counter()
                direct_source = DIRECT_SINK.pack_native(
                    native_frame,
                    target_size,
                    output_format,
                    fallback_source=self._source,
                    gpu_required=gpu_required,
                )
                ring_fallback = direct_source is self._source
                if direct_source is None and gpu_required:
                    native_frame.release()
                    object.__setattr__(frame, "viewer_native", None)
                    if self.config.on_breakdown_inc is not None:
                        self.config.on_breakdown_inc("viewer_drop", 1)
                    return False
                if direct_source is None:
                    # Compatibility path for non-strict runtimes: preserve the
                    # frame through the standard host-upload path if the ring is full.
                    fallback_bytes = bytearray(
                        int(target_size[0]) * int(target_size[1]) * 4
                    )
                    native_frame.pack(
                        memoryview(fallback_bytes), target_size, output_format
                    )
                    ring_fallback = True
                    object.__setattr__(
                        frame,
                        "viewer_frame_np",
                        (fallback_bytes, target_size[0], target_size[1]),
                    )
                pack_metrics = dict(
                    getattr(native_frame, "last_pack_metrics", {}) or {}
                )
                debug_info = getattr(frame, "debug_info", None)
                if isinstance(debug_info, dict):
                    alias_active = bool(
                        pack_metrics.get("metal_buffer_alias", False)
                    )
                    debug_info["metal_synthesis_gpu_ms"] = float(
                        pack_metrics.get("metal_gpu_ms", 0.0) or 0.0
                    )
                    debug_info["metal_handoff_copy_ms"] = float(
                        pack_metrics.get("host_handoff_copy_ms", 0.0) or 0.0
                    )
                    debug_info["metal_warp_threads"] = int(
                        pack_metrics.get("warp_threads", 0) or 0
                    )
                    debug_info["native_coreml_metal_vulkan_alias"] = int(
                        alias_active
                    )
                    debug_info["native_coreml_host_handoff_copy_count"] = (
                        0 if alias_active else 1
                    )
                    debug_info["native_coreml_gpu_copy_count"] = 1
                    debug_info["native_coreml_ring_fallback"] = int(
                        ring_fallback
                        or bool(pack_metrics.get("metal_vulkan_ring_fallback", False))
                    )
                if self.config.on_breakdown_inc is not None:
                    self.config.on_breakdown_inc("direct_staging_claim", 1)
                if self.config.on_breakdown_add_time is not None:
                    self.config.on_breakdown_add_time(
                        "local_present_pack", time.perf_counter() - pack_started
                    )
                native_frame.release()
                native_frame = None
                # The native slot is no longer needed after Metal completed its
                # write. The Vulkan source now owns the present payload.
                if direct_source is not None:
                    object.__setattr__(frame, "viewer_frame_direct", direct_source)
                object.__setattr__(frame, "viewer_native", None)
            except Exception as exc:
                if direct_source is not None:
                    try:
                        direct_source._release_direct()
                    except Exception:
                        pass
                    direct_source = None
                if native_frame is not None:
                    try:
                        native_frame.release()
                    except Exception:
                        pass
                print(
                    f"[VulkanLocalViewer] native CoreML present unavailable: {exc}",
                    flush=True,
                )
                if self.config.on_breakdown_inc is not None:
                    self.config.on_breakdown_inc("native_present_unavailable", 1)
                if native_pack_error_is_recoverable(exc):
                    object.__setattr__(frame, "viewer_native", None)
                    if self.config.on_breakdown_inc is not None:
                        self.config.on_breakdown_inc("viewer_drop", 1)
                    return False
                if gpu_required:
                    raise RuntimeError(
                        f"GPU-only Vulkan presentation failed: {type(exc).__name__}: {exc}"
                    ) from exc
                return False
        if direct_source is not None and not (
            direct_source is self._source or direct_source in self._direct_sources
        ):
            object.__setattr__(frame, "viewer_frame_direct", None)
            try:
                direct_source._release_direct()
            except Exception:
                pass
            direct_source = None
            # A queued frame can outlive a resize/replacement of the ring.
            return False
        direct = direct_source is not None
        # Runtime-packed host frame: pure memcpy, no device sync. A direct
        # source already contains the final fused output in mapped pages.
        host_np = None if direct else getattr(frame, "viewer_frame_np", None)
        # Cloned OpenXR preview results may carry a tensor or a nonstandard
        # host payload. Only accept the packed (pixels, width, height) tuple;
        # otherwise let the normal GPU/device packer produce the preview.
        if not (isinstance(host_np, tuple) and len(host_np) == 3):
            host_np = None
        cuda_rgba = provided_cuda
        if direct:
            pixels = None
            width, height = direct_source.size
        elif cuda_rgba is not None:
            pixels = None
            height, width = (int(cuda_rgba.shape[0]), int(cuda_rgba.shape[1]))
        elif host_np is not None:
            pixels, width, height = host_np
        else:
            cuda_rgba = frame_to_cuda_rgba(frame)
            if cuda_rgba is not None:
                height, width = (int(cuda_rgba.shape[0]), int(cuda_rgba.shape[1]))
            else:
                if gpu_required:
                    raise RuntimeError(
                        "GPU-only Vulkan presentation could not pack the CUDA tensor"
                    )
                # Device-side pack first (quantize+permute+alpha on the tensor's
                # own device, one host copy): the numpy fallback costs ~4
                # full-frame CPU copies plus an MPS sync and dominated the
                # present budget (~47ms) before this.
                packed = pack_frame_to_rgba8(frame)
                if packed is not None:
                    pixels, width, height = packed
                else:
                    pixels, width, height = frame_to_rgba_bytes(frame)
        self._match_window_to_frame_size(width, height)
        if (
            self._source is None
            or self._source.size != (width, height)
            or self._source.format != self.source_format
        ):
            self._reset_sources(width, height)
        source = direct_source if direct else self._source
        if source is None:
            raise RuntimeError("Vulkan local viewer has no transfer source")
        source_is_gpu_transfer = isinstance(source, _TransferSource) and not direct
        if (
            cuda_rgba is not None
            and source_is_gpu_transfer
            and not bool(getattr(source, "_cuda_active", False))
        ):
            # The OpenXR preview must never fall back to frame_to_rgba_bytes().
            # If external-memory presentation is unavailable, drop the frame
            # and keep the XR presenter free of host readback and blocking sync.
            if not getattr(self, "_gpu_preview_strict_unavailable_logged", False):
                self._gpu_preview_strict_unavailable_logged = True
                print(
                    "[VulkanLocalViewer] GPU-only XR preview unavailable; "
                    "dropping preview frames instead of CPU readback",
                    flush=True,
                )
            self._record_viewer_release(frame, getattr(cuda_rgba, "device", None))
            return False
        present_kwargs = {"direct": direct}
        if hasattr(source, "_cuda_active"):
            present_kwargs["gpu_required"] = gpu_required
        presented = source.present(
            None if direct else (cuda_rgba if cuda_rgba is not None else pixels),
            **present_kwargs,
        )
        self._record_viewer_release(frame, getattr(cuda_rgba, "device", None))
        if not presented:
            if direct:
                object.__setattr__(frame, "viewer_frame_direct", None)
                source._release_direct()
            return False
        if direct:
            # The submission fence now owns this lease. A cached result must
            # not release a later packer's claim of the same recycled source.
            object.__setattr__(frame, "viewer_frame_direct", None)
        self._last_present_source = source
        now = time.perf_counter()
        self._fps_frames += 1
        fps = present_fps_if_due(
            self._fps_frames,
            now - self._fps_started,
            interval=max(0.25, float(self.config.fps_report_interval_seconds)),
        )
        if fps is not None:
            self._report_present_fps(fps, self._fps_frames)
            self._fps_frames = 0
            self._fps_started = now
        return True

    def _present_cached(self) -> bool:
        """Present the existing Vulkan image without packing or copying pixels."""
        self.poll_events()
        source = getattr(self, "_last_present_source", None)
        if source is None or not (source is self._source or source in self._direct_sources):
            return False
        if not source.present(None, reuse=True):
            return False
        now = time.perf_counter()
        self._fps_frames += 1
        fps = present_fps_if_due(
            self._fps_frames,
            now - self._fps_started,
            interval=max(0.25, float(self.config.fps_report_interval_seconds)),
        )
        if fps is not None:
            self._report_present_fps(fps, self._fps_frames)
            self._fps_frames = 0
            self._fps_started = now
        return True

    def _reset_sources(self, width: int, height: int) -> None:
        old_sources = [self._source, *self._direct_sources]
        if any(source is not None for source in old_sources):
            if self.device is not None:
                self.vk.vkDeviceWaitIdle(self.device)
            for source in old_sources:
                if source is not None:
                    source.close()
        self._source = _TransferSource(self, width, height, direct_enabled=False)
        self._direct_sources = []
        if (
            sys.platform == "darwin"
            and self.config.direct_staging
            and direct_staging_enabled()
        ):
            # Keep one non-direct fallback source and three direct slots. The
            # ring lets the packer write frame N+1 while Vulkan consumes N.
            self._direct_sources = [
                _TransferSource(self, width, height, direct_enabled=True)
                for _ in range(3)
            ]

    def close(self) -> None:
        try:
            if self.device is not None:
                self.vk.vkDeviceWaitIdle(self.device)
                if self._fps_overlay is not None:
                    self._fps_overlay.close()
                    self._fps_overlay = None
                if self._cursor_texture_overlay is not None:
                    self._cursor_texture_overlay.close()
                    self._cursor_texture_overlay = None
                for name in (
                    "_media_bar_overlay",
                    "_media_browser_overlay",
                    "_media_pointer_overlay",
                ):
                    overlay = getattr(self, name, None)
                    if overlay is not None:
                        overlay.close()
                        setattr(self, name, None)
                for source in [self._source, *self._direct_sources]:
                    if source is not None:
                        source.close()
                if self.image_available is not None:
                    self.vk.vkDestroySemaphore(
                        self.device, self.image_available, None
                    )
                    self.image_available = None
                if self.fence is not None:
                    self.vk.vkDestroyFence(self.device, self.fence, None)
                if self.command_pool is not None:
                    self.vk.vkDestroyCommandPool(self.device, self.command_pool, None)
                self._destroy_swapchain()
                self.vk.vkDestroyDevice(self.device, None)
        finally:
            if self.window is not None and self.config.cursor_passthrough:
                try:
                    set_window_mouse_passthrough(
                        self.window,
                        False,
                        hide_cursor_overlay=False,
                    )
                except Exception:
                    pass
            if self._capture_window_registered and self.window is not None:
                try:
                    hwnd = self._capture_window_id()
                    self.config.on_capture_window_exclusion(hwnd, False)
                except Exception as exc:
                    print(
                        "[VulkanLocalViewer] Could not remove capture exclusion: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                self._capture_window_registered = False
            if self.surface is not None and self.instance is not None:
                self._instance_function(b"vkDestroySurfaceKHR", "void(*)(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks *)")(self.instance, self.surface, self.vk.ffi.NULL)
            if self.instance is not None:
                self.vk.vkDestroyInstance(self.instance, None)
            if self.window is not None:
                self.glfw.destroy_window(self.window)
            if self.glfw is not None and self.config.manage_glfw_lifecycle:
                self.glfw.terminate()
            self.window = None


class _TransferSource:
    def __init__(
        self,
        owner: VulkanLocalViewer,
        width: int,
        height: int,
        *,
        direct_enabled: bool = False,
    ) -> None:
        self.owner, self.size = owner, (width, height)
        self.format = int(owner.source_format)
        self.capacity = width * height * 4
        self.buffer = self.memory = self.image = self.image_memory = None
        self._mapped = None
        self._mapped_view = None
        self._image_initialized = False
        self._interop_context: _LocalInteropContext | None = None
        self._external_buffer: VulkanExportableBuffer | None = None
        self._cuda_ready: VulkanExportableSemaphore | None = None
        self._cuda_importer: CudaVulkanImageImporter | None = None
        self._rocm_interop = False
        self._cuda_active = False
        self._slow_present_count = 0
        self._input_monitor_size_cache: tuple[int, float, tuple[int, int]] | None = None
        self._direct_enabled = bool(direct_enabled)
        self._metal_buffer: ctypes.c_void_p | None = None
        self._metal_buffer_capacity = 0
        self._direct_lock = threading.Lock()
        self._direct_state = "available"
        self._static_cache: dict[str, Any] | None = None
        # Keyed rather than single-slot: reuse frames and fresh GPU-buffer
        # frames alternate, and each needs its own packed-blit geometry.
        self._geometry_cache: dict[Any, tuple[Any, ...]] | None = None
        self._submit_cache: dict[tuple[bool, int], Any] | None = None
        self._present_info_cache: dict[int, tuple[Any, Any]] | None = None
        self._barrier_cache: dict[tuple[int, int, int, bool], Any] | None = None
        self._fast_present = False
        self._precise_barriers = False
        self._create()

    def _static(self, name: str, factory: Callable[[], Any]) -> Any:
        """Return a process-lifetime cffi/device object, built at most once."""
        cache = getattr(self, "_static_cache", None)
        if cache is None:
            cache = {}
            self._static_cache = cache
        value = cache.get(name)
        if value is None:
            value = factory()
            cache[name] = value
        return value

    def invalidate_present_caches(self) -> None:
        """Drop cached structs bound to the previous swapchain or geometry."""
        self._static_cache = None
        self._geometry_cache = None
        self._submit_cache = None
        self._present_info_cache = None
        self._barrier_cache = None

    def _input_size_for_presentation(self, owner: Any) -> tuple[Any, float]:
        """Resolve the live capture size used to derive per-eye blit geometry."""
        dyn_input_size = owner.config.input_size
        monitor_size_ms = 0.0
        try:
            cap_mode = str(getattr(owner.config, "capture_mode", "") or "").strip()
            if is_media_capture_mode(cap_mode):
                # Never replace the decoded media aspect with the output
                # monitor's aspect; presentation geometry must fit the frame.
                return owner.config.input_size, 0.0
            if cap_mode.casefold() == "window":
                title = str(getattr(owner.config, "window_title", "") or "").strip()
                if title and sys.platform == "win32":
                    try:
                        import win32gui

                        hwnd = win32gui.FindWindow(None, title)
                        if hwnd:
                            _, _, w, h = win32gui.GetClientRect(hwnd)
                            if w > 0 and h > 0:
                                dyn_input_size = (int(w), int(h))
                    except Exception:
                        pass
            elif cap_mode:
                try:
                    inp_idx = int(getattr(owner.config, "preview_monitor_index", 0) or 0)
                    if inp_idx <= 0:
                        inp_idx = int(getattr(owner.config, "monitor_index", 0) or 0)
                    if inp_idx > 0:
                        now = time.monotonic()
                        cached_size = getattr(self, "_input_monitor_size_cache", None)
                        if (
                            cached_size is not None
                            and cached_size[0] == inp_idx
                            and now - cached_size[1] < 2.0
                        ):
                            dyn_input_size = cached_size[2]
                        else:
                            from utils.display import get_monitor_size

                            monitor_started = time.perf_counter()
                            dyn_input_size = get_monitor_size(inp_idx)
                            monitor_size_ms = (time.perf_counter() - monitor_started) * 1000.0
                            self._input_monitor_size_cache = (
                                inp_idx,
                                now,
                                dyn_input_size,
                            )
                except Exception:
                    pass
        except Exception:
            pass
        return dyn_input_size, monitor_size_ms

    @property
    def direct_view(self):
        return (self._mapped_view or self._mapped) if self._direct_enabled else None

    def claim_direct(self) -> bool:
        with self._direct_lock:
            if (
                not self._direct_enabled
                or self._mapped is None
                or self._direct_state != "available"
            ):
                return False
            self._direct_state = "claimed"
            return True

    def _release_direct(self) -> None:
        with self._direct_lock:
            if self._direct_state == "claimed":
                self._direct_state = "available"

    def _mark_direct_submitted(self) -> None:
        with self._direct_lock:
            if self._direct_state == "claimed":
                self._direct_state = "pending"

    def _complete_direct(self) -> None:
        with self._direct_lock:
            if self._direct_state == "pending":
                self._direct_state = "available"

    def _memory_type(self, bits: int, required: int) -> int:
        props = self.owner.vk.vkGetPhysicalDeviceMemoryProperties(self.owner.physical_device)
        for index, item in enumerate(props.memoryTypes):
            if bits & (1 << index) and (item.propertyFlags & required) == required:
                return index
        raise RuntimeError("no compatible Vulkan memory type for local viewer")

    def _export_metal_buffer(self):
        vk = self.owner.vk
        buffer_info = _VkExportMetalBufferInfoEXT(
            vk.VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT,
            None,
            int(vk.ffi.cast("uint64_t", self.memory)),
            None,
        )
        objects_info = _VkExportMetalObjectsInfoEXT(
            vk.VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT,
            ctypes.addressof(buffer_info),
        )
        export = self.owner._device_function(
            b"vkExportMetalObjectsEXT", "void(*)(VkDevice, void*)"
        )
        export(
            self.owner.device,
            vk.ffi.cast("void*", ctypes.addressof(objects_info)),
        )
        return ctypes.c_void_p(buffer_info.mtlBuffer) if buffer_info.mtlBuffer else None

    def _create(self) -> None:
        vk, device = self.owner.vk, self.owner.device
        self.buffer = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=self.capacity, usage=vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        req = vk.vkGetBufferMemoryRequirements(device, self.buffer)
        export_create_info = None
        allocation_pnext = vk.ffi.NULL
        if self._direct_enabled and self.owner._metal_objects_enabled:
            export_create_info = _VkExportMetalObjectCreateInfoEXT(
                vk.VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
                None,
                VK_EXPORT_METAL_BUFFER_OBJECT,
            )
            allocation_pnext = vk.ffi.cast(
                "void*", ctypes.addressof(export_create_info)
            )
        allocation_info = vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext=allocation_pnext,
            allocationSize=req.size,
            memoryTypeIndex=self._memory_type(
                req.memoryTypeBits,
                vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            ),
        )
        try:
            self.memory = vk.vkAllocateMemory(device, allocation_info, None)
        except Exception as exc:
            if export_create_info is None:
                raise
            # Some MoltenVK/device combinations advertise the extension but
            # cannot export this allocation. Keep the original staging path.
            print(
                "[VulkanLocalViewer] Metal-exportable allocation unavailable; "
                f"using ordinary mapped staging ({exc})",
                flush=True,
            )
            fallback_info = vk.VkMemoryAllocateInfo(
                sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                allocationSize=req.size,
                memoryTypeIndex=allocation_info.memoryTypeIndex,
            )
            self.memory = vk.vkAllocateMemory(device, fallback_info, None)
            export_create_info = None
        vk.vkBindBufferMemory(device, self.buffer, self.memory, 0)
        if export_create_info is not None:
            try:
                self._metal_buffer = self._export_metal_buffer()
                if self._metal_buffer is not None:
                    self._metal_buffer_capacity = int(req.size)
                    if not self.owner._metal_export_notice_reported:
                        self.owner._metal_export_notice_reported = True
                        print(
                            "[VulkanLocalViewer] Vulkan staging MTLBuffer export active",
                            flush=True,
                        )
            except Exception as exc:
                self._metal_buffer = None
                if not self.owner._metal_export_notice_reported:
                    self.owner._metal_export_notice_reported = True
                    print(
                        "[VulkanLocalViewer] Vulkan staging MTLBuffer export "
                        f"unavailable; keeping mapped-buffer handoff ({exc})",
                        flush=True,
                    )
        # Persistent mapping for zero-copy present path: keep host-visible staging
        # buffer mapped for the lifetime of the source. This eliminates
        # per-frame vkMapMemory/vkUnmapMemory and the extra tobytes() copy
        # in frame_to_rgba_bytes when used via memoryview.
        try:
            self._mapped = vk.vkMapMemory(device, self.memory, 0, self.capacity, 0)
            try:
                mapped_view = memoryview(self._mapped)
                if mapped_view.format != "B":
                    mapped_view = mapped_view.cast("B")
                if not mapped_view.readonly:
                    self._mapped_view = mapped_view
            except Exception:
                self._mapped_view = None
        except Exception as exc:
            print(
                f"[VulkanLocalViewer] persistent map failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            self._mapped = None
        if self._direct_enabled and self._mapped is not None:
            DIRECT_SINK.register(self)
        width, height = self.size
        source_format = self.format
        self.image = vk.vkCreateImage(device, vk.VkImageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, imageType=vk.VK_IMAGE_TYPE_2D, format=source_format, extent=vk.VkExtent3D(width=width, height=height, depth=1), mipLevels=1, arrayLayers=1, samples=vk.VK_SAMPLE_COUNT_1_BIT, tiling=vk.VK_IMAGE_TILING_OPTIMAL, usage=vk.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE, initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED), None)
        req = vk.vkGetImageMemoryRequirements(device, self.image)
        self.image_memory = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size, memoryTypeIndex=self._memory_type(req.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)), None)
        vk.vkBindImageMemory(device, self.image, self.image_memory, 0)

        required = {
            *VulkanExportableImage.required_device_extensions(),
            *VulkanExportableSemaphore.required_device_extensions(),
        }
        if not self.owner._gpu_interop_allowed:
            print(
                "[VulkanLocalViewer] GPU external-memory interop disabled because "
                "the inference and presentation adapter LUIDs differ or are "
                "unavailable; using host upload",
                flush=True,
            )
        elif required.issubset(set(self.owner._interop_extensions)):
            try:
                self._interop_context = _LocalInteropContext(self.owner)
                self._cuda_ready = VulkanExportableSemaphore(
                    self._interop_context,
                    label="local-viewer-cuda-ready",
                )
                import torch

                is_rocm = bool(getattr(torch.version, "hip", None))
                if is_rocm:
                    from viewer.rocm_vulkan_interop import RocmVulkanImageImporter

                    self._cuda_importer = RocmVulkanImageImporter()
                else:
                    bind_cuda_device_for_luid(self.owner._adapter_luid)
                    self._cuda_importer = CudaVulkanImageImporter()
                self._rocm_interop = is_rocm
                rocm_handle_type = None
                if is_rocm and os.name == "nt":
                    # AMD HIP's stable Windows external-memory path imports
                    # KMT handles. CUDA continues to use opaque Win32 handles.
                    rocm_handle_type = getattr(
                        vk,
                        "VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT",
                        None,
                    )
                self._external_buffer = VulkanExportableBuffer(
                    self._interop_context,
                    self.capacity,
                    label="local-viewer-gpu-source",
                    usage=vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    memory_handle_type=rocm_handle_type,
                )
                self._cuda_importer.register_buffer(self._external_buffer)
                self._cuda_importer.register_semaphore(self._cuda_ready)
                self._cuda_active = True
                print(
                    "[VulkanLocalViewer] "
                    + ("ROCm" if is_rocm else "CUDA")
                    + " external-buffer zero-copy active"
                    + (" (KMT)" if rocm_handle_type is not None else ""),
                    flush=True,
                )
            except Exception as exc:
                self._disable_cuda_interop(exc)
        else:
            print(
                "[VulkanLocalViewer] CUDA external-memory zero-copy unavailable: "
                "required Vulkan external-memory/semaphore extensions missing",
                flush=True,
            )

    def _disable_cuda_interop(
        self, reason: Exception | str, *, announce: bool = True
    ) -> None:
        if announce and (
            self._cuda_active
            or self._external_buffer is not None
        ):
            detail = str(reason)
            print(
                "[VulkanLocalViewer] CUDA external-memory zero-copy unavailable: "
                f"{type(reason).__name__}: {detail}" if isinstance(reason, Exception)
                else f"[VulkanLocalViewer] CUDA external-memory zero-copy unavailable: {detail}",
                flush=True,
            )
        self._cuda_active = False
        if self._cuda_importer is not None:
            self._cuda_importer.close()
        if self._cuda_ready is not None:
            self._cuda_ready.close()
        if self._external_buffer is not None:
            self._external_buffer.close()
        self._cuda_ready = self._external_buffer = self._cuda_importer = None
        self._rocm_interop = False

    @staticmethod
    def _barrier_sync(vk: Any, old: int, new: int, precise: bool) -> tuple[int, int, int, int]:
        if precise:
            return image_layout_barrier_sync(vk, old, new)
        all_commands = vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
        return all_commands, 0, all_commands, 0

    @staticmethod
    def _make_barrier(
        vk: Any, image: Any, old: int, new: int, sync: tuple[int, int, int, int]
    ) -> Any:
        _src_stage, src_access, _dst_stage, dst_access = sync
        return vk.VkImageMemoryBarrier(
            sType=vk.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            oldLayout=old,
            newLayout=new,
            srcAccessMask=src_access,
            dstAccessMask=dst_access,
            image=image,
            subresourceRange=vk.VkImageSubresourceRange(
                aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel=0,
                levelCount=1,
                baseArrayLayer=0,
                layerCount=1,
            ),
        )

    @staticmethod
    def transition_image(
        vk: Any,
        cmd: Any,
        image: Any,
        old: int,
        new: int,
        *,
        precise: bool = False,
        sync: tuple[int, int, int, int] | None = None,
        barrier: Any = None,
    ) -> None:
        if sync is None:
            sync = _TransferSource._barrier_sync(vk, old, new, precise)
        if barrier is None:
            barrier = _TransferSource._make_barrier(vk, image, old, new, sync)
        src_stage, _src_access, dst_stage, _dst_access = sync
        vk.vkCmdPipelineBarrier(
            cmd, src_stage, dst_stage, 0, 0, None, 0, None, 1, [barrier]
        )

    def _transition(self, cmd: Any, image: Any, old: int, new: int) -> None:
        vk = self.owner.vk
        precise = bool(getattr(self, "_precise_barriers", False))
        sync = None
        barrier = None
        if getattr(self, "_fast_present", False):
            # Layout transitions repeat with the same image/layout pairs. Keep
            # the derived stage masks and the cffi barrier alive across frames;
            # the image reference in the entry keeps its id stable.
            cache = getattr(self, "_barrier_cache", None)
            if cache is None:
                cache = {}
                self._barrier_cache = cache
            key = (id(image), int(old), int(new), precise)
            entry = cache.get(key)
            if entry is None:
                sync = self._barrier_sync(vk, old, new, precise)
                barrier = self._make_barrier(vk, image, old, new, sync)
                entry = (barrier, image, sync)
                cache[key] = entry
            barrier, _image_ref, sync = entry
        self.transition_image(
            vk, cmd, image, old, new, precise=precise, sync=sync, barrier=barrier
        )

    def present(
        self,
        pixels: Any,
        *,
        direct: bool = False,
        reuse: bool = False,
        gpu_required: bool = False,
    ) -> bool:
        vk, o = self.owner.vk, self.owner
        frame_started = time.perf_counter()
        self._last_present_metrics = {}
        stage_started = frame_started
        fast = local_viewer_fast_present_enabled()
        self._fast_present = fast
        self._precise_barriers = local_viewer_precise_barriers_enabled()
        gpu_requested = not reuse and bool(getattr(pixels, "is_cuda", False))
        if gpu_requested and not (
            self._cuda_active and self._external_buffer is not None
        ):
            # Strict preview callers must not turn a missing external-memory
            # handoff into a CPU image conversion. Drop before acquiring a
            # swapchain image so no Vulkan queue work is left half-submitted.
            if gpu_required:
                return False

        def cached(name: str, factory: Callable[[], Any]) -> Any:
            """Reuse invariant cffi/device objects; build fresh in legacy mode."""
            return self._static(name, factory) if fast else factory()
        # Keep the macOS event loop responsive if a drawable/GPU completion
        # is late. Never reset a command buffer whose submission is pending.
        # Under FIFO, MoltenVK's CAMetalLayer drawable acquisition waits for
        # the display refresh. A 2 ms cap turns that normal wait into repeated
        # VK_TIMEOUT results and drops otherwise valid frames.
        wait_ns = (
            1_000_000_000
            if (sys.platform != "darwin" or o.config.vsync)
            else 2_000_000
        )
        try:
            fence_value = vk.vkWaitForFences(o.device, 1, [o.fence], True, wait_ns)
        except vk.VkTimeout:
            return False
        fence_result = int(vk.VK_SUCCESS if fence_value is None else fence_value)
        fence_ms = (time.perf_counter() - stage_started) * 1000.0
        if fence_result == int(vk.VK_TIMEOUT):
            return False
        if fence_result != int(vk.VK_SUCCESS):
            raise RuntimeError(f"Vulkan local-viewer fence failed ({fence_result})")
        for source in [o._source, *o._direct_sources]:
            if source is not None:
                source._complete_direct()
        index_output = cached("index_output", lambda: vk.ffi.new("uint32_t *"))
        acquire = cached(
            "acquire_fn",
            lambda: o._device_function(
                b"vkAcquireNextImageKHR",
                "VkResult(*)(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t *)",
            ),
        )
        stage_started = time.perf_counter()
        acquire_result = int(acquire(o.device, o.swapchain, wait_ns, o.image_available, vk.ffi.NULL, index_output))
        acquire_ms = (time.perf_counter() - stage_started) * 1000.0
        if acquire_result in (int(vk.VK_TIMEOUT), int(vk.VK_NOT_READY)):
            return False
        if o.is_swapchain_out_of_date(acquire_result):
            o.recreate_swapchain()
            return False
        recreate_after_present = o.is_swapchain_recreate_result(acquire_result)
        if acquire_result != int(vk.VK_SUCCESS) and not recreate_after_present:
            raise RuntimeError(f"Vulkan local-viewer acquire failed ({acquire_result})")
        index = int(index_output[0])
        vk.vkResetFences(o.device, 1, [o.fence])

        gpu_source = not reuse and self._cuda_active and bool(getattr(pixels, "is_cuda", False))
        gpu_buffer_source = gpu_source and self._external_buffer is not None
        stage_started = time.perf_counter()
        if gpu_source:
            try:
                if not gpu_buffer_source:
                    raise RuntimeError("GPU external buffer is unavailable")
                self._cuda_importer.copy_tensor_to_buffer(pixels, self._external_buffer)
                if o.config.on_breakdown_inc is not None:
                    o.config.on_breakdown_inc("local_gpu_buffer_copy", 1)
                self._cuda_importer.signal_semaphore(self._cuda_ready)
                # CUDA signals the Vulkan wait semaphore on the same CUDA
                # stream as the copy.  Do not host-synchronize that stream:
                # Vulkan will wait on the external semaphore before sampling
                # the buffer.  HIP's current KMT-buffer importer uses a
                # synchronous copy, so retain its explicit drain for ROCm.
                if self._rocm_interop:
                    sync = getattr(self._cuda_importer, "synchronize", None)
                    if callable(sync):
                        sync()
            except Exception as exc:
                self._disable_cuda_interop(exc)
                gpu_source = False
                gpu_buffer_source = False
                if gpu_required:
                    return False
                pixels, _width, _height = frame_to_rgba_bytes(pixels)
        if not gpu_source and not direct and not reuse:
            if gpu_required:
                return False
            if not isinstance(pixels, (bytes, bytearray, memoryview)):
                # CUDA/ROCm interop unavailable: the caller may hand us a GPU
                # tensor; convert it to tightly packed RGBA8 host bytes first.
                pixels, _width, _height = frame_to_rgba_bytes(pixels)
            # Zero-copy: use the persistently mapped staging buffer. Falls back
            # to per-frame map/unmap if the persistent mapping is unavailable
            # (e.g. driver re-alloc after swapchain recreate).
            #
            # pixels may be a numpy HWC array (pack_frame_to_rgba8) or flat
            # bytes; cast through memoryview so the slice length is in bytes
            # (len(ndarray) is only its first dimension).
            payload = memoryview(pixels)
            if o.config.on_breakdown_inc is not None:
                o.config.on_breakdown_inc("local_host_pixel_upload", 1)
            if payload.format != "B":
                payload = payload.cast("B")
            if self._mapped is not None:
                (self._mapped_view or self._mapped)[0 : payload.nbytes] = payload
            else:
                mapped = vk.vkMapMemory(o.device, self.memory, 0, self.capacity, 0)
                # PyVulkan's vkMapMemory already returns a writable cffi buffer;
                # wrapping it again in ffi.buffer() fails with a TypeError.
                mapped[0 : payload.nbytes] = payload
                vk.vkUnmapMemory(o.device, self.memory)
        upload_ms = (time.perf_counter() - stage_started) * 1000.0
        stage_started = time.perf_counter()
        record_cpu_started = time.thread_time()
        cmd = o.command_buffer
        vk.vkResetCommandBuffer(cmd, 0)
        vk.vkBeginCommandBuffer(
            cmd,
            cached(
                "begin_info",
                lambda: vk.VkCommandBufferBeginInfo(
                    sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
                ),
            ),
        )
        subresource_layers = cached(
            "subresource_layers",
            lambda: vk.VkImageSubresourceLayers(
                aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel=0,
                baseArrayLayer=0,
                layerCount=1,
            ),
        )
        # Both CUDA and host staging uploads use the same copy region; the
        # source buffer handle is a separate vkCmdCopyBufferToImage argument.
        buffer_image_copy = cached(
            "buffer_image_copy",
            lambda: [
                vk.VkBufferImageCopy(
                    bufferOffset=0,
                    bufferRowLength=0,
                    bufferImageHeight=0,
                    imageSubresource=subresource_layers,
                    imageOffset=vk.VkOffset3D(x=0, y=0, z=0),
                    imageExtent=vk.VkExtent3D(
                        width=self.size[0], height=self.size[1], depth=1
                    ),
                )
            ],
        )
        source_image = self.image
        if reuse:
            # The previous fence has completed. Its image is already in
            # TRANSFER_SRC_OPTIMAL, so only the final swapchain blit is needed.
            pass
        elif gpu_buffer_source:
            self._transition(
                cmd,
                self.image,
                vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                if self._image_initialized
                else vk.VK_IMAGE_LAYOUT_UNDEFINED,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            )
            vk.vkCmdCopyBufferToImage(
                cmd,
                self._external_buffer.buffer,
                self.image,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                buffer_image_copy,
            )
            self._transition(
                cmd,
                self.image,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            )
        else:
            self._transition(cmd, self.image, vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL if self._image_initialized else vk.VK_IMAGE_LAYOUT_UNDEFINED, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
            vk.vkCmdCopyBufferToImage(
                cmd,
                self.buffer,
                self.image,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                buffer_image_copy,
            )
            self._transition(cmd, self.image, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        if not reuse and o.config.on_breakdown_inc is not None:
            o.config.on_breakdown_inc("local_buffer_to_image_copy", 1)
        target = o.swap_images[index]
        target_old_layout = (
            vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
            if o._swap_image_initialized[index]
            else vk.VK_IMAGE_LAYOUT_UNDEFINED
        )
        self._transition(cmd, target, target_old_layout, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        fit_mode = "contain"
        if o.config.display_fit_enabled and o.config.display_fit_mode_provider is not None:
            try:
                fit_mode = o.config.display_fit_mode_provider()
            except Exception:
                fit_mode = o.config.display_fit_mode
        elif o.config.display_fit_enabled:
            fit_mode = o.config.display_fit_mode
        fit_mode = normalize_display_fit_mode(fit_mode)
        # Refresh source geometry so monitor/window size changes are reflected.
        dyn_input_size, monitor_size_ms = self._input_size_for_presentation(o)
        geometry_key = (
            fit_mode,
            o.config.display_mode,
            self.size,
            o.extent,
            dyn_input_size,
            bool(o.config.display_fit_enabled),
            bool(gpu_buffer_source),
        )
        geometry_cache = getattr(self, "_geometry_cache", None) if fast else None
        if geometry_cache is None:
            geometry_cache = {}
            self._geometry_cache = geometry_cache
        cached_geometry = geometry_cache.get(geometry_key) if fast else None
        if cached_geometry is not None:
            (
                regions,
                eye_rects,
                blit_regions,
                clear_target,
                blit_commands,
                copy_command,
            ) = cached_geometry
        else:
            regions = presentation_blit_regions(
                self.size,
                o.extent,
                fit_mode,
                o.config.display_mode,
                input_size=dyn_input_size,
            )
            eye_rects = tuple(
                destination_rect for _source_rect, destination_rect in regions
            )
            # For the GPU buffer path, an exact-aspect Half-SBS frame can be
            # scaled as one packed image. It is equivalent to two eye blits and
            # avoids a second 4K filtering pass/command on the local viewer.
            single_packed_blit = (
                gpu_buffer_source
                and len(regions) == 2
                and regions[0]
                == (
                    (0, 0, self.size[0] // 2, self.size[1]),
                    (0, 0, o.extent[0] // 2, o.extent[1]),
                )
                and regions[1]
                == (
                    (self.size[0] // 2, 0, self.size[0], self.size[1]),
                    (o.extent[0] // 2, 0, o.extent[0], o.extent[1]),
                )
            )
            blit_regions = (
                (((0, 0, self.size[0], self.size[1]), (0, 0, o.extent[0], o.extent[1])),)
                if single_packed_blit
                else regions
            )
            # A full-coverage blit already writes every target pixel, so the
            # full-screen clear is redundant. Letterboxed/cropped layouts keep
            # the clear so the untouched bars remain black.
            clear_target = not blit_destinations_cover_target(blit_regions, o.extent)
            # Image copy preserves stored channel order. Use it only when the
            # source and swapchain formats match; otherwise blit performs the
            # required RGBA/BGRA component conversion.
            copy_command = None
            if (
                fast
                and not clear_target
                and self.size == o.extent
                and self.format == int(getattr(o, "swapchain_format", -1))
                and len(blit_regions) == 1
                and blit_regions[0]
                == (
                    (0, 0, self.size[0], self.size[1]),
                    (0, 0, o.extent[0], o.extent[1]),
                )
            ):
                copy_command = vk.VkImageCopy(
                    srcSubresource=subresource_layers,
                    srcOffset=vk.VkOffset3D(x=0, y=0, z=0),
                    dstSubresource=subresource_layers,
                    dstOffset=vk.VkOffset3D(x=0, y=0, z=0),
                    extent=vk.VkExtent3D(width=o.extent[0], height=o.extent[1], depth=1),
                )
            blit_commands = () if copy_command is not None else tuple(
                vk.VkImageBlit(
                    srcSubresource=subresource_layers,
                    srcOffsets=[
                        vk.VkOffset3D(x=source_rect[0], y=source_rect[1], z=0),
                        vk.VkOffset3D(x=source_rect[2], y=source_rect[3], z=1),
                    ],
                    dstSubresource=subresource_layers,
                    dstOffsets=[
                        vk.VkOffset3D(x=destination_rect[0], y=destination_rect[1], z=0),
                        vk.VkOffset3D(x=destination_rect[2], y=destination_rect[3], z=1),
                    ],
                )
                for source_rect, destination_rect in blit_regions
            )
            if fast:
                geometry_cache[geometry_key] = (
                    regions,
                    eye_rects,
                    blit_regions,
                    clear_target,
                    blit_commands,
                    copy_command,
                )
        geometry = (fit_mode, o.config.display_mode, self.size, o.extent, regions)
        if geometry != o._last_presentation_geometry:
            prefix = "First-frame" if o._last_presentation_geometry is None else "Updated"
            o._last_presentation_geometry = geometry
            o._presentation_geometry_reported = True
            print(
                f"[VulkanLocalViewer] {prefix} presentation geometry: "
                f"fit_mode={fit_mode} display_mode={o.config.display_mode} "
                f"sbs_source={self.size[0]}x{self.size[1]} "
                f"swapchain_extent={o.extent[0]}x{o.extent[1]} "
                f"blit_regions={regions}",
                flush=True,
            )
        if not fast or clear_target:
            clear = cached(
                "clear_value",
                lambda: vk.VkClearColorValue(float32=[0.0, 0.0, 0.0, 1.0]),
            )
            clear_ranges = cached(
                "clear_ranges",
                lambda: [
                    vk.VkImageSubresourceRange(
                        aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
                        baseMipLevel=0,
                        levelCount=1,
                        baseArrayLayer=0,
                        layerCount=1,
                    )
                ],
            )
            vk.vkCmdClearColorImage(
                cmd,
                target,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                clear,
                1,
                clear_ranges,
            )
        # Keep the common buffer path to one region. Separate commands remain
        # the safe crop fallback when the packed frame is not exact-aspect.
        if copy_command is not None:
            vk.vkCmdCopyImage(
                cmd,
                source_image,
                vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                target,
                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                [copy_command],
            )
        else:
            for blit in blit_commands:
                vk.vkCmdBlitImage(
                    cmd,
                    source_image,
                    vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    target,
                    vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    [blit],
                    vk.VK_FILTER_LINEAR,
                )
        overlay_drawn = False
        overlay_ms = 0.0
        overlay_upload_ms = 0.0
        target_layout = vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        media_started = time.perf_counter()
        media_drawn, target_layout = o._record_media_overlays(
            cmd,
            target,
            index,
            eye_rects,
            source_layout=target_layout,
        )
        media_ms = (time.perf_counter() - media_started) * 1000.0
        overlay_ms += media_ms
        for overlay in (o._media_bar_overlay, o._media_browser_overlay, o._media_pointer_overlay):
            if overlay is not None:
                overlay_upload_ms += float(getattr(overlay, "last_upload_ms", 0.0) or 0.0)
        if media_drawn:
            overlay_drawn = True
        cursor_rects = ()
        if o._cursor_texture_overlay is not None:
            try:
                cursor_rects = o._update_cursor_texture_overlay(eye_rects)
            except Exception as exc:
                print(
                    "[VulkanLocalViewer] Cursor texture update failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                cursor_rects = ()
        if o._cursor_texture_overlay is not None and cursor_rects:
            overlay_started = time.perf_counter()
            if o._cursor_texture_overlay.record_rects(
                cmd,
                target,
                index,
                cursor_rects,
                source_layout=target_layout,
            ):
                overlay_drawn = True
                target_layout = vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
            overlay_ms += (time.perf_counter() - overlay_started) * 1000.0
            overlay_upload_ms += float(
                getattr(o._cursor_texture_overlay, "last_upload_ms", 0.0) or 0.0
            )
        if o._fps_overlay is not None and o._fps_overlay.enabled and o._fps_overlay.available:
            # A packed-image blit is only a transfer optimization. Keep the
            # overlay geometry based on the original per-eye presentation
            # regions so SBS stays split into left/right half-width areas and
            # TAB stays split into top/bottom areas.
            overlay_started = time.perf_counter()
            fps_drawn = o._fps_overlay.record(
                cmd,
                target,
                index,
                eye_rects,
                source_layout=target_layout,
            )
            if fps_drawn:
                overlay_drawn = True
                target_layout = vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
            overlay_ms += (time.perf_counter() - overlay_started) * 1000.0
            overlay_upload_ms += float(
                getattr(o._fps_overlay, "last_upload_ms", 0.0) or 0.0
            )
        if not overlay_drawn:
            self._transition(
                cmd,
                target,
                target_layout,
                vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            )
        if gpu_source:
            self._transition(cmd, source_image, vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.VK_IMAGE_LAYOUT_GENERAL)
        vk.vkEndCommandBuffer(cmd)
        record_ms = (time.perf_counter() - stage_started) * 1000.0
        record_cpu_ms = (time.thread_time() - record_cpu_started) * 1000.0
        waits = [o.image_available]
        stages = [vk.VK_PIPELINE_STAGE_TRANSFER_BIT]
        if gpu_source:
            waits.append(self._cuda_ready.semaphore)
            stages.append(vk.VK_PIPELINE_STAGE_TRANSFER_BIT)
        render_finished = o.render_finished[index]
        submit_cache = getattr(self, "_submit_cache", None)
        if submit_cache is None:
            submit_cache = {}
            self._submit_cache = submit_cache
        # The CUDA wait semaphore belongs to the interop session; include its
        # identity so a re-registered semaphore can never reuse a stale struct.
        submit_key = (
            bool(gpu_source),
            index,
            id(self._cuda_ready) if gpu_source else 0,
        )
        submit = submit_cache.get(submit_key) if fast else None
        if submit is None:
            submit = vk.VkSubmitInfo(
                sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                waitSemaphoreCount=len(waits),
                pWaitSemaphores=waits,
                pWaitDstStageMask=stages,
                commandBufferCount=1,
                pCommandBuffers=[cmd],
                signalSemaphoreCount=1,
                pSignalSemaphores=[render_finished],
            )
            if fast:
                submit_cache[submit_key] = submit
        stage_started = time.perf_counter()
        submit_cpu_started = time.thread_time()
        submit_value = vk.vkQueueSubmit(o.queue, 1, [submit], o.fence)
        submit_result = int(vk.VK_SUCCESS if submit_value is None else submit_value)
        if direct and submit_result != int(vk.VK_SUCCESS):
            self._release_direct()
        submit_ms = (time.perf_counter() - stage_started) * 1000.0
        submit_cpu_ms = (time.thread_time() - submit_cpu_started) * 1000.0
        if direct and submit_result == int(vk.VK_SUCCESS):
            self._mark_direct_submitted()
        present_cache = getattr(self, "_present_info_cache", None)
        if present_cache is None:
            present_cache = {}
            self._present_info_cache = present_cache
        present_entry = present_cache.get(index) if fast else None
        if present_entry is None:
            present_info = vk.VkPresentInfoKHR(
                sType=vk.VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                waitSemaphoreCount=1,
                pWaitSemaphores=[render_finished],
                swapchainCount=1,
                pSwapchains=[o.swapchain],
                pImageIndices=[index],
            )
            present_entry = (present_info, vk.ffi.addressof(present_info))
            if fast:
                present_cache[index] = present_entry
        present = cached(
            "present_fn",
            lambda: o._device_function(
                b"vkQueuePresentKHR",
                "VkResult(*)(VkQueue, const VkPresentInfoKHR *)",
            ),
        )
        stage_started = time.perf_counter()
        result = int(present(o.queue, present_entry[1]))
        present_ms = (time.perf_counter() - stage_started) * 1000.0
        total_ms = (time.perf_counter() - frame_started) * 1000.0
        self._last_present_metrics = {
            "vk_fence_wait_ms": fence_ms,
            "vk_acquire_ms": acquire_ms,
            "vk_upload_ms": upload_ms,
            "vk_record_ms": record_ms,
            "vk_record_cpu_ms": record_cpu_ms,
            "vk_monitor_size_ms": monitor_size_ms,
            "vk_overlay_ms": overlay_ms,
            "vk_overlay_upload_ms": overlay_upload_ms,
            "vk_submit_ms": submit_ms,
            "vk_submit_cpu_ms": submit_cpu_ms,
            "vk_present_ms": present_ms,
            "vk_total_ms": total_ms,
        }
        if total_ms >= 100.0:
            self._slow_present_count += 1
            if self._slow_present_count <= 5 or self._slow_present_count % 30 == 0:
                print(
                    "[VulkanLocalViewer] Slow present stages: "
                    f"total={total_ms:.1f}ms fence={fence_ms:.1f}ms "
                    f"fence_result={fence_result} acquire={acquire_ms:.1f}ms "
                    f"acquire_result={acquire_result} "
                    f"upload={upload_ms:.1f}ms record={record_ms:.1f}ms "
                    f"record_cpu={record_cpu_ms:.1f}ms "
                    f"monitor_size={monitor_size_ms:.1f}ms "
                    f"overlay={overlay_ms:.1f}ms "
                    f"overlay_upload={overlay_upload_ms:.1f}ms "
                    f"submit={submit_ms:.1f}ms submit_result={submit_result} "
                    f"submit_cpu={submit_cpu_ms:.1f}ms "
                    f"present={present_ms:.1f}ms present_result={result} "
                    f"gpu={gpu_source} rocm={self._rocm_interop} fit={fit_mode}",
                    flush=True,
                )
        o._swap_image_initialized[index] = True
        if o.is_swapchain_recreate_result(result) or recreate_after_present:
            o.recreate_swapchain()
            self._image_initialized = True
            return False
        if result != int(vk.VK_SUCCESS):
            if direct:
                self._release_direct()
            raise RuntimeError(f"Vulkan local-viewer present failed ({result})")
        self._image_initialized = True
        return True

    def close(self) -> None:
        vk, device = self.owner.vk, self.owner.device
        DIRECT_SINK.unregister(self)
        self._release_direct()
        self._disable_cuda_interop("close", announce=False)
        if getattr(self, "_mapped", None) is not None:
            try:
                vk.vkUnmapMemory(device, self.memory)
            except Exception:
                pass
            self._mapped = None
            self._mapped_view = None
        if self.image is not None: vk.vkDestroyImage(device, self.image, None)
        if self.image_memory is not None: vk.vkFreeMemory(device, self.image_memory, None)
        if self.buffer is not None: vk.vkDestroyBuffer(device, self.buffer, None)
        if self.memory is not None: vk.vkFreeMemory(device, self.memory, None)


def run_vulkan_local_viewer(*, runtime_q: Any, shutdown_event: Any, config: VulkanLocalViewerConfig) -> None:
    """Run the Vulkan window and consume only the newest completed SBS frame."""
    viewer: VulkanLocalViewer | None = None
    preview_viewer: VulkanLocalViewer | None = None
    preview_disabled = not bool(config.window_preview)
    cached_result = None
    cached_frame = None
    cached_generation = None
    cached_path = "host"
    next_present_at = 0.0
    ready_wait_seconds = 0.0
    last_presented_at = 0.0
    vsync_handoff_stalled = False
    vsync_handoff_wait_logged = False
    pending_media_item = None
    pending_media_items = deque()
    media_owner = getattr(config.on_media_presented, "__self__", None)
    media_clock_provider = getattr(media_owner, "media_presentation_clock", None)

    def _vsync_refresh_hz() -> float:
        try:
            refresh_hz = float(getattr(viewer, "_output_refresh_hz", 0) or 0.0)
        except (TypeError, ValueError):
            refresh_hz = 0.0
        if refresh_hz < 20.0:
            refresh_hz = 60.0
        return refresh_hz

    def _vsync_handoff_timeout() -> float:
        """Bound the VSync queue hand-off wait to roughly one refresh."""
        return min(0.05, max(0.004, 1.25 / _vsync_refresh_hz()))

    def _preview_consumer_is_active() -> bool:
        """Return whether the current desktop preview can accept GPU frames."""
        candidate = viewer
        if candidate is None or getattr(candidate, "window", None) is None:
            return False
        glfw = getattr(candidate, "glfw", None)
        get_attrib = getattr(glfw, "get_window_attrib", None)
        iconified = getattr(glfw, "ICONIFIED", None)
        if not callable(get_attrib) or iconified is None:
            return True
        try:
            return not bool(get_attrib(candidate.window, iconified))
        except Exception:
            return True

    def _initialize_main_viewer() -> None:
        nonlocal viewer
        if viewer is not None:
            return
        try:
            viewer = VulkanLocalViewer(config)
            packer = getattr(runtime_q, "_d2s_packer", None)
            if packer is not None:
                viewer.upstream_fps_provider = getattr(
                    packer, "take_published_fps", None
                )
            from utils.sys_load import install_system_load_sampler

            system_load = install_system_load_sampler(cpu=False)
            if system_load is not None:
                viewer.sys_load_provider = system_load.snapshot
            viewer.initialize()
            adapter_luid = int(getattr(viewer, "_adapter_luid", 0) or 0)
            set_luid = getattr(system_load, "set_adapter_luid", None)
            if adapter_luid and callable(set_luid):
                set_luid(adapter_luid)
            print("[VulkanLocalViewer] Vulkan local window initialized", flush=True)
        except Exception as vulkan_exc:
            if os.environ.get("D2S_GPU_IMAGE_PIPELINE_REQUIRED", "0") == "1":
                raise RuntimeError(
                    f"GPU-only local viewer has no Vulkan display path: "
                    f"{type(vulkan_exc).__name__}: {vulkan_exc}"
                ) from vulkan_exc
            print(
                f"[VulkanLocalViewer] Vulkan init failed ({vulkan_exc}); trying fallback",
                flush=True,
            )
            if viewer is not None:
                viewer.close()
            viewer = None
            if sys.platform == "darwin":
                try:
                    from viewer.macos_metal_viewer import MetalLocalViewer

                    viewer = MetalLocalViewer(config)
                    viewer.initialize()
                    print("[VulkanLocalViewer] Using Metal fallback viewer", flush=True)
                except Exception as metal_exc:
                    print(
                        f"[MetalLocalViewer] Metal fallback failed ({metal_exc}); "
                        "trying OpenGL",
                        flush=True,
                    )
                    if viewer is not None:
                        try:
                            viewer.close()
                        except Exception:
                            pass
                    viewer = None
            if viewer is None:
                try:
                    from viewer.opengl_local_viewer import OpenGLLocalViewer

                    fallback_config = config
                    if (
                        sys.platform == "win32"
                        and config.on_capture_window_exclusion is not None
                    ):
                        fallback_config = replace(
                            config,
                            on_capture_window_exclusion=None,
                            on_capture_windows_initialized=None,
                            exclude_from_capture=True,
                        )
                    viewer = OpenGLLocalViewer(fallback_config)
                    viewer.initialize()
                    print(
                        "[VulkanLocalViewer] Using OpenGL fallback viewer",
                        flush=True,
                    )
                except Exception as gl_exc:
                    raise RuntimeError(
                        f"All viewer backends failed: Vulkan({vulkan_exc}), "
                        f"Metal/OpenGL({gl_exc})"
                    ) from vulkan_exc

    def _initialize_preview_viewer() -> None:
        nonlocal preview_viewer, preview_disabled
        if preview_viewer is not None or preview_disabled:
            return
        preview_config = replace(
            config,
            title=f"{config.title} - Debug Preview",
            monitor_index=(
                int(config.preview_monitor_index)
                if config.preview_monitor_index is not None
                else int(config.monitor_index)
            ),
            fullscreen=False,
            window_preview=False,
            show_fps=False,
            display_mode="Mono",
            display_fit_mode="contain",
            display_fit_mode_provider=None,
            display_fit_enabled=True,
            on_sbs_fps=None,
            on_breakdown_inc=None,
            on_breakdown_add_time=None,
            direct_staging=False,
            manage_glfw_lifecycle=False,
            exclude_from_capture=False,
            hide_cursor_overlay=False,
        )
        try:
            preview_viewer = VulkanLocalViewer(preview_config)
            preview_viewer.initialize()
            print(
                "[VulkanLocalViewer] Additional debug preview initialized",
                flush=True,
            )
        except Exception as exc:
            if preview_viewer is not None:
                preview_viewer.close()
            preview_viewer = None
            preview_disabled = True
            print(
                "[VulkanLocalViewer] Additional debug preview unavailable: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    media_capture = str(getattr(config, "capture_mode", "")).strip().casefold() in {
        "file", "video"
    }
    media_pts_pacing = media_capture and callable(media_clock_provider)
    present_asap_default = "0" if media_capture else "1"
    present_asap = (
        os.environ.get("D2S_PRESENT_ASAP", present_asap_default).strip().lower()
        not in {"0", "false", "no", "off"}
    )
    if present_asap:
        print(
            "[VulkanLocalViewer] Present ASAP active: fresh frames submit "
            "on arrival; reuse frames stay paced (D2S_PRESENT_ASAP=0 disables)",
            flush=True,
        )

    try:
        # Always create the viewer before waiting for captured frames. Window
        # capture can take time to produce its first frame (or fail to find
        # the target); deferring initialization until that frame leaves the
        # process alive with no visible window and no actionable log output.
        _initialize_main_viewer()
        if config.on_capture_windows_initialized is not None:
            # Create every capture-excluded native window before the display
            # session starts. The initial exclusion list is applied at stream
            # creation; live list updates are backend-specific.
            _initialize_preview_viewer()
            config.on_capture_windows_initialized()

        while not shutdown_event.is_set():
            try:
                runtime_q._d2s_preview_consumer_active = _preview_consumer_is_active()
            except Exception:
                pass
            wait_ready = getattr(viewer, "wait_for_present_ready", None)
            if not bool(getattr(runtime_q, "_d2s_ordered", False)) and callable(wait_ready):
                # Waiting after dequeue makes the selected frame grow stale
                # during GPU contention. Keep latest-wins ownership upstream
                # until the previous submission has actually finished.
                ready_started = time.perf_counter()
                ready = wait_ready()
                ready_wait_seconds += time.perf_counter() - ready_started
                if not ready:
                    if preview_viewer is not None:
                        try:
                            preview_viewer.poll_events()
                        except StopIteration:
                            preview_viewer.close()
                            preview_viewer = None
                            preview_disabled = True
                    continue
            paced = (
                cached_frame is not None
                and not config.vsync
                and not present_asap
                and not media_pts_pacing
            )
            frame_grace = (
                0.002
                if paced and getattr(runtime_q, "_d2s_packer", None) is not None
                else 0.0
            )
            scheduled_deadline = next_present_at
            if paced:
                # Leave the 2 ms latest-frame grace before the absolute
                # deadline. A result that arrives early is held until the
                # deadline, then the latest queued result is selected.
                remaining = (
                    scheduled_deadline - frame_grace - time.perf_counter()
                )
                if remaining > 0.0 and shutdown_event.wait(remaining):
                    break
            reused = False
            try:
                if paced:
                    queue_timeout = max(
                        0.0, scheduled_deadline - time.perf_counter()
                    )
                elif cached_frame is not None and not config.vsync and present_asap:
                    # Wait only for a reusable-frame deadline. A fresh result
                    # wakes get() immediately; after a timeout keep waiting on
                    # the next refresh instead of spinning on cached presents.
                    queue_timeout = min(0.05, max(0.0, next_present_at - time.perf_counter()))
                elif cached_frame is not None:
                    # Present already paces the VSync loop. Briefly wait for a
                    # freshly prepared frame so a publication just after the
                    # prior poll is not replaced before the next refresh.
                    queue_timeout = (
                        0.0 if vsync_handoff_stalled else _vsync_handoff_timeout()
                    )
                    if last_presented_at > 0.0 and not present_asap:
                        # Keep the legacy refresh-boundary hand-off when ASAP
                        # is disabled.
                        boundary_wait = (
                            last_presented_at
                            + 1.0 / _vsync_refresh_hz()
                            - time.perf_counter()
                        )
                        queue_timeout = min(
                            queue_timeout, max(0.0, boundary_wait)
                        )
                    if not vsync_handoff_wait_logged:
                        vsync_handoff_wait_logged = True
                        print(
                            "[VulkanLocalViewer] VSync hand-off wait: "
                            f"{queue_timeout * 1000.0:.1f}ms "
                            f"(refresh {1000.0 / _vsync_refresh_hz():.1f}ms)",
                            flush=True,
                        )
                else:
                    queue_timeout = 0.05
                if pending_media_item is not None:
                    result, _started = pending_media_item
                    pending_media_item = None
                elif pending_media_items:
                    result, _started = pending_media_items.popleft()
                else:
                    result, _started = runtime_q.get(
                        # This grace only catches a newly published result; an
                        # empty queue reuses the cached frame at the next refresh.
                        timeout=queue_timeout
                    )
                vsync_handoff_stalled = False
            except queue.Empty:
                if viewer is not None and cached_frame is not None:
                    # Keep submitting the last valid GPU frame while depth
                    # inference is producing the next result. This path never
                    # increments the fresh depth-present counter.
                    result = cached_result
                    frame = cached_frame
                    reused = True
                    vsync_handoff_stalled = True
                else:
                    if viewer is not None:
                        viewer.poll_events()
                    if preview_viewer is not None:
                        try:
                            preview_viewer.poll_events()
                        except StopIteration:
                            preview_viewer.close()
                            preview_viewer = None
                            preview_disabled = True
                    continue
            if not reused and not media_frame_depth_ready_for_presentation(
                result, config.capture_mode
            ):
                # Keep the wall-clock media position/audio moving, but do not
                # display a frame whose own depth inference is incomplete.
                _release_item(result)
                if config.on_breakdown_inc is not None:
                    config.on_breakdown_inc("media_depth_incomplete_drop", 1)
                continue
            if not reused and callable(media_clock_provider):
                clock = media_clock_provider() or {}
                metadata = getattr(result, "debug_info", None) or {}
                generation = metadata.get("media_generation")
                if clock.get("generation") is not None and generation is not None and clock["generation"] != generation:
                    _release_item(result)  # Seek/open invalidates only the old media generation.
                    continue
                if (cached_frame is not None and clock.get("generation") == generation
                        and cached_generation == generation
                        and clock.get("playing") is False):
                    # Pause keeps the last displayed GPU image. Hold the next
                    # selected output without releasing or draining FIFO frames.
                    pending_media_item = (result, _started)
                    result, frame, reused = cached_result, cached_frame, True
            if not reused and paced:
                remaining = scheduled_deadline - time.perf_counter()
                if remaining > 0.0 and shutdown_event.wait(remaining):
                    break
                # Keep latest-wins semantics at the deadline, even if another
                # prepared frame replaced the one received during the grace.
                if not media_pts_pacing and not bool(getattr(runtime_q, "_d2s_ordered", False)):
                    while True:
                        try:
                            candidate = runtime_q.get_nowait()
                        except queue.Empty:
                            break
                        _release_item(result)
                        result, _started = candidate
                        if config.on_breakdown_inc is not None:
                            config.on_breakdown_inc("viewer_get", 1)
                            config.on_breakdown_inc("viewer_drop", 1)
            if not reused:
                if config.on_breakdown_inc is not None:
                    config.on_breakdown_inc("viewer_get", 1)
                if not media_pts_pacing and not bool(getattr(runtime_q, "_d2s_ordered", False)):
                    while True:
                        try:
                            candidate = runtime_q.get_nowait()
                        except queue.Empty:
                            break
                        _release_item(result)
                        result, _started = candidate
                        if config.on_breakdown_inc is not None:
                            config.on_breakdown_inc("viewer_get", 1)
                            config.on_breakdown_inc("viewer_drop", 1)
                # Pass the whole result when the runtime shipped a host-packed
                # frame; present() unpacks viewer_frame_np directly.
                frame = (
                    result
                    if (
                        getattr(result, "viewer_frame_np", None) is not None
                        or getattr(result, "viewer_frame_direct", None) is not None
                        or getattr(result, "viewer_frame_cuda", None) is not None
                        or getattr(result, "viewer_native", None) is not None
                    )
                    else getattr(result, "sbs", None)
                )
                if frame is None:
                    _release_item(result)
                    continue
            if viewer is None:
                _initialize_main_viewer()
            if preview_viewer is None and not preview_disabled:
                _initialize_preview_viewer()
            if not reused and str(config.capture_mode).casefold() in {"file", "video"}:
                metadata = getattr(result, "debug_info", None) or {}
                clock = media_clock_provider() if callable(media_clock_provider) else {}
                media_deadline = _resolve_media_presentation_deadline(metadata, clock)
                if media_deadline is not None:
                    # Keep every selected GPU image, but do not display a
                    # prepared future frame early. Rebase to newer ready frames
                    # while waiting so a realtime queue does not lose an entire
                    # future-frame window to latest-wins overwrites.
                    submit_at = media_deadline - 0.5 / _vsync_refresh_hz()
                    while not shutdown_event.is_set():
                        remaining = submit_at - time.perf_counter()
                        if remaining <= 0.0:
                            break
                        viewer.poll_events()
                        clock = media_clock_provider() if callable(media_clock_provider) else {}
                        clock_generation = clock.get("generation")
                        current_generation = metadata.get("media_generation")
                        if (
                            clock_generation is not None
                            and current_generation is not None
                            and clock_generation != current_generation
                        ):
                            if result is not None:
                                _release_item(result)
                            while pending_media_items:
                                _release_item(pending_media_items.popleft()[0])
                            result = None
                            frame = None
                            metadata = {}
                            submit_at = time.perf_counter() + 0.01
                            continue
                        if (
                            clock.get("playing") is False
                            and clock_generation == current_generation
                            and cached_generation == current_generation
                        ):
                            pending_media_item = (result, _started) if result is not None else None
                            result = None
                            break
                        if not bool(getattr(runtime_q, "_d2s_ordered", False)):
                            last_item = pending_media_items[-1] if pending_media_items else (
                                (result, _started) if result is not None else None
                            )
                            last_metadata = (
                                getattr(last_item[0], "debug_info", None) or {}
                                if last_item is not None else {}
                            )
                            for candidate_item in _drain_pending_media_items(runtime_q):
                                candidate = candidate_item[0]
                                candidate_metadata = getattr(candidate, "debug_info", None) or {}
                                candidate_generation = candidate_metadata.get("media_generation")
                                candidate_index = candidate_metadata.get("source_frame_index")
                                last_generation = None
                                last_index = None
                                if last_item is not None:
                                    last_generation = last_metadata.get("media_generation")
                                    last_index = last_metadata.get("source_frame_index")
                                if (
                                    candidate_generation is not None
                                    and last_generation is not None
                                    and candidate_generation != last_generation
                                ):
                                    _release_item(candidate)
                                    continue
                                if (
                                    clock_generation is not None
                                    and candidate_generation is not None
                                    and clock_generation != candidate_generation
                                ):
                                    _release_item(candidate)
                                    continue
                                if not media_frame_depth_ready_for_presentation(
                                    candidate, config.capture_mode
                                ):
                                    _release_item(candidate)
                                    continue
                                if (
                                    last_item is not None
                                    and candidate_generation == last_generation
                                    and last_index is not None
                                ):
                                    try:
                                        if int(candidate_index) <= int(last_index):
                                            _release_item(candidate)
                                            continue
                                    except (TypeError, ValueError):
                                        pass
                                if len(pending_media_items) >= 16:
                                    _release_item(candidate)
                                    if config.on_breakdown_inc is not None:
                                        config.on_breakdown_inc("viewer_drop", 1)
                                    continue
                                pending_media_items.append(candidate_item)
                                last_item = candidate_item
                                last_metadata = candidate_metadata
                        shutdown_event.wait(min(0.01, remaining))
                    if pending_media_item is not None:
                        continue
                    if result is None:
                        continue
                    if shutdown_event.is_set():
                        _release_item(result)
                        break
            present_started = time.perf_counter()
            frame_path = (
                cached_path if reused else
                "direct" if getattr(result, "viewer_frame_direct", None) is not None else
                "native" if getattr(result, "viewer_native", None) is not None else "host"
            )
            cached_present = getattr(viewer, "_present_cached", None)
            presented = cached_present() if reused and callable(cached_present) else viewer.present(frame)
            show_capture_window = getattr(viewer, "show_capture_window_after_first_present", None)
            if presented is not False and callable(show_capture_window):
                show_capture_window()
            presented_at = time.perf_counter()
            frame_ready_wait_seconds = ready_wait_seconds
            ready_wait_seconds = 0.0
            if frame_ready_wait_seconds > 0.0 and config.on_breakdown_add_time is not None:
                config.on_breakdown_add_time("local_present_ready_wait", frame_ready_wait_seconds)
            if presented is not False and not reused:
                debug_info = getattr(result, "debug_info", None)
                source = getattr(viewer, "_last_present_source", None)
                present_metrics = getattr(source, "_last_present_metrics", None)
                if isinstance(debug_info, dict) and isinstance(present_metrics, dict):
                    debug_info.update(present_metrics)
                stage_timing: dict[str, float] = {}
                if frame_ready_wait_seconds > 0.0:
                    stage_timing["viewer_ready_wait_ms"] = frame_ready_wait_seconds * 1000.0
                if isinstance(debug_info, dict):
                    for key in (
                        "capture_to_runtime_start_ms",
                        "capture_to_runtime_ready_ms",
                        "capture_wait_ms",
                        "sck_callback_to_runtime_ms",
                        "runtime_execution_ms",
                        "runtime_gpu_wait_ms",
                        "runtime_completion_ms",
                        "depth_preprocess_ms",
                        "depth_model_ms",
                        "depth_postprocess_ms",
                        "metal_synthesis_gpu_ms",
                        "metal_handoff_copy_ms",
                        "metal_warp_threads",
                        "native_coreml_metal_vulkan_alias",
                        "native_coreml_ring_fallback",
                        "native_coreml_host_handoff_copy_count",
                        "native_coreml_gpu_copy_count",
                        "sck_presentation_time",
                        "sck_callback_time",
                        "capture_poll_returned_at",
                        "vk_fence_wait_ms",
                        "vk_acquire_ms",
                        "vk_upload_ms",
                        "vk_record_ms",
                        "vk_record_cpu_ms",
                        "vk_monitor_size_ms",
                        "vk_overlay_ms",
                        "vk_overlay_upload_ms",
                        "vk_submit_ms",
                        "vk_submit_cpu_ms",
                        "vk_present_ms",
                        "vk_total_ms",
                    ):
                        try:
                            stage_timing[key] = float(debug_info[key])
                        except (KeyError, TypeError, ValueError):
                            pass
                    ready_at = debug_info.get("viewer_ready_at")
                    try:
                        ready_at = float(ready_at)
                    except (TypeError, ValueError):
                        ready_at = None
                    if ready_at is not None:
                        stage_timing["viewer_ready_at"] = ready_at
                        stage_timing["viewer_queue_ms"] = max(
                            0.0, (present_started - ready_at) * 1000.0
                        )
                stage_timing["present_call_ms"] = max(
                    0.0, (presented_at - present_started) * 1000.0
                )
                stage_timing["presented_at"] = presented_at
                record_latency = getattr(viewer, "record_frame_latency", None)
                if callable(record_latency):
                    record_latency(
                        _started,
                        stage_timing=stage_timing,
                        anchor_time=(
                            stage_timing.get("sck_callback_time") or stage_timing.get("capture_poll_returned_at")
                        ),
                    )
            # Preserve the clock: relative waits accumulate scheduler oversleep
            # and turn 60 Hz into roughly 57 FPS on macOS.
            if next_present_at == 0.0:
                next_present_at = present_started
            interval = 1.0 / _vsync_refresh_hz()
            next_present_at += interval
            if presented is not False and not reused:
                calibrate_phase = getattr(
                    viewer, "calibrate_present_deadline", None
                )
                if callable(calibrate_phase):
                    next_present_at = calibrate_phase(
                        next_present_at,
                        _vsync_refresh_hz(),
                    )
            if next_present_at <= presented_at:
                # Drop elapsed slots. Immediately catching up after a stall
                # produces a short burst followed by another uneven gap.
                next_present_at += (
                    int((presented_at - next_present_at) / interval) + 1
                ) * interval
            if config.on_breakdown_add_time is not None:
                config.on_breakdown_add_time(
                    "local_present", presented_at - present_started
                )
            # Older fallback viewers returned None for success. The Vulkan
            # viewer returns an explicit bool, so failed submissions are not
            # counted as presented frames.
            if presented is not False and not reused and str(config.capture_mode).casefold() in {"file", "video"}:
                observe_media = getattr(viewer, "observe_media_presentation", None)
                if callable(observe_media):
                    observe_media(result)
                if config.on_media_presented is not None:
                    config.on_media_presented(getattr(result, "debug_info", None) or {}, presented_at)
            if presented is not False and config.on_breakdown_inc is not None:
                config.on_breakdown_inc("local_presented_frame", 1)
                if not reused and bool(getattr(result, "depth_complete", False)):
                    config.on_breakdown_inc("local_depth_presented_frame", 1)
                if reused:
                    config.on_breakdown_inc("local_reused_presented", 1)
                config.on_breakdown_inc(f"local_{frame_path}_presented", 1)
            if presented is not False:
                record_present = getattr(viewer, "record_present", None)
                if callable(record_present):
                    record_present(reused)
            if (
                presented is not False
                and config.on_breakdown_add_time is not None
            ):
                previous_present = getattr(viewer, "_last_present_timestamp", None)
                if previous_present is not None:
                    config.on_breakdown_add_time(
                        "local_present_interval", presented_at - previous_present
                    )
                viewer._last_present_timestamp = presented_at
            if presented is not False and not reused and cached_result is not result:
                if cached_result is not None:
                    _release_item(cached_result)
                cached_result = result
                cached_frame = frame
                cached_generation = (getattr(result, "debug_info", None) or {}).get("media_generation")
                cached_path = frame_path
            elif presented is False and not reused:
                _release_item(result)
                continue
            if preview_viewer is not None and not reused:
                preview_frame = depth_preview_frame(result)
                if preview_frame is None:
                    continue
                preview_started = time.perf_counter()
                try:
                    preview_presented = preview_viewer.present(preview_frame)
                    show_capture_window = getattr(
                        preview_viewer,
                        "show_capture_window_after_first_present",
                        None,
                    )
                    if (
                        preview_presented is not False
                        and callable(show_capture_window)
                    ):
                        show_capture_window()
                    if config.on_breakdown_add_time is not None:
                        config.on_breakdown_add_time(
                            "local_preview_present",
                            time.perf_counter() - preview_started,
                        )
                    if config.on_breakdown_inc is not None:
                        config.on_breakdown_inc("local_preview_presented_frame", 1)
                except Exception as exc:
                    preview_viewer.close()
                    preview_viewer = None
                    preview_disabled = True
                    print(
                        "[VulkanLocalViewer] Additional debug preview stopped: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
            if presented is not False:
                last_presented_at = presented_at
                if config.vsync and (reused or not present_asap):
                    # VSync reuse stays on the refresh grid. With VSync off,
                    # queue hand-off already waits for content; do not add a
                    # second refresh delay after presenting it.
                    interval = 1.0 / _vsync_refresh_hz()
                    if presented_at - present_started < interval * 0.5:
                        remaining = next_present_at - time.perf_counter()
                        if remaining > 0.0:
                            time.sleep(min(remaining, interval))
    except StopIteration:
        shutdown_event.set()
    finally:
        packer = getattr(runtime_q, "_d2s_packer", None)
        if packer is not None:
            # Stop native writes before the viewer unmaps its staging ring.
            packer.stop()
            from utils.queue_utils import clear_nonblocking

            clear_nonblocking(runtime_q)
        if pending_media_item is not None:
            _release_item(pending_media_item)
        while pending_media_items:
            _release_item(pending_media_items.popleft()[0])
        if cached_result is not None:
            _release_item(cached_result)
        if preview_viewer is not None:
            preview_viewer.close()
        if viewer is not None:
            viewer.close()
