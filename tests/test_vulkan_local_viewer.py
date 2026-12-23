from __future__ import annotations

import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import viewer.vulkan_local_viewer as local_viewer_module
from utils.queue_utils import media_frame_depth_ready_for_presentation
from viewer.vulkan_local_viewer import (
    LOCAL_VIEWER_SOURCE_FORMAT,
    VulkanLocalViewer,
    VulkanLocalViewerConfig,
    _choose_present_device_candidate,
    _drain_pending_media_items,
    _has_gpu_present_source,
    _resolve_media_presentation_deadline,
    capture_refresh_warning_needed,
    choose_present_mode,
    choose_srgb_surface_format,
    configure_glfw_taskbar_icon,
    configure_glfw_window_hints,
    configure_taskbar_window_style,
    depth_preview_frame,
    depth_to_effective_disparity,
    depth_to_red_blue_rgb,
    direct_display_capability,
    display_refresh_warning_needed,
    effective_disparity_to_red_blue_rgb,
    fit_rect,
    frame_to_cuda_rgba,
    frame_to_rgba_bytes,
    full_screen_exclusive_capability,
    is_exclusive_fullscreen_toggle,
    present_fps_if_due,
    presentation_blit_regions,
    run_vulkan_local_viewer,
    should_request_full_screen_exclusive,
    should_restore_persistent_fullscreen,
)


class _Format:
    def __init__(self, value: int) -> None:
        self.format = value


class _WindowHintGlfw:
    CLIENT_API = 1
    NO_API = 2
    RESIZABLE = 3
    AUTO_ICONIFY = 4
    VISIBLE = 5
    DECORATED = 6
    FLOATING = 7
    FOCUS_ON_SHOW = 8
    TRUE = 1
    FALSE = 0

    def __init__(self):
        self.hints = {}
        self.reset_count = 0

    def default_window_hints(self):
        self.hints = {}
        self.reset_count += 1

    def window_hint(self, key, value):
        self.hints[key] = value


class _VulkanFormats:
    VK_FORMAT_B8G8R8A8_SRGB = 50
    VK_FORMAT_R8G8B8A8_SRGB = 43


class _VulkanPresentModes:
    VK_PRESENT_MODE_IMMEDIATE_KHR = 0
    VK_PRESENT_MODE_MAILBOX_KHR = 1
    VK_PRESENT_MODE_FIFO_KHR = 2
    VK_PRESENT_MODE_FIFO_LATEST_READY_KHR = 1000361000


class _GlfwKeys:
    KEY_ENTER = 257
    PRESS = 1
    RELEASE = 0
    MOD_ALT = 4


def test_display_refresh_warning_detects_slow_output_display() -> None:
    assert display_refresh_warning_needed(30, 58.0)
    assert display_refresh_warning_needed(50, 40.0)
    assert display_refresh_warning_needed(60, 90.0)
    assert not display_refresh_warning_needed(60, 58.0)
    assert not display_refresh_warning_needed(120, 58.0)
    assert not display_refresh_warning_needed(0, 58.0)


def test_vulkan_browser_wheel_uses_grid_scroll_extent() -> None:
    viewer = object.__new__(VulkanLocalViewer)
    viewer._media_state = {
        "browser_visible": True,
        "browser_view_mode": "grid",
        "browser_entries": [
            {"name": f"movie-{index}.mp4", "path": f"F:/movie-{index}.mp4", "kind": "video"}
            for index in range(30)
        ],
    }
    viewer._media_browser_scroll = 18
    viewer._media_panel_hovered = True
    viewer._media_last_activity = 0.0
    viewer._refresh_media_textures = lambda: None

    viewer._on_scroll(None, 0.0, -1.0)

    assert viewer._media_browser_scroll == 21


def test_capture_refresh_warning_detects_input_display_below_target() -> None:
    assert capture_refresh_warning_needed(60, 64)
    assert capture_refresh_warning_needed(120, 121)
    assert not capture_refresh_warning_needed(60, 60)
    assert not capture_refresh_warning_needed(120, 64)
    assert not capture_refresh_warning_needed(0, 64)


def test_capture_refresh_warning_is_reported_only_once() -> None:
    warnings = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            on_sbs_fps=lambda _fps, _frames: 64,
            on_capture_refresh_warning=lambda hz, target: warnings.append(
                (hz, target)
            ),
        )
    )
    viewer._input_refresh_hz = 60

    viewer._report_present_fps(58.0, 300)
    viewer._report_present_fps(57.0, 600)

    assert warnings == [(60, 64)]


def test_display_refresh_warning_is_reported_only_once() -> None:
    warnings = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            fullscreen=True,
            on_display_refresh_warning=lambda hz, fps: warnings.append((hz, fps)),
        )
    )
    viewer._exclusive_fullscreen = True
    viewer._output_refresh_hz = 30

    viewer._report_present_fps(58.0, 300)
    viewer._report_present_fps(57.0, 600)

    assert warnings == [(30, 58.0)]


def test_fit_rect_letterboxes_wide_sbs_frame() -> None:
    assert fit_rect((3840, 1080), (1280, 720)) == (0, 180, 1280, 360)


def test_capture_compatible_fullscreen_disables_exclusive_request() -> None:
    assert should_request_full_screen_exclusive(True, False)
    assert not should_request_full_screen_exclusive(True, True)
    assert not should_request_full_screen_exclusive(False, False)


def test_display_fit_feature_is_enabled_by_default() -> None:
    assert VulkanLocalViewerConfig().display_fit_enabled is True


def test_local_viewer_selects_inference_adapter_even_if_enumerated_later() -> None:
    nvidia = (object(), "NVIDIA GeForce RTX 2070", 0, 0x100)
    amd = (object(), "AMD Radeon RX 9060 XT", 1, 0x200)

    selected, interop_allowed = _choose_present_device_candidate(
        [nvidia, amd], "AMD Radeon RX 9060 XT", 0x200
    )

    assert selected is amd
    assert interop_allowed


def test_local_viewer_disables_interop_if_preferred_adapter_cannot_present() -> None:
    nvidia = (object(), "NVIDIA GeForce RTX 2070", 0, 0x100)

    selected, interop_allowed = _choose_present_device_candidate(
        [nvidia], "AMD Radeon RX 9060 XT", 0x200
    )

    assert selected is nvidia
    assert not interop_allowed


def test_local_viewer_uses_luid_when_gpu_names_are_identical() -> None:
    first = (object(), "AMD Radeon RX 9060 XT", 0, 0x100)
    second = (object(), "AMD Radeon RX 9060 XT", 1, 0x200)

    selected, interop_allowed = _choose_present_device_candidate(
        [first, second], "AMD Radeon RX 9060 XT", 0x200
    )

    assert selected is second
    assert interop_allowed


def test_local_viewer_disables_interop_when_inference_luid_is_unknown() -> None:
    amd = (object(), "AMD Radeon RX 9060 XT", 0, 0x200)

    selected, interop_allowed = _choose_present_device_candidate(
        [amd], "AMD Radeon RX 9060 XT"
    )

    assert selected is amd
    assert not interop_allowed


def test_local_viewer_uses_one_present_semaphore_per_swapchain_image() -> None:
    destroyed = []
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.device = object()
    viewer.swap_images = [object(), object(), object()]
    viewer.vk = SimpleNamespace(
        VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO=1,
        VkSemaphoreCreateInfo=lambda **kwargs: kwargs,
        vkCreateSemaphore=lambda *_args: object(),
        vkDestroySemaphore=lambda _device, semaphore, _allocator: destroyed.append(
            semaphore
        ),
    )

    viewer._create_render_finished_semaphores()

    assert len(viewer.render_finished) == len(viewer.swap_images)
    assert len({id(semaphore) for semaphore in viewer.render_finished}) == 3

    viewer._destroy_render_finished_semaphores()

    assert len(destroyed) == 3
    assert viewer.render_finished == []


def test_display_fit_contain_adds_only_expected_letterbox_bars() -> None:
    # Half-SBS contain: eye W/2xH, Full vs Half keep original capture ratio
    assert presentation_blit_regions(
        (3840, 2160), (3840, 2400), "contain", "Half-SBS"
    ) == (
        ((0, 0, 1920, 2160), (0, 120, 1920, 2280)),
        ((1920, 0, 3840, 2160), (1920, 120, 3840, 2280)),
    )


def test_media_presentation_does_not_use_output_monitor_aspect() -> None:
    source = object.__new__(local_viewer_module._TransferSource)
    owner = SimpleNamespace(
        config=SimpleNamespace(capture_mode="Video", input_size=None)
    )
    assert source._input_size_for_presentation(owner) == (None, 0.0)


def test_media_half_sbs_contain_uses_decoded_frame_aspect() -> None:
    assert presentation_blit_regions(
        (3840, 1920), (3840, 2160), "contain", "Half-SBS"
    ) == (
        ((0, 0, 1920, 1920), (0, 120, 1920, 2040)),
        ((1920, 0, 3840, 1920), (1920, 120, 3840, 2040)),
    )


def test_display_fit_contain_uses_single_eye_aspect_for_full_sbs() -> None:
    assert presentation_blit_regions(
        (7680, 2160), (3840, 2400), "contain", "Full-SBS"
    ) == (
        ((0, 0, 3840, 2160), (0, 660, 1920, 1740)),
        ((3840, 0, 7680, 2160), (1920, 660, 3840, 1740)),
    )


def test_display_fit_cover_crops_half_sbs_eyes_symmetrically() -> None:
    assert presentation_blit_regions(
        (3840, 2160), (3840, 2400), "cover", "Half-SBS"
    ) == (
        ((96, 0, 1824, 2160), (0, 0, 1920, 2400)),
        ((2016, 0, 3744, 2160), (1920, 0, 3840, 2400)),
    )


def test_display_fit_cover_reverses_crop_axis_for_taller_input() -> None:
    assert presentation_blit_regions(
        (3840, 2400), (3840, 2160), "cover", "Half-SBS"
    ) == (
        ((0, 120, 1920, 2280), (0, 0, 1920, 2160)),
        ((1920, 120, 3840, 2280), (1920, 0, 3840, 2160)),
    )


def test_display_fit_cover_preserves_full_sbs_eye_boundaries() -> None:
    # FullSBS WxH per eye, cover short side to half
    assert presentation_blit_regions(
        (7680, 2160), (3840, 2400), "cover", "Full-SBS"
    ) == (
        ((1056, 0, 2784, 2160), (0, 0, 1920, 2400)),
        ((4896, 0, 6624, 2160), (1920, 0, 3840, 2400)),
    )


def test_display_fit_cover_preserves_half_tab_eye_boundaries() -> None:
    assert presentation_blit_regions(
        (3840, 2160), (3840, 2400), "cover", "Half-TAB"
    ) == (
        ((192, 0, 3648, 1080), (0, 0, 3840, 1200)),
        ((192, 1080, 3648, 2160), (0, 1200, 3840, 2400)),
    )


def test_display_fit_stretch_uses_the_complete_source_and_target() -> None:
    # Stretch for packed SBS is per-eye to avoid cross-eye filtering
    assert presentation_blit_regions(
        (3840, 2160), (3840, 2400), "stretch", "Half-SBS"
    ) == (
        ((0, 0, 1920, 2160), (0, 0, 1920, 2400)),
        ((1920, 0, 3840, 2160), (1920, 0, 3840, 2400)),
    )


@pytest.mark.parametrize(
    "display_mode",
    ["Depth Map", "Anaglyph", "Interleaved", "Mono", "Leia"],
)
def test_single_image_display_modes_fill_same_monitor_target(display_mode: str) -> None:
    assert presentation_blit_regions(
        (1920, 1080), (3840, 2160), "contain", display_mode
    ) == (((0, 0, 1920, 1080), (0, 0, 3840, 2160)),)


def test_display_fit_normalizes_localized_stretch_label() -> None:
    assert presentation_blit_regions(
        (3840, 2160), (3840, 2400), "拉伸铺满", "Half-SBS"
    ) == (
        ((0, 0, 1920, 2160), (0, 0, 1920, 2400)),
        ((1920, 0, 3840, 2160), (1920, 0, 3840, 2400)),
    )


def test_frame_to_rgba_bytes_converts_chw_float() -> None:
    frame = np.zeros((3, 2, 5), dtype=np.float32)
    frame[0] = 1.0
    packed, width, height = frame_to_rgba_bytes(frame)
    image = np.frombuffer(packed, dtype=np.uint8).reshape(height, width, 4)
    assert (width, height) == (5, 2)
    assert image[0, 0].tolist() == [255, 0, 0, 255]


def test_frame_to_rgba_bytes_preserves_hwc_uint8() -> None:
    frame = np.array([[[1, 2, 3, 4]]], dtype=np.uint8)
    packed, width, height = frame_to_rgba_bytes(frame)
    assert (width, height) == (1, 1)
    assert list(packed) == [1, 2, 3, 4]


def test_cuda_packer_does_not_take_a_cpu_frame_down_the_interop_path() -> None:
    assert frame_to_cuda_rgba(np.zeros((2, 2, 3), dtype=np.uint8)) is None


def test_cuda_float_chw_packer_returns_rgba8_without_host_round_trip() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    frame = torch.zeros((1, 3, 4, 6), device="cuda", dtype=torch.float32)
    frame[:, 0] = 1.0
    packed = frame_to_cuda_rgba(frame)
    assert packed is not None
    assert tuple(packed.shape) == (4, 6, 4)
    assert packed.dtype == torch.uint8
    assert packed[0, 0].tolist() == [255, 0, 0, 255]


def test_cuda_uint8_chw_packer_preserves_bytes_without_torch_cat(monkeypatch) -> None:
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm is unavailable")
    from stereo_runtime.triton_runtime import triton_runtime_available
    if not triton_runtime_available(torch.device("cuda")):
        pytest.skip("Triton is unavailable")
    frame = torch.randint(0, 256, (1, 3, 7, 10), device="cuda", dtype=torch.uint8)
    expected = torch.cat((frame[0].permute(1, 2, 0),
                          torch.full((7, 10, 1), 255, device="cuda", dtype=torch.uint8)), dim=-1)
    def reject_cat(*args, **kwargs):
        raise AssertionError("fused byte packing must not use torch.cat")
    monkeypatch.setattr(torch, "cat", reject_cat)

    packed = frame_to_cuda_rgba(frame)

    assert packed is not None
    assert packed.is_contiguous()
    assert torch.equal(packed, expected)


def test_local_viewer_uses_srgb_source_and_preferred_surface_format() -> None:
    selected, is_srgb = choose_srgb_surface_format(
        [
            _Format(_VulkanFormats.VK_FORMAT_B8G8R8A8_SRGB),
            _Format(_VulkanFormats.VK_FORMAT_R8G8B8A8_SRGB),
            _Format(99),
        ],
        _VulkanFormats,
    )
    assert LOCAL_VIEWER_SOURCE_FORMAT == "VK_FORMAT_R8G8B8A8_SRGB"
    assert selected.format == _VulkanFormats.VK_FORMAT_R8G8B8A8_SRGB
    assert is_srgb


def test_fullscreen_and_debug_preview_reset_independent_window_hints() -> None:
    glfw = _WindowHintGlfw()

    configure_glfw_window_hints(glfw, fullscreen=True)
    # The hidden start exists only for the Windows taskbar-button trick;
    # other platforms create fullscreen windows visible.
    expected_visible = glfw.FALSE if sys.platform == "win32" else glfw.TRUE
    assert glfw.hints[glfw.VISIBLE] == expected_visible
    assert glfw.hints[glfw.DECORATED] == glfw.TRUE
    if sys.platform == "win32":
        assert glfw.hints[glfw.FLOATING] == glfw.TRUE

    configure_glfw_window_hints(glfw, fullscreen=False)

    assert glfw.reset_count == 2
    assert glfw.hints[glfw.VISIBLE] == glfw.TRUE
    assert glfw.hints[glfw.DECORATED] == glfw.TRUE
    assert glfw.hints[glfw.FLOATING] == glfw.FALSE
    expected_focus = glfw.FALSE if sys.platform == "darwin" else glfw.TRUE
    assert glfw.hints[glfw.FOCUS_ON_SHOW] == expected_focus


def test_capture_protected_viewer_starts_hidden_until_first_present(monkeypatch) -> None:
    if sys.platform != "win32":
        pytest.skip("capture-protected startup uses Win32 window affinity")
    calls = []
    cursor_calls = []
    glfw = SimpleNamespace(show_window=lambda window: calls.append(window))
    monkeypatch.setattr(
        local_viewer_module,
        "set_window_mouse_passthrough",
        lambda *args, **kwargs: cursor_calls.append((args, kwargs)),
    )
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            on_capture_window_exclusion=lambda _hwnd, _include: True,
            cursor_passthrough=True,
            hide_cursor_overlay=True,
        )
    )
    viewer.glfw = glfw
    viewer.window = object()
    viewer._exclusive_fullscreen = False
    viewer._capture_window_registration_pending = True
    viewer._cursor_texture_overlay = SimpleNamespace(available=True)

    viewer.show_capture_window_after_first_present()
    viewer.show_capture_window_after_first_present()

    assert len(calls) == 1
    assert viewer._capture_window_registration_pending is False
    assert cursor_calls == [
        ((viewer.window, True), {"hide_cursor_overlay": True})
    ]


def test_capture_protected_output_keeps_system_cursor_when_overlay_is_unavailable(
    monkeypatch,
) -> None:
    if sys.platform != "win32":
        pytest.skip("capture-protected startup uses Win32 window affinity")
    cursor_calls = []
    monkeypatch.setattr(
        local_viewer_module,
        "set_window_mouse_passthrough",
        lambda *args, **kwargs: cursor_calls.append((args, kwargs)),
    )
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            on_capture_window_exclusion=lambda _hwnd, _include: True,
            cursor_passthrough=True,
            hide_cursor_overlay=True,
        )
    )
    viewer.glfw = SimpleNamespace(show_window=lambda _window: None)
    viewer.window = object()
    viewer._exclusive_fullscreen = False
    viewer._capture_window_registration_pending = True

    viewer.show_capture_window_after_first_present()

    assert cursor_calls == [
        ((viewer.window, True), {"hide_cursor_overlay": False})
    ]


def test_vulkan_overlays_are_initialized_uniformly_for_all_gpu_vendors() -> None:
    calls = []
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer._init_fps_overlay = lambda: calls.append("fps")
    viewer._init_cursor_texture_overlay = lambda: calls.append("cursor")
    viewer._init_media_overlays = lambda: calls.append("media")

    viewer._init_vulkan_overlays()

    assert calls == ["fps", "cursor", "media"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Local Viewer cursor policy")
@pytest.mark.parametrize("capture_mode", ["Window", "File", "Video"])
def test_cursor_texture_overlay_is_not_created_for_standard_capture_modes(
    monkeypatch, capture_mode
) -> None:
    created = []

    class Overlay:
        available = True

        def __init__(self, _viewer):
            created.append(True)

    monkeypatch.setattr(local_viewer_module, "VulkanFpsOverlay", Overlay)
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            display_mode="Half-SBS",
            capture_mode=capture_mode,
            cursor_passthrough=True,
            hide_cursor_overlay=True,
            cursor_overlay_uses_source_uv=True,
        )
    )

    viewer._init_cursor_texture_overlay()

    assert created == []
    assert viewer._cursor_texture_overlay is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Local Viewer cursor policy")
def test_cursor_texture_overlay_is_created_for_same_monitor_capture(monkeypatch) -> None:
    created = []

    class Overlay:
        available = True

        def __init__(self, _viewer):
            created.append(True)

    monkeypatch.setattr(local_viewer_module, "VulkanFpsOverlay", Overlay)
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            capture_mode="Monitor",
            cursor_passthrough=True,
            hide_cursor_overlay=True,
            cursor_overlay_uses_source_uv=True,
        )
    )

    viewer._init_cursor_texture_overlay()

    assert created == [True]
    assert viewer._cursor_texture_overlay is not None


def test_cursor_texture_overlay_uploads_snapshot_and_maps_both_eyes(monkeypatch) -> None:
    # Same-monitor source-UV mode keeps native cursor mapping active on Darwin.
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            display_mode="Half-SBS",
            capture_mode="Monitor",
            cursor_overlay_uses_source_uv=True,
        )
    )
    uploaded = []
    viewer._win32_hwnd = 123
    viewer.window = object()
    viewer.glfw = SimpleNamespace(get_win32_window=lambda _window: 456)
    if sys.platform == "darwin":
        # The darwin path resolves the overlay owner via _cocoa_window_object
        # (an NSWindow object); stub it so the forwarding assertion below is
        # identical on every platform.
        viewer._cocoa_window_object = lambda: 123
    viewer._cursor_texture_overlay = SimpleNamespace(
        available=True,
        set_rgba=lambda rgba, size: uploaded.append((rgba, size)),
    )
    snapshot = SimpleNamespace(
        rgba=b"rgba",
        width=24,
        height=48,
        hotspot_x=2,
        hotspot_y=3,
    )
    mapped = []
    monkeypatch.setattr(
        local_viewer_module,
        "cursor_snapshot_key",
        lambda _mode: (11, "half-sbs"),
    )
    monkeypatch.setattr(
        local_viewer_module,
        "capture_cursor_snapshot",
        lambda _mode: snapshot,
    )
    monkeypatch.setattr(
        local_viewer_module,
        "cursor_screen_position",
        lambda: (20, 30),
    )
    monkeypatch.setattr(
        local_viewer_module,
        "cursor_overlay_rects",
        lambda owner, rects, snap, position, display_mode, source_cursor_coordinates: mapped.append(
            (owner, rects, snap, position, display_mode, source_cursor_coordinates)
        )
        or ((1, 2, 24, 48), (100, 2, 24, 48)),
    )

    rects = viewer._update_cursor_texture_overlay(
        ((0, 0, 100, 200), (200, 0, 300, 200))
    )

    assert rects == ((1, 2, 24, 48), (100, 2, 24, 48))
    assert len(rects) == 2
    assert uploaded == [(b"rgba", (24, 48))]
    assert mapped == [
        (
            123,
            ((0, 0, 100, 200), (200, 0, 300, 200)),
            snapshot,
            (20, 30),
            "Half-SBS",
            True,
        )
    ]

    viewer._update_cursor_texture_overlay(
        ((0, 0, 100, 200), (200, 0, 300, 200))
    )
    assert uploaded == [(b"rgba", (24, 48))]


def test_cursor_overlay_failure_restores_system_cursor(monkeypatch) -> None:
    calls = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            capture_mode="Monitor",
            cursor_passthrough=True,
            hide_cursor_overlay=True,
            cursor_overlay_uses_source_uv=True,
        )
    )
    viewer.window = object()
    viewer._cursor_texture_overlay = SimpleNamespace(available=False)
    monkeypatch.setattr(
        local_viewer_module,
        "set_window_mouse_passthrough",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    assert viewer._update_cursor_texture_overlay(()) == ()

    assert calls == [
        ((viewer.window, True), {"hide_cursor_overlay": False})
    ]


def test_capture_protected_output_does_not_reshow_before_first_present() -> None:
    if sys.platform != "win32":
        pytest.skip("capture-protected startup uses Win32 window affinity")
    calls = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(on_capture_window_exclusion=lambda _hwnd, _include: True)
    )
    viewer._exclusive_fullscreen = True
    viewer._win32_hwnd = 4242
    viewer._capture_window_registration_pending = True
    viewer._win32_user32 = SimpleNamespace(
        IsWindowVisible=lambda hwnd: calls.append(("visible", hwnd)) or False,
        IsIconic=lambda hwnd: calls.append(("iconic", hwnd)) or False,
        GetWindowLongW=lambda hwnd, index: 0,
        ShowWindowAsync=lambda hwnd, n: calls.append(("show", hwnd)) or 1,
        SetWindowPos=lambda *args: calls.append(("setpos", args)) or 1,
    )

    viewer._keep_fullscreen_visible()

    assert calls == []


def test_capture_protected_output_reshows_after_first_present() -> None:
    if sys.platform != "win32":
        pytest.skip("capture-protected startup uses Win32 window affinity")
    calls = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(on_capture_window_exclusion=lambda _hwnd, _include: True)
    )
    viewer._exclusive_fullscreen = True
    viewer._win32_hwnd = 4242
    viewer._capture_window_registration_pending = False
    viewer._last_visibility_enforce = 0.0
    viewer._win32_user32 = SimpleNamespace(
        IsWindowVisible=lambda hwnd: calls.append(("visible", hwnd)) or False,
        IsIconic=lambda hwnd: calls.append(("iconic", hwnd)) or False,
        GetWindowLongW=lambda hwnd, index: 0x00000008,
        ShowWindowAsync=lambda hwnd, n: calls.append(("show", hwnd)) or 1,
        SetWindowPos=lambda *args: calls.append(("setpos", args)) or 1,
    )

    viewer._keep_fullscreen_visible()

    assert ("visible", 4242) in calls
    assert ("show", 4242) in calls


def test_capture_exclusion_can_hide_windowed_viewer_at_creation() -> None:
    if sys.platform != "win32":
        pytest.skip("capture-protected startup uses Win32 window hints")
    glfw = _WindowHintGlfw()

    configure_glfw_window_hints(glfw, fullscreen=False, initially_hidden=True)

    assert glfw.hints[glfw.VISIBLE] == glfw.FALSE


def test_taskbar_window_style_can_show_or_hide_the_vulkan_viewer() -> None:
    base_style = 0x00000008 | 0x08000000

    hidden_style = configure_taskbar_window_style(
        base_style, show_taskbar_button=False
    )
    assert hidden_style & 0x00000080
    assert not hidden_style & 0x00040000

    visible_style = configure_taskbar_window_style(
        base_style, show_taskbar_button=True
    )
    assert not visible_style & 0x00000080
    assert visible_style & 0x00040000


def test_lsfg_taskbar_window_uses_desktop2stereo_icon(monkeypatch) -> None:
    monkeypatch.setattr(
        local_viewer_module,
        "load_glfw_window_icons",
        lambda: ("icon16", "icon32"),
    )
    calls = []

    class FakeGlfw:
        @staticmethod
        def set_window_icon(window, count, icons):
            calls.append((window, count, icons))

    assert configure_glfw_taskbar_icon(
        FakeGlfw(),
        "viewer-window",
        show_taskbar_button=True,
    )
    assert calls == [("viewer-window", 2, ("icon16", "icon32"))]


def test_hidden_taskbar_window_does_not_apply_an_icon(monkeypatch) -> None:
    monkeypatch.setattr(
        local_viewer_module,
        "load_glfw_window_icons",
        lambda: (_ for _ in ()).throw(AssertionError("should not load icon")),
    )

    assert not configure_glfw_taskbar_icon(
        object(),
        "viewer-window",
        show_taskbar_button=False,
    )


def test_local_viewer_reports_unorm_surface_fallback() -> None:
    selected, is_srgb = choose_srgb_surface_format([_Format(99)], _VulkanFormats)
    assert selected.format == 99
    assert not is_srgb


def test_present_mode_avoids_mailbox_for_win32_full_screen_exclusive() -> None:
    modes = {
        _VulkanPresentModes.VK_PRESENT_MODE_FIFO_KHR,
        _VulkanPresentModes.VK_PRESENT_MODE_MAILBOX_KHR,
        _VulkanPresentModes.VK_PRESENT_MODE_IMMEDIATE_KHR,
        _VulkanPresentModes.VK_PRESENT_MODE_FIFO_LATEST_READY_KHR,
    }
    assert choose_present_mode(
        modes,
        _VulkanPresentModes,
        vsync=False,
        full_screen_exclusive=True,
    ) == _VulkanPresentModes.VK_PRESENT_MODE_IMMEDIATE_KHR
    assert choose_present_mode(
        modes,
        _VulkanPresentModes,
        vsync=False,
        full_screen_exclusive=False,
    ) == _VulkanPresentModes.VK_PRESENT_MODE_MAILBOX_KHR
    assert choose_present_mode(
        {
            _VulkanPresentModes.VK_PRESENT_MODE_FIFO_KHR,
            _VulkanPresentModes.VK_PRESENT_MODE_IMMEDIATE_KHR,
        },
        _VulkanPresentModes,
        vsync=False,
        full_screen_exclusive=False,
    ) == _VulkanPresentModes.VK_PRESENT_MODE_IMMEDIATE_KHR
    assert choose_present_mode(
        modes,
        _VulkanPresentModes,
        vsync=True,
        full_screen_exclusive=True,
    ) == _VulkanPresentModes.VK_PRESENT_MODE_FIFO_LATEST_READY_KHR
    assert choose_present_mode(
        {_VulkanPresentModes.VK_PRESENT_MODE_FIFO_KHR},
        _VulkanPresentModes,
        vsync=True,
        full_screen_exclusive=False,
    ) == _VulkanPresentModes.VK_PRESENT_MODE_FIFO_KHR


def test_realtime_media_wait_drains_pending_frames_in_order() -> None:
    runtime_q = queue.Queue(maxsize=3)
    runtime_q.put(("old", 1.0))
    runtime_q.put(("newer", 2.0))

    items = _drain_pending_media_items(runtime_q)

    assert items == (("old", 1.0), ("newer", 2.0))
    assert runtime_q.empty()


def test_ordered_media_queue_is_left_untouched_while_waiting() -> None:
    runtime_q = queue.Queue(maxsize=1)
    runtime_q._d2s_ordered = True
    runtime_q.put(("fifo-frame", 1.0))
    items = _drain_pending_media_items(runtime_q)

    assert items == ()
    assert runtime_q.get_nowait() == ("fifo-frame", 1.0)


def test_media_presentation_deadline_uses_matching_clock_generation() -> None:
    metadata = {
        "media_generation": 7,
        "source_pts": 15.5,
    }
    clock = {
        "generation": 7,
        "anchor_at": 100.0,
        "anchor_pts": 15.0,
    }

    assert _resolve_media_presentation_deadline(metadata, clock) == 100.5
    assert metadata["media_presentation_deadline"] == 100.5


def test_direct_display_checks_instance_and_win32_device_scopes() -> None:
    instance_extensions = {"VK_KHR_display", "VK_EXT_direct_mode_display"}
    assert direct_display_capability(
        instance_extensions,
        {"VK_NV_acquire_winrt_display"},
        platform="win32",
    ) == (True, ())
    supported, missing = direct_display_capability(
        {"VK_KHR_surface"},
        set(),
        platform="win32",
    )
    assert not supported
    assert missing == (
        "VK_KHR_display",
        "VK_EXT_direct_mode_display",
        "VK_NV_acquire_winrt_display",
    )
    assert direct_display_capability(
        instance_extensions,
        set(),
        platform="linux",
    ) == (True, ())


def test_win32_full_screen_exclusive_requires_both_extension_scopes() -> None:
    assert full_screen_exclusive_capability(
        {"VK_KHR_get_surface_capabilities2"},
        {"VK_EXT_full_screen_exclusive"},
        platform="win32",
    ) == (True, ())
    assert full_screen_exclusive_capability(
        set(),
        {"VK_EXT_full_screen_exclusive"},
        platform="win32",
    ) == (False, ("VK_KHR_get_surface_capabilities2",))
    assert full_screen_exclusive_capability(
        {"VK_KHR_get_surface_capabilities2"},
        {"VK_EXT_full_screen_exclusive"},
        platform="linux",
    ) == (False, ("Windows",))


def test_full_screen_exclusive_loss_recreates_swapchain() -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig(vsync=False))
    viewer.vk = SimpleNamespace(
        VK_ERROR_OUT_OF_DATE_KHR=-1000001004,
        VK_SUBOPTIMAL_KHR=1000001003,
        VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT=-1000255000,
    )

    assert viewer.is_swapchain_recreate_result(-1000255000)


def test_alt_enter_toggles_exclusive_fullscreen_once_per_press() -> None:
    assert is_exclusive_fullscreen_toggle(257, 1, 4, _GlfwKeys)
    assert not is_exclusive_fullscreen_toggle(257, 0, 4, _GlfwKeys)
    assert not is_exclusive_fullscreen_toggle(257, 1, 0, _GlfwKeys)


def test_persistent_fullscreen_restores_hidden_minimized_or_non_topmost_window() -> None:
    assert should_restore_persistent_fullscreen(True, False, False, True)
    assert should_restore_persistent_fullscreen(True, True, True, True)
    assert should_restore_persistent_fullscreen(True, True, False, False)
    assert not should_restore_persistent_fullscreen(True, True, False, True)
    assert not should_restore_persistent_fullscreen(False, False, True, False)


def test_present_fps_is_emitted_only_after_five_seconds() -> None:
    assert present_fps_if_due(299, 4.99) is None
    assert present_fps_if_due(300, 5.0) == 60.0


def test_present_fps_feedback_does_not_depend_on_log_visibility(monkeypatch) -> None:
    samples = []
    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            show_fps=False,
            on_sbs_fps=lambda fps, frames: samples.append((fps, frames)) or 65,
        )
    )
    viewer._fps_started = 0.0
    viewer._fps_frames = 299
    viewer._present_window_start = 0.0
    for _ in range(12):
        viewer.record_present(reused=False)
    for _ in range(48):
        viewer.record_present(reused=True)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: 1.0)

    assert present_fps_if_due(viewer._fps_frames + 1, 5.0) == 60.0
    assert viewer._report_present_fps(60.0, 300) == 65
    assert samples == [(12.0, 12)]


def test_local_viewer_reports_queue_and_present_breakdown(monkeypatch) -> None:
    shutdown = threading.Event()
    runtime_q = queue.Queue()
    runtime_q.put((SimpleNamespace(sbs=object()), 0.0))
    runtime_q.put((SimpleNamespace(sbs=object()), 0.0))
    counts = []
    timings = []

    class FakeViewer:
        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, _frame):
            shutdown.set()

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    run_vulkan_local_viewer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(
            on_breakdown_inc=lambda name, amount: counts.append((name, amount)),
            on_breakdown_add_time=lambda name, seconds: timings.append((name, seconds)),
        ),
    )

    assert counts.count(("viewer_get", 1)) == 2
    assert ("viewer_drop", 1) in counts
    assert ("local_presented_frame", 1) in counts
    assert timings[0][0] == "local_present"
    assert timings[0][1] >= 0.0


def test_local_viewer_counts_successful_depth_presentations_and_intervals(monkeypatch) -> None:
    shutdown = threading.Event()
    runtime_q = queue.Queue()
    runtime_q._d2s_ordered = True
    for depth_complete in (True, False, True):
        runtime_q.put(
            (SimpleNamespace(sbs=object(), depth_complete=depth_complete), 0.0)
        )
    counts = []
    timings = []

    class FakeViewer:
        calls = 0

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, _frame):
            self.calls += 1
            if self.calls == 2:
                shutdown.set()
            return True

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    run_vulkan_local_viewer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(
            capture_mode="Video",
            on_breakdown_inc=lambda name, amount: counts.append((name, amount)),
            on_breakdown_add_time=lambda name, seconds: timings.append((name, seconds)),
        ),
    )

    assert counts.count(("media_depth_incomplete_drop", 1)) == 1
    assert counts.count(("local_presented_frame", 1)) == 2
    assert counts.count(("local_depth_presented_frame", 1)) == 2
    assert [name for name, _ in timings].count("local_present_interval") == 1


def test_media_depth_gate_only_drops_explicit_incomplete_video_frames() -> None:
    incomplete = SimpleNamespace(depth_complete=False)
    complete = SimpleNamespace(depth_complete=True)
    missing = SimpleNamespace(sbs=object())

    assert not media_frame_depth_ready_for_presentation(incomplete, "Video")
    assert media_frame_depth_ready_for_presentation(complete, "Video")
    assert media_frame_depth_ready_for_presentation(missing, "Video")
    assert media_frame_depth_ready_for_presentation(incomplete, "Monitor")
    assert not media_frame_depth_ready_for_presentation(
        SimpleNamespace(debug_info={"depth_complete": 0}), "File"
    )


def test_local_viewer_drops_incomplete_depth_without_rebasing_media_clock(monkeypatch) -> None:
    clock = [100.0]
    presents = []
    shutdown = threading.Event()
    runtime_q = queue.Queue()
    runtime_q._d2s_ordered = True
    for name, complete, index, deadline in (
        ("first", True, 0, 100.0),
        ("incomplete", False, 1, 100.0166667),
        ("third", True, 2, 100.05),
    ):
        runtime_q.put((SimpleNamespace(
            sbs=name,
            depth_complete=complete,
            debug_info={
                "media_generation": 1,
                "source_frame_index": index,
                "source_pts": index / 60.0,
                "media_presentation_deadline": deadline,
            },
        ), 100.0))

    class FakeViewer:
        _output_refresh_hz = 60.0

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, image):
            presents.append((image, clock[0]))
            if image == "third":
                shutdown.set()
            return True

        def _present_cached(self):
            return True

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module, "time", SimpleNamespace(
        perf_counter=lambda: clock[0],
        sleep=lambda duration: clock.__setitem__(0, clock[0] + duration),
    ))
    original_wait = shutdown.wait
    shutdown.wait = lambda seconds: clock.__setitem__(0, clock[0] + seconds) or shutdown.is_set()
    try:
        run_vulkan_local_viewer(
            runtime_q=runtime_q,
            shutdown_event=shutdown,
            config=VulkanLocalViewerConfig(
                capture_mode="Video",
                window_preview=False,
            ),
        )
    finally:
        shutdown.wait = original_wait

    assert [name for name, _at in presents] == ["first", "third"]
    assert presents[1][1] == pytest.approx(100.05 - 0.5 / 60.0, abs=0.003)


@pytest.mark.parametrize("vsync", [True, False])
@pytest.mark.parametrize("packer", [True, False])
def test_local_viewer_reuse_does_not_add_capture_queue_wait(monkeypatch, vsync, packer) -> None:
    monkeypatch.setenv("D2S_PRESENT_ASAP", "0")
    shutdown = threading.Event()
    frame = object()
    timeouts = []
    waits = []
    clock = [1.0]

    class FrameQueue:
        _d2s_packer = SimpleNamespace(stop=lambda: None) if packer else None

        def get(self, *, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                return SimpleNamespace(sbs=frame), 1.0
            if timeout > 0.0:
                clock[0] += timeout
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class FakeViewer:
        calls = 0

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, value):
            assert value is frame
            self.calls += 1
            clock[0] += .003
            if self.calls == 2:
                shutdown.set()
            return True

        def close(self):
            pass

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds
        return False

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(shutdown, "wait", wait)
    run_vulkan_local_viewer(runtime_q=FrameQueue(), shutdown_event=shutdown,
                            config=VulkanLocalViewerConfig(vsync=vsync))

    handoff_timeout = 1.0 / 60 if vsync else .002 if packer else 0.0
    assert timeouts == pytest.approx([.05, handoff_timeout])
    if vsync:
        assert waits == []
    else:
        grace = .002 if packer else 0.0
        assert waits == pytest.approx([1 / 60 - .003 - grace])


@pytest.mark.parametrize("vsync", [True, False])
@pytest.mark.parametrize("refresh_hz", [60.0, 144.0])
def test_present_asap_skips_fresh_frame_sleep_but_paces_vsync_reuse(
    monkeypatch,
    vsync,
    refresh_hz,
):
    shutdown = threading.Event()
    timeouts = []
    sleeps = []
    clock = [1.0]

    class FrameQueue:
        _d2s_packer = None

        def get(self, *, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                return SimpleNamespace(sbs=object()), 1.0
            clock[0] += timeout
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class FakeViewer:
        def __init__(self, _config):
            self._output_refresh_hz = refresh_hz
            self.calls = 0

        def initialize(self):
            pass

        def present(self, _frame):
            self.calls += 1
            clock[0] += 0.003
            if self.calls == 2:
                shutdown.set()
            return True

        def close(self):
            pass

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.delenv("D2S_PRESENT_ASAP", raising=False)
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(
        local_viewer_module,
        "time",
        SimpleNamespace(perf_counter=lambda: clock[0], sleep=fake_sleep),
    )

    run_vulkan_local_viewer(
        runtime_q=FrameQueue(),
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(vsync=vsync),
    )

    expected_timeout = 1.25 / refresh_hz if vsync else 1.0 / refresh_hz - 0.003
    assert timeouts == pytest.approx([0.05, expected_timeout])
    if vsync:
        assert len(sleeps) == 1
        assert 0.0 < sleeps[0] < 1.0 / refresh_hz
    else:
        assert sleeps == []


def test_local_viewer_latency_ends_after_successful_present(monkeypatch) -> None:
    shutdown = threading.Event()
    clock = [1.0]
    latency_owner = VulkanLocalViewer(VulkanLocalViewerConfig())

    class FakeViewer:
        record_frame_latency = latency_owner.record_frame_latency

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, _frame):
            clock[0] += .008
            shutdown.set()
            return True

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    runtime_q = queue.Queue()
    runtime_q.put(
        (SimpleNamespace(sbs=object(), debug_info={"viewer_ready_at": .998}), .990)
    )
    run_vulkan_local_viewer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(),
    )

    assert latency_owner._latency_history == pytest.approx([18.0])
    stage = latency_owner._latency_stage_history[-1]
    assert stage["viewer_queue_ms"] == pytest.approx(2.0)
    assert stage["present_call_ms"] == pytest.approx(8.0)


def test_present_deadline_calibration_is_bounded_and_keeps_one_ms_margin() -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    interval = 1.0 / 60.0
    ready_phase = .006
    viewer._present_ready_phases = [ready_phase] * 120
    viewer._present_queue_wait_ms = [2.1] * 120
    deadline = 20 * interval

    adjusted = viewer.calibrate_present_deadline(deadline)

    assert adjusted - deadline == pytest.approx(.0001)
    phase_error_before = ready_phase + .001
    phase_error_after = abs(
        (ready_phase + .001 - adjusted % interval + interval / 2) % interval
        - interval / 2
    )
    assert phase_error_after < phase_error_before


def test_present_deadline_calibration_tracks_slow_ready_phase_tail() -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    interval = 1.0 / 60.0
    viewer._present_ready_phases = [0.006] * 118 + [0.010] * 2
    viewer._present_queue_wait_ms = [3.0] * 120

    viewer.calibrate_present_deadline(20 * interval)

    assert viewer._present_phase_target_ms > 10.0


def test_present_deadline_calibration_uses_output_refresh_rate() -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    interval = 1.0 / 120.0
    viewer._present_ready_phases = [0.004] * 120
    viewer._present_queue_wait_ms = [2.1] * 120
    deadline = 20 * interval

    adjusted = viewer.calibrate_present_deadline(deadline, 120.0)

    assert abs(adjusted - deadline) == pytest.approx(.0001)


def test_local_viewer_pacing_does_not_accumulate_timer_oversleep(monkeypatch) -> None:
    monkeypatch.setenv("D2S_PRESENT_ASAP", "0")
    shutdown = threading.Event()
    clock = [1.0]
    starts = []
    frame = object()

    class FrameQueue:
        def get(self, *, timeout):
            if not starts:
                return SimpleNamespace(sbs=frame), 1.0
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class FakeViewer:
        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, value):
            starts.append(clock[0])
            clock[0] += .003
            if len(starts) == 121:
                shutdown.set()
            return True

        def close(self):
            pass

    def wait(seconds):
        clock[0] += seconds + .001  # A real macOS timer can wake late.
        return False

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(shutdown, "wait", wait)
    run_vulkan_local_viewer(runtime_q=FrameQueue(), shutdown_event=shutdown,
                            config=VulkanLocalViewerConfig(vsync=False))

    assert starts[-1] - starts[0] == pytest.approx(2.0, abs=.002)


def test_local_viewer_skips_missed_deadlines_after_a_stall(monkeypatch) -> None:
    monkeypatch.setenv("D2S_PRESENT_ASAP", "0")
    shutdown = threading.Event()
    clock = [1.0]
    starts = []
    ends = []
    runtime_q = queue.Queue()
    runtime_q.put((SimpleNamespace(sbs=object()), 1.0))

    class FakeViewer:
        def __init__(self, _config): pass
        def initialize(self): pass
        def present(self, _frame):
            starts.append(clock[0])
            clock[0] += .040 if len(starts) == 2 else .003
            ends.append(clock[0])
            if len(starts) == 4:
                shutdown.set()
            return True
        def close(self): pass

    def wait(seconds):
        clock[0] += seconds
        return False

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(shutdown, "wait", wait)
    run_vulkan_local_viewer(runtime_q=runtime_q, shutdown_event=shutdown,
                            config=VulkanLocalViewerConfig(vsync=False))
    assert starts[2] - ends[1] >= .005
    assert starts[3] - starts[2] == pytest.approx(1 / 60)


def test_local_viewer_passes_direct_source_without_host_payload(monkeypatch) -> None:
    from utils.queue_utils import _release_item

    releases = []

    class FakeSource:
        size = (4, 2)
        format = None

        def __init__(self):
            self.calls = []

        def present(self, pixels, *, direct=False):
            self.calls.append((pixels, direct))
            return True

        def _release_direct(self):
            releases.append(self)

    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.window = object()
    viewer.source_format = None
    viewer._source = FakeSource()
    monkeypatch.setattr(viewer, "poll_events", lambda: None)
    frame = SimpleNamespace(
        viewer_frame_direct=viewer._source,
        viewer_frame_np=(bytearray(32), 4, 2),
    )
    monkeypatch.setattr(local_viewer_module, "frame_to_cuda_rgba", lambda _frame: None)
    monkeypatch.setattr(local_viewer_module, "pack_frame_to_rgba8", lambda _frame: None)
    monkeypatch.setattr(local_viewer_module, "frame_to_rgba_bytes", lambda _frame: (_ for _ in ()).throw(AssertionError("host fallback used")))

    viewer.present(frame)
    # The source may already have been claimed for another frame when the
    # cached result is eventually retired. Retirement cannot cancel that claim.
    _release_item(frame)
    assert viewer._source.calls == [(None, True)]
    assert frame.viewer_frame_direct is None
    assert releases == []


def test_gpu_required_local_viewer_packs_cuda_tensors_without_host_fallback(monkeypatch) -> None:
    packed_cuda = SimpleNamespace(shape=(2, 4, 4))
    calls = []
    source = SimpleNamespace(
        size=(4, 2),
        format=None,
        present=lambda pixels, **kwargs: calls.append((pixels, kwargs)) or True,
    )
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.window = object()
    viewer.source_format = None
    viewer._source = source
    monkeypatch.setenv("D2S_GPU_IMAGE_PIPELINE_REQUIRED", "1")
    monkeypatch.setattr(viewer, "poll_events", lambda: None)
    monkeypatch.setattr(
        local_viewer_module,
        "frame_to_cuda_rgba",
        lambda _frame: packed_cuda,
    )
    monkeypatch.setattr(
        local_viewer_module,
        "pack_frame_to_rgba8",
        lambda _frame: (_ for _ in ()).throw(AssertionError("GPU frame read back")),
    )
    monkeypatch.setattr(
        local_viewer_module,
        "frame_to_rgba_bytes",
        lambda _frame: (_ for _ in ()).throw(AssertionError("GPU frame read back")),
    )

    assert viewer.present(SimpleNamespace(is_cuda=True)) is True
    assert calls == [(packed_cuda, {"direct": False})]


def test_media_host_frame_satisfies_gpu_present_contract() -> None:
    frame = SimpleNamespace(viewer_frame_np=(bytearray(32), 4, 2))
    assert _has_gpu_present_source(
        frame, VulkanLocalViewerConfig(capture_mode="Video")
    )
    assert not _has_gpu_present_source(
        frame, VulkanLocalViewerConfig(capture_mode="Monitor")
    )


def test_cached_present_reuses_vulkan_image_without_pixel_conversion(monkeypatch) -> None:
    calls = []
    source = SimpleNamespace(present=lambda frame, **kwargs: calls.append((frame, kwargs)) or True)
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer._source = viewer._last_present_source = source
    monkeypatch.setattr(viewer, "poll_events", lambda: None)
    monkeypatch.setattr(local_viewer_module, "frame_to_cuda_rgba",
                        lambda _frame: (_ for _ in ()).throw(AssertionError("repacked cached frame")))

    assert viewer._present_cached() is True
    assert calls == [(None, {"reuse": True})]

    viewer._source = None
    assert viewer._present_cached() is False
    assert len(calls) == 1


@pytest.mark.parametrize("throws", [False, True])
def test_gpu_fence_timeout_does_not_reuse_pending_commands(monkeypatch, throws) -> None:
    waits = []
    class VkTimeout(Exception): pass

    def wait(*args):
        waits.append(args[-1])
        if throws:
            raise VkTimeout
        return 2

    vk = SimpleNamespace(
        VK_SUCCESS=0, VK_TIMEOUT=2, VkTimeout=VkTimeout, vkWaitForFences=wait,
    )
    source = local_viewer_module._TransferSource.__new__(local_viewer_module._TransferSource)
    source.owner = SimpleNamespace(
        vk=vk,
        device=object(),
        fence=object(),
        config=SimpleNamespace(vsync=False),
    )
    monkeypatch.setattr(local_viewer_module.sys, "platform", "darwin")

    assert source.present(None, reuse=True) is False
    assert waits == [2_000_000]


@pytest.mark.parametrize("result", [1, 2])
def test_image_acquire_timeout_does_not_reset_submission_fence(monkeypatch, result) -> None:
    waits = []
    vk = SimpleNamespace(
        VK_SUCCESS=0, VK_NOT_READY=1, VK_TIMEOUT=2,
        vkWaitForFences=lambda *a: None,
        ffi=SimpleNamespace(new=lambda _: [None], NULL=None),
    )

    def acquire(*args):
        waits.append(args[2])
        return result

    source = local_viewer_module._TransferSource.__new__(local_viewer_module._TransferSource)
    source.owner = SimpleNamespace(
        vk=vk, device=object(), fence=object(), _source=None, _direct_sources=[],
        _device_function=lambda *a: acquire, swapchain=object(), image_available=object(),
        config=SimpleNamespace(vsync=False),
    )
    monkeypatch.setattr(local_viewer_module.sys, "platform", "darwin")

    assert source.present(None, reuse=True) is False
    assert waits == [2_000_000]


def test_failed_direct_present_releases_lease_only_once(monkeypatch) -> None:
    from utils.queue_utils import _release_item

    releases = []
    source = SimpleNamespace(size=(4, 2), format=None,
                             present=lambda *a, **kw: False,
                             _release_direct=lambda: releases.append(1))
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.window = object()
    viewer._source = source
    monkeypatch.setattr(viewer, "poll_events", lambda: None)
    frame = SimpleNamespace(viewer_frame_direct=source)

    assert viewer.present(frame) is False
    _release_item(frame)
    assert frame.viewer_frame_direct is None
    assert releases == [1]


def test_failed_frame_is_retired_by_viewer_loop(monkeypatch) -> None:
    shutdown = threading.Event()
    releases = []
    runtime_q = queue.Queue()
    frame = SimpleNamespace(sbs=object(), native_resource=SimpleNamespace(
        release=lambda: releases.append(1)))
    runtime_q.put((frame, 0.0))

    class FakeViewer:
        def __init__(self, _config): pass
        def initialize(self): pass
        def present(self, _frame):
            shutdown.set()
            return False
        def close(self): pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    run_vulkan_local_viewer(runtime_q=runtime_q, shutdown_event=shutdown,
                            config=VulkanLocalViewerConfig())
    assert releases == [1]


def test_queued_direct_frame_from_retired_ring_is_dropped(monkeypatch) -> None:
    releases = []
    retired = SimpleNamespace(_release_direct=lambda: releases.append(1))
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.window = object()
    monkeypatch.setattr(viewer, "poll_events", lambda: None)
    monkeypatch.setattr(local_viewer_module, "frame_to_cuda_rgba",
                        lambda _: (_ for _ in ()).throw(AssertionError("retired payload converted")))

    assert viewer.present(SimpleNamespace(viewer_frame_direct=retired)) is False
    assert releases == [1]


def test_window_preview_duplicates_output_without_replacing_fullscreen(monkeypatch) -> None:
    shutdown = threading.Event()
    runtime_q = queue.Queue()
    frame = object()
    depth_frame = object()
    runtime_q.put((SimpleNamespace(sbs=frame), 0.0))
    created = []

    class FakeViewer:
        def __init__(self, config):
            self.config = config
            self.frames = []
            created.append(self)

        def initialize(self):
            pass

        def present(self, value):
            self.frames.append(value)
            if len(created) == 2 and all(item.frames for item in created):
                shutdown.set()

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module, "depth_preview_frame", lambda _result: depth_frame)
    run_vulkan_local_viewer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(
            monitor_index=3,
            fullscreen=True,
            window_preview=True,
            preview_monitor_index=1,
            hide_cursor_overlay=True,
        ),
    )

    assert len(created) == 2
    output, preview = created
    assert output.config.fullscreen is True
    assert output.config.monitor_index == 3
    assert preview.config.fullscreen is False
    assert preview.config.monitor_index == 1
    assert preview.config.exclude_from_capture is False
    assert output.config.hide_cursor_overlay is True
    assert preview.config.hide_cursor_overlay is False
    assert output.frames == [frame]
    assert preview.frames == [depth_frame]


def test_depth_preview_uses_one_matched_depth_map_size_not_sbs() -> None:
    torch = __import__("torch")
    depth = torch.tensor([[[[0.0, 1.0], [0.25, 0.75]]]])
    result = SimpleNamespace(
        depth=depth,
        sbs=torch.ones(1, 3, 4, 8),
        output_eye_size=(4, 4),
        debug_info={"depth_strength": 0.25},
    )

    preview = depth_preview_frame(result)

    assert tuple(preview.shape) == (1, 3, 4, 4)
    assert preview[0, :, 0, 0].tolist() == [0.0, 0.0, 1.0]
    assert preview[0, :, 0, -1].tolist() == [1.0, 0.0, 0.0]
    assert float(preview.min()) == 0.0
    assert float(preview.max()) == 1.0


def test_depth_preview_applies_result_display_gamma() -> None:
    torch = __import__("torch")
    depth = torch.tensor([[[[0.0, 0.25, 1.0]]]])
    result = SimpleNamespace(
        depth=depth,
        output_eye_size=(3, 1),
        debug_info={"depth_strength": 0.25},
        display_gamma=0.5,
    )

    preview = depth_preview_frame(result)

    assert preview[0].permute(1, 2, 0).tolist() == [[
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.5],
        [1.0, 0.0, 0.0],
    ]]


def test_depth_preview_maps_hot_reloaded_depth_strength_blue_to_red() -> None:
    torch = __import__("torch")
    depth = torch.tensor([[[[0.0, 0.5, 1.0]]]])

    low = depth_preview_frame(SimpleNamespace(
        depth=depth,
        output_eye_size=(3, 1),
        debug_info={"depth_strength": 0.0},
    ))
    middle = depth_preview_frame(SimpleNamespace(
        depth=depth,
        output_eye_size=(3, 1),
        debug_info={"depth_strength": 0.25},
    ))
    high = depth_preview_frame(SimpleNamespace(
        depth=depth,
        output_eye_size=(3, 1),
        debug_info={"depth_strength": 0.5},
    ))

    assert low[0].permute(1, 2, 0).tolist() == [[[0.0, 0.0, 1.0]] * 3]
    assert middle[0].permute(1, 2, 0).tolist() == [[
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.5],
        [1.0, 0.0, 0.0],
    ]]
    assert high[0].permute(1, 2, 0).tolist() == [[[1.0, 0.0, 0.0]] * 3]
    assert torch.equal(
        depth_to_effective_disparity(depth, 0.25),
        depth,
    )
    assert effective_disparity_to_red_blue_rgb(torch.full_like(depth, 0.5))[0, :, 0, 0].tolist() == [0.5, 0.0, 0.5]


def test_depth_color_map_transitions_from_far_blue_to_near_red() -> None:
    torch = __import__("torch")
    depth = torch.tensor([[[[0.0, 0.25, 0.5, 0.75, 1.0]]]])

    rgb = depth_to_red_blue_rgb(depth)

    assert rgb[0, :, 0].T.tolist() == [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ]


def test_capture_windows_initialize_before_initial_capture_session(monkeypatch) -> None:
    shutdown = threading.Event()
    ready = threading.Event()
    runtime_q = queue.Queue()
    registered = set()
    events = []
    ready_handles = []
    viewers = []

    class FakeViewer:
        def __init__(self, config):
            self.config = config
            self.title = config.title
            self.hwnd = 0x1000 + len(viewers)
            viewers.append(self)

        def initialize(self):
            events.append(("initialize", self.title))
            callback = self.config.on_capture_window_exclusion
            if callback is not None:
                assert callback(self.hwnd, True) is True
                registered.add(self.hwnd)

        def poll_events(self):
            events.append(("poll", self.title))
            shutdown.set()

        def show_capture_window_after_first_present(self):
            events.append(("show", self.title))

        def close(self):
            callback = self.config.on_capture_window_exclusion
            if callback is not None:
                callback(self.hwnd, False)
                registered.discard(self.hwnd)
            events.append(("close", self.title))

    def ready_callback():
        ready_handles.extend(sorted(registered))
        events.append(("ready", tuple(sorted(registered))))
        ready.set()

    def register_window(_hwnd, _included):
        return True

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    thread = threading.Thread(
        target=run_vulkan_local_viewer,
        kwargs={
            "runtime_q": runtime_q,
            "shutdown_event": shutdown,
            "config": VulkanLocalViewerConfig(
                window_preview=True,
                on_capture_window_exclusion=register_window,
                on_capture_windows_initialized=ready_callback,
            ),
        },
        daemon=True,
    )
    thread.start()
    assert ready.wait(2.0)
    shutdown.set()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert ready_handles == [0x1000, 0x1001]
    ready_index = next(index for index, event in enumerate(events) if event[0] == "ready")
    first_poll_index = next(index for index, event in enumerate(events) if event[0] == "poll")
    assert ready_index < first_poll_index


def test_local_viewer_reports_windows_gpu_fields_without_duplicates(capsys) -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig(show_fps=True))
    viewer._exclusive_fullscreen = True
    viewer.sys_load_provider = lambda: {
        "gpu": 42.0,
        "gpu_max": 57.0,
        "gpu_3d": 42.0,
        "gpu_encode": 8.0,
        "gpu_vram_used_mb": 1024.0,
        "gpu_vram_total_mb": 8192.0,
    }
    viewer._report_present_fps(60.0, 300)
    fields = capsys.readouterr().out
    assert fields.count("sys_gpu=42") == 1
    assert "gpu_3d=42" in fields
    assert "gpu_encode=8" in fields
    assert "gpu_vram_used_mb=1024" in fields
    assert "gpu_vram_total_mb=8192" in fields


def test_local_viewer_binds_gpu_sampler_to_initialized_adapter(monkeypatch) -> None:
    import utils.sys_load as sys_load

    shutdown = threading.Event()
    events = []
    sampler = SimpleNamespace(snapshot=lambda: {}, set_adapter_luid=lambda luid: events.append(luid))

    class FakeViewer:
        def __init__(self, config):
            self._adapter_luid = 0

        def initialize(self):
            self._adapter_luid = 0x1234
            events.append("initialize")

        def present(self, frame):
            shutdown.set()
            return True

        def close(self):
            events.append("close")

    monkeypatch.setattr(sys_load, "install_system_load_sampler", lambda **kwargs: sampler)
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    runtime_q = queue.Queue()
    runtime_q.put((SimpleNamespace(sbs=object()), 0.0))
    run_vulkan_local_viewer(runtime_q=runtime_q, shutdown_event=shutdown, config=VulkanLocalViewerConfig())
    assert events == ["initialize", 0x1234, "close"]


@pytest.mark.parametrize(("callback", "returned", "expected", "label"), [
    (1.016, 1.018, 24.0, "sck_callback"),
    (None, 1.018, 22.0, "capture_return"),
    (float("nan"), 1.018, 22.0, "capture_return"),
    (float("inf"), 1.018, 22.0, "capture_return"),
    (1.100, 1.018, 22.0, "capture_return"),
    (0.990, 1.018, 22.0, "capture_return"),
    ("invalid", None, 40.0, "poll"),
    (None, float("nan"), 40.0, "poll"),
    (None, None, 40.0, "poll"),
])
def test_latency_uses_valid_frame_availability_anchor(monkeypatch, callback, returned, expected, label):
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    monkeypatch.delenv("D2S_LATENCY_ANCHOR", raising=False)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: 1.040)
    viewer.record_frame_latency(1.0, stage_timing={
        "sck_callback_time": callback, "capture_poll_returned_at": returned,
        "sck_presentation_time": 1.039,
    })
    assert viewer._latency_history == pytest.approx([expected])
    assert viewer._latency_anchor == label


@pytest.mark.parametrize("option", ["poll", "start", "legacy"])
def test_latency_old_anchor_switch_remains_available(monkeypatch, option):
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    monkeypatch.setenv("D2S_LATENCY_ANCHOR", option)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: 1.040)
    viewer.record_frame_latency(1.0, anchor_time=1.018, stage_timing={"sck_callback_time": 1.016})
    assert viewer._latency_history == pytest.approx([40.0])
    assert viewer._latency_anchor == "poll"


def test_latency_explicit_anchor_and_percentiles_keep_one_clock(monkeypatch, capsys):
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    monkeypatch.delenv("D2S_LATENCY_ANCHOR", raising=False)
    clock = [1.040]
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    viewer.record_frame_latency(1.0, anchor_time=1.018)
    assert viewer._latency_history == pytest.approx([22.0])
    viewer.record_frame_latency(1.0, stage_timing={"capture_poll_returned_at": 1.020})
    clock[0] = 1.044
    viewer.record_frame_latency(1.0, stage_timing={"capture_poll_returned_at": 1.020})
    assert viewer._latency_history == pytest.approx([20.0, 24.0])
    viewer._reuse_ratio = 0.25
    viewer._log_present_metrics(60.0, None)
    line = capsys.readouterr().out
    assert "present_unique_fps=45.00" in line
    assert "present_repeat_fps=15.00" in line
    assert "latency_anchor=capture_return" in line
    assert "avg_latency_ms=22.00" in line
    assert "latency_p50_ms=22.00" in line


@pytest.mark.parametrize("present_success", [True, False])
def test_viewer_loop_samples_only_fresh_successful_frames(monkeypatch, present_success):
    owner = VulkanLocalViewer(VulkanLocalViewerConfig())
    shutdown = threading.Event()
    clock = [1.020]
    returned = [False]

    class Frames:
        def get(self, *, timeout):
            if not returned[0]:
                returned[0] = True
                return SimpleNamespace(sbs=object(), debug_info={
                    "sck_callback_time": 1.016, "capture_poll_returned_at": 1.018,
                }), 1.0
            shutdown.set()
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class Viewer:
        record_frame_latency = owner.record_frame_latency

        def __init__(self, config):
            pass

        def initialize(self):
            pass

        def present(self, frame):
            clock[0] += 0.004
            if not present_success:
                shutdown.set()
            return present_success

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", Viewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.delenv("D2S_LATENCY_ANCHOR", raising=False)
    run_vulkan_local_viewer(runtime_q=Frames(), shutdown_event=shutdown,
                            config=VulkanLocalViewerConfig(vsync=False))
    assert owner._latency_history == pytest.approx([8.0] if present_success else [])


def test_latency_anchor_cannot_be_after_presentation_completion(monkeypatch):
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    monkeypatch.delenv("D2S_LATENCY_ANCHOR", raising=False)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: 1.050)
    viewer.record_frame_latency(1.0, stage_timing={
        "sck_callback_time": 1.042, "capture_poll_returned_at": 1.018, "presented_at": 1.040,
    })
    assert viewer._latency_history == pytest.approx([22.0])
    assert viewer._latency_anchor == "capture_return"


@pytest.mark.parametrize("refresh_hz", [60.0, 144.0])
def test_asap_without_vsync_keeps_reuse_paced_and_fresh_frames_immediate(monkeypatch, refresh_hz):
    shutdown = threading.Event()
    clock = [1.0]
    timeouts = []
    fresh_at = []
    reuse_at = []
    frames = [object(), object()]

    class FrameQueue:
        def get(self, *, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                return SimpleNamespace(sbs=frames[0]), clock[0]
            if len(timeouts) == 3:
                # The next real frame arrives before the reusable-frame deadline.
                clock[0] += 0.001
                return SimpleNamespace(sbs=frames[1]), clock[0]
            clock[0] += timeout
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class FakeViewer:
        def __init__(self, _config):
            self._output_refresh_hz = refresh_hz
            self.calls = 0

        def initialize(self):
            pass

        def present(self, frame):
            (fresh_at if frame is frames[len(fresh_at)] else reuse_at).append(clock[0])
            self.calls += 1
            clock[0] += 0.001
            if self.calls == 5:
                shutdown.set()
            return True

        def _present_cached(self):
            reuse_at.append(clock[0])
            self.calls += 1
            clock[0] += 0.001
            if self.calls == 5:
                shutdown.set()
            return True

        def close(self):
            pass

    monkeypatch.delenv("D2S_PRESENT_ASAP", raising=False)
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(local_viewer_module.time, "sleep", lambda _s: pytest.fail("fresh frame got a post-present sleep"))
    run_vulkan_local_viewer(
        runtime_q=FrameQueue(), shutdown_event=shutdown, config=VulkanLocalViewerConfig(vsync=False),
    )
    assert len(fresh_at) == 2 and len(reuse_at) == 3
    assert all(timeout > 0 for timeout in timeouts[1:])
    assert fresh_at[1] - reuse_at[0] == pytest.approx(0.002)
    assert reuse_at[-1] - reuse_at[-2] == pytest.approx(1.0 / refresh_hz)


def test_media_capture_defaults_to_display_paced_handoff(monkeypatch):
    clock = [1.0]
    timeouts = []
    cached = []

    class Shutdown:
        stopped = False

        def is_set(self):
            return self.stopped

        def set(self):
            self.stopped = True

        def wait(self, seconds):
            clock[0] += seconds
            return self.stopped

    shutdown = Shutdown()

    class FrameQueue:
        def get(self, *, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                return SimpleNamespace(sbs=object()), clock[0]
            clock[0] += timeout
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class FakeViewer:
        _output_refresh_hz = 60.0

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, _frame):
            clock[0] += 0.003
            return True

        def _present_cached(self):
            cached.append(clock[0])
            shutdown.set()
            return True

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.delenv("D2S_PRESENT_ASAP", raising=False)
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(
        local_viewer_module,
        "time",
        SimpleNamespace(
            perf_counter=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        ),
    )
    run_vulkan_local_viewer(
        runtime_q=FrameQueue(),
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(capture_mode="Video", vsync=False),
    )

    assert len(timeouts) == 2
    assert timeouts[0] == pytest.approx(0.05)
    assert timeouts[1] <= 0.001
    assert len(cached) == 1


def test_viewer_loop_logs_vulkan_present_stage_percentiles(monkeypatch, capsys):
    import utils.sys_load as sys_load

    owner = VulkanLocalViewer(VulkanLocalViewerConfig())
    shutdown = threading.Event()
    returned = [False]
    stage_metrics = {
        "runtime_execution_ms": 3.0,
        "runtime_gpu_wait_ms": 40.0,
        "runtime_completion_ms": 43.0,
        "vk_fence_wait_ms": 1.25,
        "vk_acquire_ms": 2.5,
        "vk_upload_ms": 3.75,
        "vk_record_ms": 4.0,
        "vk_submit_ms": 0.25,
        "vk_present_ms": 0.75,
        "vk_total_ms": 12.5,
    }

    class Frames:
        def get(self, *, timeout):
            if not returned[0]:
                returned[0] = True
                return SimpleNamespace(
                    sbs=object(),
                    debug_info={"capture_poll_returned_at": 1.018},
                ), 1.0
            raise queue.Empty

        def get_nowait(self):
            raise queue.Empty

    class Viewer:
        record_frame_latency = owner.record_frame_latency

        def __init__(self, _config):
            self._last_present_source = None

        def initialize(self):
            pass

        def present(self, _frame):
            self._last_present_source = SimpleNamespace(
                _last_present_metrics=stage_metrics
            )
            shutdown.set()
            return True

        def poll_events(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(sys_load, "install_system_load_sampler", lambda **_kwargs: None)
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", Viewer)
    monkeypatch.setattr(
        local_viewer_module,
        "time",
        SimpleNamespace(perf_counter=lambda: 1.024, sleep=lambda _seconds: None),
    )
    monkeypatch.delenv("D2S_LATENCY_ANCHOR", raising=False)
    run_vulkan_local_viewer(
        runtime_q=Frames(),
        shutdown_event=shutdown,
        config=VulkanLocalViewerConfig(vsync=False),
    )

    sample = owner._latency_stage_history[-1]
    assert {name: sample[name] for name in stage_metrics} == stage_metrics
    owner._log_present_metrics(60.0, None)
    line = capsys.readouterr().out
    for name, value in stage_metrics.items():
        assert f"{name}_p95={value:.2f}" in line


@pytest.mark.parametrize("status", [None, 0, 2, "timeout", -4])
def test_present_readiness_wait_preserves_pending_gpu_resources(monkeypatch, status):
    class VkTimeout(Exception):
        pass

    calls = []

    def wait(*args):
        calls.append(("wait", args[-1]))
        if status == "timeout":
            raise VkTimeout
        return status

    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.device, viewer.fence = object(), object()
    viewer.vk = SimpleNamespace(
        VK_SUCCESS=0, VK_TIMEOUT=2, VkTimeout=VkTimeout, vkWaitForFences=wait,
    )
    viewer._source = SimpleNamespace(_complete_direct=lambda: calls.append(("complete", "main")))
    viewer._direct_sources = [
        SimpleNamespace(_complete_direct=lambda: calls.append(("complete", "ring"))),
    ]
    monkeypatch.setattr(viewer, "poll_events", lambda: calls.append(("poll", None)))

    if status == -4:
        with pytest.raises(RuntimeError, match="fence failed"):
            viewer.wait_for_present_ready()
    else:
        assert viewer.wait_for_present_ready() is (status is None or status == 0)

    assert calls[:2] == [("poll", None), ("wait", 1_000_000)]
    assert calls[2:] == (
        [("complete", "main"), ("complete", "ring")]
        if status is None or status == 0 else []
    )


@pytest.mark.parametrize("ordered", [False, True])
def test_latest_frame_is_selected_after_previous_gpu_submission_completes(monkeypatch, ordered):
    shutdown = threading.Event()
    ready = [ordered]
    releases = []
    presented = []
    readiness_checks = []
    clock = [1.0]
    latencies = []
    monkeypatch.setattr(local_viewer_module.time, "perf_counter", lambda: clock[0])

    class RuntimeQueue(queue.Queue):
        def get(self, *args, **kwargs):
            assert ready[0], "dequeued a frame while the previous GPU submission was pending"
            return super().get(*args, **kwargs)

    runtime_q = RuntimeQueue()
    runtime_q._d2s_ordered = ordered

    def frame(name):
        return SimpleNamespace(
            sbs=name,
            native_resource=SimpleNamespace(release=lambda: releases.append(name)),
        )

    runtime_q.put((frame("old"), 0.0))

    class FakeViewer:
        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def wait_for_present_ready(self):
            assert not ordered, "ordered presentation was changed"
            readiness_checks.append(1)
            if len(readiness_checks) == 1:
                clock[0] += 0.100
                runtime_q.put((frame("newest"), clock[0]))
                return False
            clock[0] += 0.001
            ready[0] = True
            return True

        def present(self, value):
            presented.append(value)
            shutdown.set()
            return True

        def record_frame_latency(self, started, *, stage_timing, **_kwargs):
            latencies.append((started, stage_timing))

        def close(self):
            pass

    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    run_vulkan_local_viewer(
        runtime_q=runtime_q, shutdown_event=shutdown, config=VulkanLocalViewerConfig(),
    )

    assert presented == (["old"] if ordered else ["newest"])
    assert readiness_checks == ([] if ordered else [1, 1])
    assert releases == (["old"] if ordered else ["old", "newest"])
    started, stages = latencies[0]
    if ordered:
        assert "viewer_ready_wait_ms" not in stages
    else:
        assert stages["viewer_ready_wait_ms"] == pytest.approx(101.0)
        assert (stages["presented_at"] - started) * 1000.0 == pytest.approx(1.0)


def test_local_media_paused_seek_presents_new_generation_frame(monkeypatch):
    clock = [100.0]
    presents, cached = [], []
    shutdown = threading.Event()
    frames = queue.Queue()
    frames._d2s_ordered = True

    class Owner:
        generation = 1
        playing = True
        anchor_at = None
        anchor_pts = 0.0

        def media_presentation_clock(self):
            return {"generation": self.generation, "playing": self.playing,
                    "anchor_at": self.anchor_at, "anchor_pts": self.anchor_pts}

        def on_media_presented(self, metadata, at):
            if self.anchor_at is None:
                self.anchor_at, self.anchor_pts = at, metadata["source_pts"]
            if metadata["media_generation"] == 1:
                self.playing = False
                self.generation = 2
                frames.put((SimpleNamespace(sbs=2, debug_info={
                    "media_generation": 2, "source_frame_index": 0, "source_pts": 0.55}), 100.0))
            elif metadata["media_generation"] == 2:
                shutdown.set()

    owner = Owner()
    frames.put((SimpleNamespace(sbs=1, debug_info={
        "media_generation": 1, "source_frame_index": 0, "source_pts": 0.0,
        "media_presentation_deadline": 100.0}), 100.0))

    class FakeViewer:
        _output_refresh_hz = 60.0

        def __init__(self, _config):
            pass

        def initialize(self):
            pass

        def present(self, image):
            presents.append(image)
            clock[0] += 0.001
            return True

        def _present_cached(self):
            cached.append(clock[0])
            clock[0] += 0.002
            if len(cached) >= 5:
                shutdown.set()
            return True

        def poll_events(self):
            pass

        def close(self):
            pass

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(local_viewer_module, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=advance))
    original_wait = shutdown.wait
    shutdown.wait = lambda seconds: advance(seconds) or shutdown.is_set()
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    try:
        run_vulkan_local_viewer(runtime_q=frames, shutdown_event=shutdown,
                                config=VulkanLocalViewerConfig(capture_mode="Video", on_media_presented=owner.on_media_presented))
    finally:
        shutdown.wait = original_wait
    assert presents == [1, 2]
    assert cached == []


def test_windows_viewer_event_poll_hides_system_cursor_without_passthrough(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows system cursor hiding")
    calls = []
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.window = object()
    viewer.glfw = SimpleNamespace(
        CURSOR=0x00034001,
        CURSOR_HIDDEN=0x00034002,
        set_input_mode=lambda window, mode, value: calls.append(
            ("cursor", window, mode, value)
        ),
        poll_events=lambda: calls.append("events"),
        window_should_close=lambda _window: False,
    )
    monkeypatch.setattr(viewer, "_keep_fullscreen_visible", lambda: None)

    viewer.poll_events()

    expected = (
        "cursor",
        viewer.window,
        viewer.glfw.CURSOR,
        viewer.glfw.CURSOR_HIDDEN,
    )
    assert expected in calls


def test_viewer_event_poll_updates_monitor_scoped_cursor_hiding(monkeypatch):
    calls = []
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig(cursor_passthrough=True, hide_cursor_overlay=True))
    viewer.window = object()
    viewer.glfw = SimpleNamespace(
        poll_events=lambda: calls.append("events"),
        window_should_close=lambda _window: False,
    )
    viewer._cursor_texture_overlay = SimpleNamespace(available=True)
    monkeypatch.setattr(viewer, "_keep_fullscreen_visible", lambda: calls.append("fullscreen"))
    monkeypatch.setattr(
        local_viewer_module, "update_native_cursor_suppression",
        lambda: calls.append("cursor"), raising=False,
    )

    viewer.poll_events()

    assert calls == ["events", "fullscreen", "cursor"]


def test_local_media_cadence_publishes_display_rate_without_fixed_global_target():
    from capture.media import get_media_playback_cadence_target, reset_media_playback_cadence_target

    reset_media_playback_cadence_target()
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig(vsync=False))
    viewer._output_refresh_hz = 60
    result = SimpleNamespace(debug_info={"media_generation": 1, "source_frame_index": 0,
                                        "source_pts": 0.0, "media_source_fps": 120.0,
                                        "media_playback_fps": 40.0})
    viewer.observe_media_presentation(result)
    assert result.debug_info["media_display_fps"] == 60.0
    assert result.debug_info["media_display_vsync"] is False
    assert get_media_playback_cadence_target() is None


def test_ordered_media_never_uses_fifo_latest_ready_to_discard_selected_wsi_frames():
    vk = SimpleNamespace(VK_PRESENT_MODE_FIFO_KHR=2, VK_PRESENT_MODE_FIFO_LATEST_READY_KHR=1000361000)
    modes = [2, 1000361000]
    assert choose_present_mode(modes, vk, vsync=True, full_screen_exclusive=False, ordered=True) == 2
    assert choose_present_mode(modes, vk, vsync=True, full_screen_exclusive=False) == 1000361000


@pytest.mark.parametrize("cancel_wait", [False, True])
def test_media_prepared_frames_wait_for_absolute_pts_deadline_without_dequeue_drop(monkeypatch, cancel_wait):
    clock = [100.0]
    presents = []
    released = []
    class Shutdown:
        stopped = False
        def is_set(self):
            return self.stopped
        def set(self):
            self.stopped = True
        def wait(self, duration):
            clock[0] += duration
            if cancel_wait:
                self.stopped = True
            return self.stopped
    shutdown = Shutdown()
    frames = queue.Queue()
    frames._d2s_ordered = True
    for name, deadline in (("first", None), ("second", 100.05), ("third", 100.10)):
        frames.put((SimpleNamespace(sbs=name, debug_info={"media_presentation_deadline": deadline},
                                    native_resource=SimpleNamespace(release=lambda name=name: released.append(name))),
                    100.0))
    class FakeViewer:
        _output_refresh_hz = 60.0
        def __init__(self, _config):
            pass
        def initialize(self):
            pass
        def present(self, image):
            presents.append((image, clock[0]))
            clock[0] += 0.001
            if image == "third":
                shutdown.set()
            return True
        def poll_events(self):
            pass
        def close(self):
            pass
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    monkeypatch.setattr(local_viewer_module, "time", SimpleNamespace(
        perf_counter=lambda: clock[0], sleep=lambda duration: clock.__setitem__(0, clock[0] + duration)))
    run_vulkan_local_viewer(runtime_q=frames, shutdown_event=shutdown,
                           config=VulkanLocalViewerConfig(capture_mode="Video"))
    if cancel_wait:
        assert [name for name, _at in presents] == ["first"]
        assert "second" in released
        assert frames.qsize() == 1
    else:
        assert [name for name, _at in presents] == ["first", "second", "third"]
        assert presents[1][1] == pytest.approx(100.05 - 0.5 / 60.0)
        assert presents[2][1] == pytest.approx(100.10 - 0.5 / 60.0)
        assert not frames.qsize()


def test_local_media_pause_holds_prepared_fifo_outputs_and_resume_rebases_deadlines(monkeypatch):
    clock = [100.0]
    presents, cached = [], []
    shutdown = threading.Event()
    class Owner:
        playing = True
        anchor_at = None
        anchor_pts = 0.0
        def media_presentation_clock(self):
            return {"generation": 1, "playing": self.playing,
                    "anchor_at": self.anchor_at, "anchor_pts": self.anchor_pts}
        def on_media_presented(self, metadata, at):
            if self.anchor_at is None:
                self.anchor_at, self.anchor_pts = at, metadata["source_pts"]
            if metadata["source_frame_index"] == 0:
                self.playing = False
            if metadata["source_frame_index"] == 2:
                shutdown.set()
    owner = Owner()
    frames = queue.Queue()
    frames._d2s_ordered = True
    for index in range(3):
        frames.put((SimpleNamespace(sbs=index, debug_info={
            "media_generation": 1, "source_frame_index": index, "source_pts": index * 0.05,
            "media_presentation_deadline": 100.0 + index * 0.05}), 100.0))
    class FakeViewer:
        _output_refresh_hz = 60.0
        def __init__(self, _config):
            pass
        def initialize(self):
            pass
        def present(self, image):
            presents.append((image, clock[0]))
            clock[0] += 0.001
            return True
        def _present_cached(self):
            cached.append(clock[0])
            clock[0] += 0.002
            if len(cached) == 3:
                owner.playing = True
                owner.anchor_at = None
            return True
        def poll_events(self):
            pass
        def close(self):
            pass
    def advance(seconds):
        clock[0] += seconds
    # Do not monkeypatch global time, which live keyboard watchers also use.
    monkeypatch.setattr(local_viewer_module, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=advance))
    original_wait = shutdown.wait
    shutdown.wait = lambda seconds: advance(seconds) or shutdown.is_set()
    monkeypatch.setattr(local_viewer_module, "VulkanLocalViewer", FakeViewer)
    try:
        run_vulkan_local_viewer(runtime_q=frames, shutdown_event=shutdown,
                               config=VulkanLocalViewerConfig(capture_mode="Video", on_media_presented=owner.on_media_presented))
    finally:
        shutdown.wait = original_wait
    assert [index for index, _at in presents] == [0, 1, 2]
    assert len(cached) == 3
    assert presents[1][1] > cached[-1]
    assert presents[2][1] == pytest.approx(owner.anchor_at + 0.05 - 0.5 / 60.0)
    assert frames.empty()
