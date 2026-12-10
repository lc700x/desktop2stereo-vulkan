from __future__ import annotations

import inspect
from pathlib import Path

from app_runtime import runtime_entry
from viewer.vulkan_local_viewer import VulkanLocalViewer, VulkanLocalViewerConfig
from xr_viewer.core_openxr_vulkan import (
    OpenXrVulkanPresenter,
    _sixteen_by_nine_source_rect,
)


def test_runtime_entry_wires_the_openxr_left_eye_preview_queue():
    source = Path(runtime_entry.__file__).read_text(encoding="utf-8")

    assert "XR_PREVIEW_WINDOW" in source
    assert "preview_queue=preview_q" in source
    assert 'capture_mode="file"' in source
    assert 'display_mode="Mono"' in source
    assert "window_width=960" in source
    assert "window_height=540" in source
    assert "show_fps=False" in source
    assert "match_frame_aspect=True" in source
    assert "XrDesktopPreview" in source


def test_preview_window_uses_resizable_16_9_aspect():
    class FakeGlfw:
        def __init__(self):
            self.sizes = []
            self.positions = []
            self.aspect_ratios = []

        def get_window_monitor(self, _window):
            return object()

        def get_monitor_workarea(self, _monitor):
            return (0, 0, 3840, 2160)

        def get_window_size(self, _window):
            return (960, 960)

        def get_window_pos(self, _window):
            return (40, 40)

        def set_window_size(self, _window, width, height):
            self.sizes.append((width, height))

        def set_window_pos(self, _window, x, y):
            self.positions.append((x, y))

        def set_window_aspect_ratio(self, _window, width, height):
            self.aspect_ratios.append((width, height))

    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            window_width=960,
            window_height=960,
            match_frame_aspect=True,
        )
    )
    viewer.glfw = FakeGlfw()
    viewer.window = object()

    viewer._match_window_to_frame_size(960, 1040)
    viewer._match_window_to_frame_size(960, 1040)

    assert viewer.glfw.sizes == [(960, 540)]
    assert viewer.glfw.aspect_ratios == [(16, 9)]
    assert viewer._windowed_rect[2:] == (960, 540)


def test_preview_source_is_cropped_to_16_9() -> None:
    assert _sixteen_by_nine_source_rect(3041, 3318) == (0, 803, 3041, 2514)
    assert _sixteen_by_nine_source_rect(3840, 2160) == (0, 0, 3840, 2160)


def test_gpu_preview_composites_in_full_eye_aspect_before_16_9_crop() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)

    assert "scene_image" in source
    assert "submit_overlay_quads(" in source
    assert "final_crop = _sixteen_by_nine_source_rect" in source
    assert "destination_rect=(0, 0, preview_width, preview_height)" in source


def test_curved_fps_panel_uses_headset_tangent_segments() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)
    helper_source = inspect.getsource(
        OpenXrVulkanPresenter._preview_curved_fps_segments
    )

    assert "_preview_curved_fps_segments(" in source
    assert "segment_width = 2.0 * radius * math.sin(delta / 2.0)" in helper_source
    assert "(x0 / texture_width, 0.0, (x1 - x0) / texture_width, 1.0)" in helper_source


def test_curved_fps_segments_follow_the_screen_arc() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_curved = True
    presenter._screen_curve_half_angle = 0.5
    presenter._filament_screen = (
        (0.0, 1.5, -2.0),
        2.4,
        1.35,
        (0.0, 0.0, 0.0),
    )
    presenter._screen_crop_width_percent = 0.0
    presenter._screen_crop_height_percent = 0.0

    segments = presenter._preview_curved_fps_segments(
        (-0.8, 0.5, -2.0),
        (0.5, 0.1),
        (0.0, 0.0, 0.0, 1.0),
        128,
    )

    assert len(segments) >= 4
    assert segments[0][1][0] > 0.0
    assert segments[0][2] != segments[-1][2]
    assert segments[0][3][0] == 0.0
    assert segments[-1][3][0] + segments[-1][3][2] == 1.0


def test_openxr_preview_never_host_synchronizes_cuda_events() -> None:
    source = Path(
        __import__("viewer.vulkan_local_viewer", fromlist=["__file__"]).__file__
    ).read_text(encoding="utf-8")

    assert "ready_event.synchronize()" not in source
    assert "stream.wait_event(ready_event)" in source
    assert "dropping preview frames instead of CPU readback" in source

def test_final_left_eye_preview_is_gpu_only() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_xr_left_eye_preview)

    assert "_submit_gpu_left_eye_preview" in source
    assert "read_rgba" not in source
    assert "vulkan.wait_for_timeline" not in source


def test_preview_skips_second_screen_composite_for_projection_path() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)
    render_source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    assert "screen_in_projection: bool" in source
    assert "if not screen_in_projection" in source
    assert "screen_in_projection=not skip_projection_screen" in render_source


def test_preview_composites_all_accepted_tool_quads_without_host_images() -> None:
    preview_source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)
    tool_source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)

    assert "_last_tool_quad_preview_specs" in preview_source
    assert "submit_overlay_quads" in preview_source
    assert "self._last_tool_quad_preview_specs = accepted_specs" in tool_source
    assert "read_rgba" not in preview_source


def test_presenter_calls_the_gpu_preview_after_the_rendered_frame_is_complete():
    source = inspect.getsource(OpenXrVulkanPresenter._render_projection_layer)

    completed = source.index("render_succeeded = True")
    preview = source.index("self._submit_xr_left_eye_preview(")
    assert completed < preview
