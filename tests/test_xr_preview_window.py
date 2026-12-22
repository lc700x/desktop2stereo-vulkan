from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

from app_runtime import runtime_entry
from viewer.vulkan_local_viewer import (
    VulkanLocalViewer,
    VulkanLocalViewerConfig,
    run_vulkan_local_viewer,
)
from viewer.vulkan_projection_screen import VulkanProjectionScreenPass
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
            self.current_size = (960, 960)

        def get_window_monitor(self, _window):
            return object()

        def get_monitor_workarea(self, _monitor):
            return (0, 0, 3840, 2160)

        def get_window_size(self, _window):
            return self.current_size

        def get_window_pos(self, _window):
            return (40, 40)

        def set_window_size(self, _window, width, height):
            self.sizes.append((width, height))
            self.current_size = (width, height)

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
    assert viewer._matched_frame_size is None
    viewer._match_window_to_frame_size(960, 1040)

    assert viewer.glfw.sizes == [(960, 540)]
    assert viewer.glfw.aspect_ratios == [(16, 9)]
    assert viewer._windowed_rect[2:] == (960, 540)


def test_inactive_preview_consumer_skips_gpu_preview_submission(monkeypatch) -> None:
    preview_queue = SimpleNamespace(_d2s_preview_consumer_active=False)
    presenter = OpenXrVulkanPresenter(preview_queue=preview_queue)
    presenter._preview_last_submit = 0.0
    ensured = []
    monkeypatch.setattr(
        presenter,
        "_ensure_gpu_preview_target",
        lambda *args, **kwargs: ensured.append((args, kwargs)) or True,
    )

    presenter._submit_gpu_left_eye_preview(
        SimpleNamespace(left_eye=SimpleNamespace(format=43)),
        None,
        [object()],
        0,
        screen_in_projection=False,
    )

    assert ensured == []


def test_gpu_preview_selects_the_matching_rocm_or_cuda_importer() -> None:
    from viewer.rocm_vulkan_interop import RocmVulkanImageImporter

    source = inspect.getsource(OpenXrVulkanPresenter._ensure_gpu_preview_target)
    submit_source = inspect.getsource(
        OpenXrVulkanPresenter._submit_gpu_left_eye_preview
    )

    assert "is_rocm = bool(getattr(torch.version, \"hip\", None))" in source
    assert "RocmVulkanImageImporter()" in source
    assert "VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT" in source
    assert "memory_handle_type=rocm_handle_type" in source
    assert "copy_image_to_exportable_buffer(" in submit_source
    assert callable(RocmVulkanImageImporter.copy_tensor_from_vulkan)
    assert callable(RocmVulkanImageImporter.copy_buffer_to_tensor)


def test_desktop_preview_publishes_iconified_consumer_state() -> None:
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig())
    viewer.glfw = SimpleNamespace(
        ICONIFIED=1,
        get_window_attrib=lambda _window, _attribute: True,
    )
    viewer.window = object()
    run_source = inspect.getsource(run_vulkan_local_viewer)

    assert viewer._window_is_iconified() is True
    assert (
        "runtime_q._d2s_preview_consumer_active = _preview_consumer_is_active()"
        in run_source
    )


def test_preview_source_is_cropped_to_16_9() -> None:
    assert _sixteen_by_nine_source_rect(3041, 3318) == (0, 803, 3041, 2514)
    assert _sixteen_by_nine_source_rect(3840, 2160) == (0, 0, 3840, 2160)


def test_preview_window_corrects_fractional_dpi_framebuffer_aspect():
    class FakeGlfw:
        def __init__(self):
            self.sizes = []
            self.aspect_ratios = []
            self.current_size = (960, 540)
            self.framebuffer = (960, 526)
            self.scale_y = 526.0 / 540.0

        def get_window_monitor(self, _window):
            return object()

        def get_monitor_workarea(self, _monitor):
            return (0, 0, 3840, 2160)

        def get_window_size(self, _window):
            return self.current_size

        def get_framebuffer_size(self, _window):
            return self.framebuffer

        def get_window_pos(self, _window):
            return (40, 40)

        def set_window_size(self, _window, width, height):
            self.sizes.append((width, height))
            self.current_size = (width, height)
            self.framebuffer = (width, int(round(height * self.scale_y)))

        def set_window_pos(self, _window, x, y):
            pass

        def set_window_aspect_ratio(self, _window, width, height):
            self.aspect_ratios.append((width, height))

    viewer = VulkanLocalViewer(
        VulkanLocalViewerConfig(
            window_width=960,
            window_height=540,
            match_frame_aspect=True,
        )
    )
    viewer.glfw = FakeGlfw()
    viewer.window = object()

    viewer._match_window_to_frame_size(960, 540)
    assert viewer._matched_frame_size is None
    viewer._match_window_to_frame_size(960, 540)

    assert viewer.glfw.sizes == [(960, 554)]
    assert viewer.glfw.aspect_ratios == [(16, 9)]
    assert viewer._matched_frame_size == (960, 540)


def test_gpu_preview_composites_in_full_eye_aspect_before_16_9_crop() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)

    assert "scene_image" in source
    assert "submit_overlay_quads(" in source
    assert "final_crop = _sixteen_by_nine_source_rect" in source
    assert "destination_rect=(0, 0, preview_width, preview_height)" in source


def test_preview_screen_uses_submitted_quad_filter_and_exact_content_fit() -> None:
    source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)
    screen_source = inspect.getsource(
        OpenXrVulkanPresenter._render_screen_quad_reprojection
    )

    assert "self._screen_quad_preview_source" in source
    assert "screen_fit = self._room_screen_fit_ratio" in source
    assert '"content_fit_ratio": screen_fit' in source
    assert "_projection_screen_sampling_constants(" in source
    assert "allow_direct_quad=(" in screen_source
    assert "transpose_mode == 0" in screen_source


def test_preview_overlay_pipeline_preserves_source_alpha() -> None:
    shader = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "desktop2stereo"
        / "shaders"
        / "d2s_projection_screen_frag.frag"
    ).read_text(encoding="utf-8")
    pipeline = inspect.getsource(VulkanProjectionScreenPass._create)

    assert "constant_id = 1) const bool preserve_source_alpha" in shader
    assert "opacity *= color.a" in shader
    assert "overlay_specialization_data = vk.ffi.new" in pipeline
    assert "pSpecializationInfo" in pipeline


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
    deferred_source = inspect.getsource(
        OpenXrVulkanPresenter._submit_deferred_xr_preview
    )

    assert "screen_in_projection: bool" in source
    assert "if not screen_in_projection" in source
    assert "self._preview_pending_screen_in_projection = bool(" in render_source
    assert "screen_in_projection=bool(" in deferred_source
    assert "self._preview_pending_screen_in_projection" in deferred_source


def test_preview_composites_all_accepted_tool_quads_without_host_images() -> None:
    preview_source = inspect.getsource(OpenXrVulkanPresenter._submit_gpu_left_eye_preview)
    tool_source = inspect.getsource(OpenXrVulkanPresenter._render_tool_quad_layers)

    assert "_last_tool_quad_preview_specs" in preview_source
    assert "submit_overlay_quads" in preview_source
    assert "self._last_tool_quad_preview_specs = accepted_specs" in tool_source
    assert "read_rgba" not in preview_source


def test_presenter_calls_the_gpu_preview_after_current_layers_are_complete():
    source = inspect.getsource(OpenXrVulkanPresenter.run_frame)

    quad_layers = source.index("self._last_quad_layers =")
    preview = source.index("self._submit_deferred_xr_preview(")
    commit = source.index("self._commit_output_frame(")
    assert quad_layers < preview < commit

    deferred = inspect.getsource(OpenXrVulkanPresenter._submit_deferred_xr_preview)
    assert "self._submit_xr_left_eye_preview(" in deferred
    assert "self._submit_quad_only_preview(" in deferred
