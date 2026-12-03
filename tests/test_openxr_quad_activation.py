from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app_runtime.output_contract import VulkanStereoOutputFrame
from viewer.vulkan_resources import VulkanImageResource
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def test_quad_glow_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_QUAD_GLOW", raising=False)
    assert not OpenXrVulkanPresenter()._screen_quad_glow_requested

    monkeypatch.setenv("D2S_OPENXR_QUAD_GLOW", "1")
    assert OpenXrVulkanPresenter()._screen_quad_glow_requested


def test_nvidia_static_controller_guide_uses_openxr_quad(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._rocm_backend = False
    presenter._vulkan_controller_proxy_enabled = False
    presenter._vulkan_msdf_quad_renderer = object()
    presenter.filament_bridge = SimpleNamespace(controller_guide_abi_available=True)

    presenter._configure_controller_guide_quad_fallback()

    assert presenter._controller_guide_quad_fallback is True


def test_projection_skip_ignores_tracked_grip_without_visible_overlay() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._screen_quad_reprojection_active = True
    presenter._last_screen_quad_layers = ["screen"]
    presenter._filament_controller_overlay_empty = True
    presenter._filament_glow_mode = "off"
    presenter._grip_mat_l = None
    presenter._grip_mat_r = np.eye(4)

    assert presenter._can_skip_projection_layer_for_quad() is True

    presenter._filament_controller_overlay_empty = False
    assert presenter._can_skip_projection_layer_for_quad() is False


@pytest.mark.parametrize(
    ("mode", "quad_allowed"), [("off", True), ("surround", True), ("glow", False), ("veil", False)]
)
def test_world_glow_routes_screen_by_occlusion(mode, quad_allowed) -> None:
    class ProjectionSelected(Exception):
        pass

    def acquire_projection(_handle):
        raise ProjectionSelected

    presenter = OpenXrVulkanPresenter()
    presenter.swapchains = [SimpleNamespace(handle=object()), SimpleNamespace(handle=object())]
    presenter.xr = SimpleNamespace(acquire_swapchain_image=acquire_projection)
    presenter._screen_quad_reprojection_requested = True
    presenter._last_screen_quad_layers = [object(), object()]
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._set_filament_glow_mode(mode)
    presenter._can_skip_projection_layer_for_quad = lambda: True
    metrics = {}
    presenter._on_breakdown_inc = lambda name, count: metrics.__setitem__(name, count)

    if quad_allowed:
        assert presenter._render_projection_layer([object(), object()], None) is None
        assert not presenter._projection_busy.is_set()
        assert metrics["openxr_reused_screen_frame"] == 1
    else:
        with pytest.raises(ProjectionSelected):
            presenter._render_projection_layer([object(), object()], None)
        assert not presenter._screen_quad_reprojection_active


def test_authored_dark_room_skips_empty_filament_background_during_projection() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._screen_quad_reprojection_requested = True
    presenter._filament_profile_data = {"dark_room_background": True}
    presenter.filament_bridge = SimpleNamespace(controller_overlay_abi_available=True)
    presenter._filament_background_frame_count = 8

    assert presenter._can_skip_filament_background()


def test_quad_only_preview_uses_the_source_still_visible_in_the_headset() -> None:
    presenter = OpenXrVulkanPresenter()
    image = VulkanImageResource(None, object(), None, 960, 540, 43, 0, 0, 0, 0)
    displayed = VulkanStereoOutputFrame(
        frame_id=2, timestamp=0.0, left_eye=image, right_eye=image, metadata={},
    )
    skipped = VulkanStereoOutputFrame(
        frame_id=3, timestamp=0.0, left_eye=image, right_eye=image, metadata={},
    )
    presenter._displayed_output = displayed
    presenter._screen_quad_reprojection_frame_id = displayed.frame_id
    submitted = []
    presenter._submit_xr_left_eye_preview = lambda *args, **kwargs: submitted.append((args, kwargs))

    views = [object(), object()]
    presenter._submit_quad_only_preview(views, skipped)

    assert submitted == [((displayed, None, views, 0), {"screen_in_projection": False})]


def test_quad_keeps_sampled_extent_when_screen_temporarily_leaves_view() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._can_use_screen_quad_reprojection = lambda _frame: True
    presenter._screen_quad_sampled_texture_requested = True
    presenter._screen_quad_texture_extent = (3072, 1728)
    presenter._screen_quad_sampling_mode = "downsample_lanczos_rcas"
    presenter._active_screen_sampling_plan = SimpleNamespace(quality_size=None)
    presenter._quad_swapchains = [SimpleNamespace(handle=eye, resources=[object()]) for eye in (0, 1)]
    presenter.xr = SimpleNamespace(
        acquire_swapchain_image=lambda _handle: 0,
        wait_swapchain_image=lambda *_args: None,
        release_swapchain_image=lambda _handle: None,
        SwapchainImageWaitInfo=lambda **kwargs: kwargs,
        INFINITE_DURATION=1,
    )
    ensured = []
    presenter._ensure_quad_swapchains = lambda width, height, **_kwargs: ensured.append((width, height))
    presenter._build_screen_quad_layers = lambda: ([object(), object()], ["Quad", "Quad"])
    presenter._vulkan_projection_screen_pass = SimpleNamespace(
        target_format=43,
        supports_stereo_quality_image=lambda *_args, **_kwargs: True,
        try_submit_stereo_quality_image=lambda *_args, **_kwargs: 7,
    )
    image = SimpleNamespace(width=3840, height=2160)
    frame = VulkanStereoOutputFrame(
        frame_id=1, timestamp=0.0, left_eye=image, right_eye=image,
        metadata={"_vulkan_source_prepare_for_sampling": lambda *_args: None},
    )

    presenter._render_screen_quad_reprojection(frame)

    assert ensured == [(3072, 1728)]
    assert frame.metadata["_vulkan_consumer_release_timeline"] == 7
