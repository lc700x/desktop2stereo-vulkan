from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def test_quad_glow_auto_enables_only_for_screen_quad_path(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_QUAD_GLOW", raising=False)
    presenter = OpenXrVulkanPresenter()
    assert presenter._screen_quad_glow_requested is False
    assert presenter._screen_quad_glow_auto is True

    monkeypatch.setenv("D2S_OPENXR_QUAD_GLOW", "0")
    presenter = OpenXrVulkanPresenter()
    assert presenter._screen_quad_glow_requested is False
    assert presenter._screen_quad_glow_auto is False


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


def test_inline_foreground_glow_reuses_screen_quad_targets() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._quad_swapchains = [
        SimpleNamespace(
            width=640,
            height=360,
            resources=[SimpleNamespace(image=object())],
        ),
        SimpleNamespace(
            width=640,
            height=360,
            resources=[SimpleNamespace(image=object())],
        ),
    ]
    presenter._quad_glow_active = False
    presenter._projection_glow_state = lambda: (1, bytes(96))
    presenter._projection_screen_sampling_constants = lambda *_args, **_kwargs: b""
    presenter._projection_screen_push_constants = lambda *_args, **_kwargs: b"x" * 128

    class Pass:
        def __init__(self) -> None:
            self.calls = []

        def submit_stereo_glow(self, draws, *, wait_for_timeline, clear_target):
            self.calls.append((draws, wait_for_timeline, clear_target))
            return 22

    projection_pass = Pass()
    presenter._vulkan_projection_screen_pass = projection_pass
    frame = SimpleNamespace(
        left_eye=SimpleNamespace(width=640, height=360),
        right_eye=SimpleNamespace(width=640, height=360),
        metadata={"glow_vulkan_image": object()},
    )

    timeline = presenter._render_screen_quad_foreground_glow(
        frame,
        [object(), object()],
        (0, 0),
        1,
        wait_for_timeline=11,
    )

    assert timeline == 22
    assert presenter._quad_glow_active is True
    assert len(projection_pass.calls) == 1
    _draws, wait_for_timeline, clear_target = projection_pass.calls[0]
    assert wait_for_timeline == 11
    assert clear_target is False
