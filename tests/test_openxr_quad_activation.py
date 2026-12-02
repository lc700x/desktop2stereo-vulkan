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
