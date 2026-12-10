import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter


@pytest.mark.parametrize("mode", ["72", "72Hz", "72 Hz"])
def test_explicit_72hz_uses_the_runtime_rate_without_changing_content_cadence(mode):
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(display_refresh_mode=mode))
    presenter.session = object()
    presenter._display_refresh_rate_supported = True
    requests = []
    rate = ctypes.c_float(72.0001)
    presenter.xr = SimpleNamespace(
        enumerate_display_refresh_rates_fb=lambda _session: (ctypes.c_float(90.0), rate),
        get_display_refresh_rate_fb=lambda _session: rate,
        request_display_refresh_rate_fb=lambda _session, value: requests.append(value),
    )

    presenter._request_display_refresh_rate_for_source(60.0)

    assert requests == [rate.value]
    assert presenter._display_period_s == pytest.approx(1 / rate.value)
    assert presenter._select_display_refresh_rate(60.0, (60.0, 90.0)) is None


@pytest.mark.parametrize("physical_input_override", [False, True])
def test_idle_tracked_controllers_skip_empty_overlay_until_they_move(
    monkeypatch, physical_input_override
):
    presenter = OpenXrVulkanPresenter()
    presenter._controller_brand = SimpleNamespace(left_glb="left", right_glb="right")
    presenter._controller_guide_diagnostics["submit"] = "hidden"
    presenter._controller_input_disabled = False
    presenter._vulkan_controller_proxy_enabled = False
    monkeypatch.setattr(presenter, "_update_filament_controller_guide", lambda _bridge: None)
    monkeypatch.setattr(presenter, "_controller_input", lambda _hand: {})
    visible = []
    bridge = SimpleNamespace(
        controller_abi_available=True,
        controller_visibility_abi_available=True,
        controller_guide_abi_available=True,
        controller_overlay_abi_available=True,
        laser_abi_available=True,
        set_controller_visible=lambda hand, active: visible.append((hand, active)),
        set_controller_laser=lambda *_args, **_kwargs: None,
        set_controller_pose=lambda *_args: None,
        set_controller_inputs=lambda *_args, **_kwargs: None,
    )
    presenter.filament_bridge = bridge
    presenter._grip_mat_l = np.eye(4, dtype=np.float32)
    presenter._frame_now = 10.0
    presenter._laser_last_move_l = 1.0
    presenter._physical_input_override = physical_input_override
    presenter._update_filament_controllers(bridge)

    assert visible == [(0, False), (1, False)]
    assert presenter._filament_controller_overlay_empty
    assert not presenter._controller_overlay_requires_projection_screen()

    presenter._laser_last_move_l = 10.0
    presenter._update_filament_controllers(bridge)

    assert visible[-2:] == [(0, True), (1, False)]
    assert not presenter._filament_controller_overlay_empty
    assert presenter._controller_overlay_requires_projection_screen()
