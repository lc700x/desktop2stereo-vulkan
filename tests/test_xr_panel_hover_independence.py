"""Hovering one panel never highlights the other one."""

from __future__ import annotations

import numpy as np
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_handles import MOVE_HANDLE


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0))
    presenter._set_screen_crop_enabled(False)
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._aim_mat_r = np.eye(4)
    presenter._aim_mat_l = np.eye(4)
    presenter._frame_now = 5.0
    presenter._screen_crop_handle_margins = lambda _panel: (8, 8)
    presenter._controller_input = lambda hand: {"trigger": 0.0, "grip": 0.0}
    presenter._controller_interaction_ray = lambda hand, **_kw: (
        np.zeros(3),
        np.array((0.0, 0.0, -1.0)),
    )
    return presenter


def test_hovering_the_keyboard_bar_leaves_the_screen_bar_dark():
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible

    presenter._screen_ray_hit = lambda *a, **kw: None  # ray misses the screen
    presenter._keyboard_ray_local = lambda *a, **kw: (2.0, 0.0, -0.63 * presenter._keyboard_height)

    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._keyboard_handle_hover == MOVE_HANDLE
    assert presenter._window_handle_hover == ()


def test_hovering_the_screen_bar_leaves_the_keyboard_bar_dark():
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible

    presenter._keyboard_ray_local = lambda *a, **kw: None  # ray misses the keyboard
    presenter._screen_ray_hit = lambda *a, **kw: (0.5, -0.13)

    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_hover == MOVE_HANDLE
    assert presenter._keyboard_handle_hover == ()


def test_each_panel_renders_its_own_highlight():
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._keyboard_handle_hover = MOVE_HANDLE
    presenter._window_handle_hover = ()
    presenter._reveal_window_handles(False)

    keyboard_spec = presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4())
    screen_spec = presenter._screen_exterior_handle_spec()
    assert keyboard_spec is not None and screen_spec is not None
    # The keyboard's atlas carries the highlighted bar; the screen's does not.
    assert not np.array_equal(keyboard_spec[1], screen_spec[1])

    presenter._keyboard_handle_hover = ()
    presenter._window_handle_hover = MOVE_HANDLE
    idle_keyboard = presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4())
    hovered_screen = presenter._screen_exterior_handle_spec()
    assert not np.array_equal(idle_keyboard[1], keyboard_spec[1])
    assert not np.array_equal(hovered_screen[1], screen_spec[1])
