"""Cursor ownership and ray alignment with multiple world-space panels."""

from __future__ import annotations

import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._frame_now = 5.0
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._window_handles_wait_for_release = False
    return presenter


def _cursor_texture() -> np.ndarray:
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[31:33, 31:33] = 255
    return rgba


def test_screen_handle_cursor_uses_the_screen_panel_while_keyboard_is_visible():
    presenter = _presenter()
    presenter._window_cursor_hits = (None, (0.5, 0.5))
    presenter._window_cursor_panels = (None, "screen")

    specs = presenter._cursor_overlay_specs(
        _cursor_texture(),
        presenter._filament_screen_pose_mat4(),
        presenter._head_position_w,
    )

    assert len(specs) == 1
    _key, _rgba, position, _size, _rotation = specs[0]
    assert position == pytest.approx((0.0, 1.4, -1.989), abs=1e-3)

    presenter._window_cursor_panels = (None, "keyboard")
    specs = presenter._cursor_overlay_specs(
        _cursor_texture(),
        presenter._filament_screen_pose_mat4(),
        presenter._head_position_w,
    )
    _key, _rgba, keyboard_position, _size, _rotation = specs[0]
    assert keyboard_position[1] < 1.2


def test_screen_cursor_stays_on_the_effective_ray_hit_plane_with_keyboard_open():
    presenter = _presenter()
    presenter._screen_crop_width_percent = 20.0
    presenter._screen_crop_height_percent = 10.0
    hit = (0.23, 0.71)

    matrix = presenter._window_cursor_matrix(hit, "screen")
    assert matrix is not None
    expected = presenter._screen_uv_to_world(*hit) + matrix[:3, 2] * 0.011
    assert matrix[:3, 3] == pytest.approx(expected)


def test_menu_and_world_cursors_remain_visible_for_separate_hands():
    presenter = _presenter()
    presenter._settings_menu.open()
    presenter._settings_menu_pose = ((0.0, 1.4, -1.1), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_cursor_hits = ((0.5, 0.5), None)
    presenter._window_cursor_hits = (None, (0.5, 0.5))
    presenter._window_cursor_panels = (None, "screen")

    rgba = _cursor_texture()
    menu_specs = presenter._settings_menu_cursor_overlay_specs(
        rgba, presenter._head_position_w
    )
    world_specs = presenter._cursor_overlay_specs(
        rgba,
        presenter._filament_screen_pose_mat4(),
        presenter._head_position_w,
    )

    assert {spec[0] for spec in (*menu_specs, *world_specs)} == {
        "laser_cursor_0",
        "laser_cursor_1",
    }


def test_rocm_cursor_layers_stay_allowed_while_menu_is_visible():
    presenter = OpenXrVulkanPresenter()
    presenter._rocm_openxr_runtime_active = True
    presenter._settings_menu.visible = True
    presenter._settings_menu_pose = ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_cursor_hits = ((0.5, 0.5), None)
    presenter._window_cursor_hits = (None, (0.5, 0.5))
    presenter._window_cursor_panels = (None, "screen")

    specs = [("settings_menu",), ("laser_cursor_0",), ("laser_cursor_1",)]
    assert presenter._filter_tool_quad_specs_for_runtime(specs) == [
        ("laser_cursor_0",),
        ("laser_cursor_1",),
    ]
