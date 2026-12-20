"""Grip and thumbstick controls for independent XR tool panels."""

from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.6, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4, dtype=np.float64)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._last_frame_dt = 1.0 / 60.0
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._settings_menu.visible = True
    presenter._settings_menu_pose = ((0.0, 1.6, -1.3), (0.0, 0.0, 0.0, 1.0))
    return presenter


@pytest.mark.parametrize("panel_key", ("keyboard", "menu"))
def test_grip_stick_resizes_tool_panel_with_fixed_aspect(panel_key: str) -> None:
    presenter = _presenter()
    width_before = (
        presenter._keyboard_width
        if panel_key == "keyboard"
        else presenter._settings_menu_world_size[0]
    )

    for _ in range(45):
        assert presenter._apply_tool_panel_grip_stick(
            panel_key, {"joystick_x": 1.0, "joystick_y": 0.0}
        )

    if panel_key == "keyboard":
        assert presenter._keyboard_width > width_before
        assert presenter._keyboard_height / presenter._keyboard_width == pytest.approx(384 / 1280)
        assert presenter._keyboard_keys == []
    else:
        width_after, height_after = presenter._settings_menu_world_size
        assert width_after > width_before
        assert height_after / width_after == pytest.approx(0.77 / 0.95)
        assert presenter._settings_menu.dirty


@pytest.mark.parametrize("panel_key", ("keyboard", "menu"))
def test_grip_stick_changes_tool_panel_distance_without_changing_size(panel_key: str) -> None:
    presenter = _presenter()
    pose_before = (
        presenter._keyboard_pose_mat4()
        if panel_key == "keyboard"
        else presenter._settings_menu_matrix()
    )
    radius_before = np.linalg.norm(pose_before[:3, 3] - presenter._head_position_w)
    width_before = (
        presenter._keyboard_width
        if panel_key == "keyboard"
        else presenter._settings_menu_world_size[0]
    )

    for _ in range(45):
        presenter._apply_tool_panel_grip_stick(
            panel_key, {"joystick_x": 0.0, "joystick_y": -1.0}
        )

    pose_after = (
        presenter._keyboard_pose_mat4()
        if panel_key == "keyboard"
        else presenter._settings_menu_matrix()
    )
    radius_after = np.linalg.norm(pose_after[:3, 3] - presenter._head_position_w)
    width_after = (
        presenter._keyboard_width
        if panel_key == "keyboard"
        else presenter._settings_menu_world_size[0]
    )
    assert radius_after > radius_before
    assert width_after == pytest.approx(width_before)


def test_settings_panel_body_and_bottom_bar_support_stick_controls() -> None:
    presenter = _presenter()
    presenter._head_position_w = None
    presenter._head_model_matrix = None
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    inputs = ({"grip": 1.0, "joystick_x": 1.0, "joystick_y": 0.0}, {"grip": 0.0})
    menu_hit = ((0.5, 0.5), None)
    width_before = presenter._settings_menu_world_size[0]
    pose_before = presenter._settings_menu_matrix()

    presenter._handle_settings_menu_grip_drag(inputs, menu_hit)

    assert not presenter._settings_menu_grab_on_bar
    assert presenter._settings_menu_world_size[0] > width_before
    assert presenter._settings_menu_matrix() == pytest.approx(pose_before)

    presenter._reset_settings_menu_grab()
    presenter._settings_menu_grip_down = [False, False]
    presenter._grip_mat_l = np.eye(4, dtype=np.float64)
    bar_hit = ((0.5, 1.13), None)
    inputs = ({"grip": 1.0, "joystick_x": 0.0, "joystick_y": 0.0}, {"grip": 0.0})
    width_before = presenter._settings_menu_world_size[0]
    presenter._handle_settings_menu_grip_drag(inputs, bar_hit)
    presenter._grip_mat_l[:3, 3] = (0.2, 0.0, 0.0)
    presenter._handle_settings_menu_grip_drag(inputs, bar_hit)

    assert presenter._settings_menu_grab_on_bar
    assert presenter._settings_menu_world_size[0] == pytest.approx(width_before)
    assert presenter._settings_menu_matrix()[:3, 3][0] > pose_before[:3, 3][0]

    bar_position = presenter._settings_menu_matrix()[:3, 3].copy()
    inputs = ({"grip": 1.0, "joystick_x": 1.0, "joystick_y": 0.0}, {"grip": 0.0})
    presenter._handle_settings_menu_grip_drag(inputs, bar_hit)
    assert presenter._settings_menu_world_size[0] > width_before
    assert presenter._settings_menu_matrix()[:3, 3] == pytest.approx(bar_position)

    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4, dtype=np.float64)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    distance_before = presenter._window_handle_radial_distance("menu")
    inputs = ({"grip": 1.0, "joystick_x": 0.0, "joystick_y": -1.0}, {"grip": 0.0})
    for _ in range(30):
        presenter._handle_settings_menu_grip_drag(inputs, bar_hit)
    assert presenter._window_handle_radial_distance("menu") > distance_before


def test_scene_layout_reset_clears_saved_sizes_and_world_poses() -> None:
    presenter = _presenter()
    presenter._panel_custom_widths = {"keyboard": 1.4, "menu": 1.8}
    presenter._saved_panel_layout = {
        "version": 2,
        "keyboard": {"position": [0.0, 0.0, -2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "width": 1.4},
        "menu": {"position": [0.0, 0.0, -2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "width": 1.8},
    }

    presenter._reset_tool_panel_layout_for_scene()

    assert presenter._saved_panel_layout == {}
    assert presenter._panel_custom_widths == {"keyboard": None, "menu": None}
    assert presenter._keyboard_world_position is None
    assert presenter._keyboard_world_rotation is None
    assert presenter._settings_menu_pose is None
    assert presenter._keyboard_width == pytest.approx(0.95)
    assert presenter._settings_menu_world_size == pytest.approx((0.95, 0.77))
