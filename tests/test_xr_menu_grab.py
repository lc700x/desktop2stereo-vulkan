"""Settings-panel grip-bar drags place the panel in 6DoF space."""

from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_handles import accelerated_drag_distance


def _presenter() -> OpenXrVulkanPresenter:
    p = OpenXrVulkanPresenter()
    p._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    p._head_model_matrix = np.eye(4)
    p._head_model_matrix[:3, 3] = p._head_position_w
    p._frame_now = 1.0
    p._last_frame_dt = 1.0 / 90.0
    p._settings_menu.open()
    p._settings_menu_grip_down = [False, False]
    p._settings_menu_trigger_down = [False, False]
    p._set_settings_menu_matrix(p._default_settings_menu_pose())
    return p


def _grip(x: float, z: float) -> np.ndarray:
    grip = np.eye(4, dtype=np.float64)
    grip[:3, 3] = (x, 1.4, z)
    return grip


def test_menu_bottom_bar_grip_drag_moves_and_keeps_facing_head():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 1.13)))
    assert p._settings_menu_grab_hand == 1
    assert p._settings_menu_grab_on_bar
    start = p._settings_menu_matrix()[:3, 3].copy()

    for step in range(1, 7):
        p._grip_mat_r = _grip(0.10 + 0.05 * step, -0.60)
        p._handle_settings_menu_grip_drag(inputs, (None, None))

    pose = p._settings_menu_matrix()
    moved = pose[:3, 3]
    assert np.linalg.norm(moved - start) > 0.1
    toward_head = p._head_position_w - moved
    assert np.dot(pose[:3, 2], toward_head) > 0.0

    released = ({"grip": 0.0}, {"grip": 0.0})
    p._handle_settings_menu_grip_drag(released, (None, None))
    assert p._settings_menu_grab_hand is None
    p._close_settings_menu()
    p._open_settings_menu()
    assert p._settings_menu_matrix() == pytest.approx(pose, abs=1e-6)


def test_menu_bottom_bar_grip_drag_can_change_menu_distance():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 1.13)))
    radius = np.linalg.norm(p._settings_menu_matrix()[:3, 3] - p._head_position_w)
    for step in range(1, 7):
        p._grip_mat_r = _grip(0.10, -0.60 - step * 0.08)
        p._handle_settings_menu_grip_drag(inputs, (None, None))
    assert np.linalg.norm(p._settings_menu_matrix()[:3, 3] - p._head_position_w) > radius + 0.1


def test_menu_body_grip_can_move_the_panel_without_stick_input():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9, "joystick_x": 0.0, "joystick_y": 0.0})
    hit = (None, (0.5, 0.35))
    p._handle_settings_menu_grip_drag(inputs, hit)
    assert p._settings_menu_grab_hand == 1
    start = p._settings_menu_matrix()[:3, 3].copy()

    for step in range(1, 7):
        p._grip_mat_r = _grip(0.10 + 0.05 * step, -0.60)
        p._handle_settings_menu_grip_drag(inputs, (None, None))

    pose = p._settings_menu_matrix()
    assert np.linalg.norm(pose[:3, 3] - start) > 0.1
    assert np.dot(pose[:3, 2], p._head_position_w - pose[:3, 3]) > 0.0


def test_grip_release_clears_drag_state():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 1.13)))
    p._grip_mat_r = _grip(0.15, -0.60)
    p._handle_settings_menu_grip_drag(inputs, (None, None))
    released = ({"grip": 0.0}, {"grip": 0.0})
    p._handle_settings_menu_grip_drag(released, (None, None))
    assert p._settings_menu_grab_hand is None
    assert p._settings_menu_drag_travel == 0.0


@pytest.mark.parametrize("push", [0.2, -0.2])
def test_menu_drag_follows_the_screen_depth_curve_and_keeps_its_size(push):
    p = _presenter()
    p._grip_mat_r = _grip(0.0, -0.40)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 1.13)))
    head = p._head_position_w
    radius = np.linalg.norm(p._settings_menu_matrix()[:3, 3] - head)
    hand = np.linalg.norm(p._grip_mat_r[:3, 3] - head)
    width = p._settings_menu_world_size[0]

    p._grip_mat_r = _grip(0.0, -0.40 - push)
    for _ in range(90):  # let the pose filter settle
        p._handle_settings_menu_grip_drag(inputs, (None, None))

    travel = float(np.linalg.norm(p._grip_mat_r[:3, 3] - head) - hand)
    pose = p._settings_menu_matrix()
    expected = radius + accelerated_drag_distance(travel)
    assert np.linalg.norm(pose[:3, 3] - head) == pytest.approx(expected, abs=1e-3)
    assert abs(expected - radius) > 2.0 * abs(travel)  # amplified, not one to one
    assert np.dot(pose[:3, 2], head - pose[:3, 3]) > 0.0

    p._handle_settings_menu_grip_drag(({"grip": 0.0}, {"grip": 0.0}), (None, None))
    p._close_settings_menu()
    p._open_settings_menu()
    assert p._settings_menu_matrix()[:3, 3] == pytest.approx(pose[:3, 3], abs=1e-6)
    assert p._settings_menu_world_size[0] == pytest.approx(width)
