"""Settings-panel drags orbit at a fixed head-relative distance."""

from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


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


def test_menu_grip_drag_changes_azimuth_at_a_fixed_distance():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 0.35)))
    assert p._settings_menu_grab_hand == 1
    start = p._settings_menu_matrix()[:3, 3].copy()
    radius = np.linalg.norm(start - p._head_position_w)

    for step in range(1, 7):
        p._grip_mat_r = _grip(0.10 + 0.05 * step, -0.60)
        p._handle_settings_menu_grip_drag(inputs, (None, None))

    pose = p._settings_menu_matrix()
    moved = pose[:3, 3]
    assert np.linalg.norm(moved - start) > 0.1
    assert np.linalg.norm(moved - p._head_position_w) == pytest.approx(radius, abs=1e-6)
    toward_head = p._head_position_w - moved
    assert np.dot(pose[:3, 2], toward_head) > 0.0
    assert p._settings_menu_drag_travel == pytest.approx(0.0, abs=1e-6)

    released = ({"grip": 0.0}, {"grip": 0.0})
    p._handle_settings_menu_grip_drag(released, (None, None))
    assert p._settings_menu_grab_hand is None
    assert np.linalg.norm(p._settings_menu_matrix()[:3, 3] - p._head_position_w) == pytest.approx(radius)
    p._close_settings_menu()
    p._open_settings_menu()
    assert p._settings_menu_matrix() == pytest.approx(pose, abs=1e-6)


def test_radial_controller_motion_cannot_change_menu_distance():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 0.35)))
    radius = np.linalg.norm(p._settings_menu_matrix()[:3, 3] - p._head_position_w)
    for step in range(1, 7):
        p._grip_mat_r = _grip(0.10, -0.60 - step * 0.08)
        p._handle_settings_menu_grip_drag(inputs, (None, None))
    assert np.linalg.norm(p._settings_menu_matrix()[:3, 3] - p._head_position_w) == pytest.approx(radius)


def test_grip_release_clears_drag_state():
    p = _presenter()
    p._grip_mat_r = _grip(0.10, -0.60)
    p._grip_mat_l = None
    inputs = ({"grip": 0.0}, {"grip": 0.9})
    p._handle_settings_menu_grip_drag(inputs, (None, (0.5, 0.35)))
    p._grip_mat_r = _grip(0.15, -0.60)
    p._handle_settings_menu_grip_drag(inputs, (None, None))
    released = ({"grip": 0.0}, {"grip": 0.0})
    p._handle_settings_menu_grip_drag(released, (None, None))
    assert p._settings_menu_grab_hand is None
    assert p._settings_menu_drag_travel == 0.0
