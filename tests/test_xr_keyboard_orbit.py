from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.panel_placement import panel_view_rect
from xr_viewer.screen_handles import MOVE_HANDLE, accelerated_drag_distance


def _presenter() -> OpenXrVulkanPresenter:
    p = OpenXrVulkanPresenter()
    p._filament_screen = ((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0))
    p._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    p._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    p._head_model_matrix = np.eye(4)
    p._head_model_matrix[:3, 3] = p._head_position_w
    p._aim_mat_l = np.eye(4)
    p._aim_mat_r = np.eye(4)
    p._frame_now = 5.0
    p._screen_crop_handle_margins = lambda _panel: (8, 8)
    p._tool_quads_disabled = lambda: False
    p._window_handles_wait_for_release = False
    p._reset_controller_interaction_state = lambda **_: None
    p._persist_screen_state = lambda **_: None
    p._persist_panel_layout = lambda *_args: None
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._window_handles_wait_for_release = False
    return p


def _grab_bar(p, inputs, ray_origin):
    bar_y = -0.63 * p._keyboard_height

    def drive():
        p._controller_input = lambda hand: inputs if hand == 1 else {}
        p._controller_interaction_ray = lambda hand, **_kw: (
            ray_origin[0].copy(), np.array((0.0, 0.0, -1.0)),
        )
        p._screen_ray_hit = lambda *a, **kw: None
        p._keyboard_ray_local = lambda *a, **kw: (3.0, 0.0, bar_y)
        return p._handle_screen_window_input(allow_hover=True)

    drive()
    inputs["trigger"] = 0.9
    drive()
    assert p._window_handle_grab is not None
    assert p._window_handle_grab.keyboard
    assert p._window_handle_grab.handle == MOVE_HANDLE
    return drive


def test_keyboard_defaults_to_angular_size_below_icon_row():
    p = _presenter()
    pose = p._keyboard_pose_mat4()
    rect = panel_view_rect(p._head_panel_view_matrix(), pose, (p._keyboard_width, p._keyboard_height))
    assert rect[2] - rect[0] == pytest.approx(1.024, rel=0.005)
    assert pose[1, 3] < p._head_position_w[1] - 0.15


def test_keyboard_bottom_bar_repositions_on_sphere_and_keeps_facing_head():
    p = _presenter()
    inputs = {"trigger": 0.0}
    pose = p._keyboard_pose_mat4()
    start = pose[:3, 3].copy()
    radius = np.linalg.norm(start - p._head_position_w)
    width = p._keyboard_width
    ray_origin = [start + np.array((0.0, 0.0, 3.0))]
    drive = _grab_bar(p, inputs, ray_origin)

    step = np.array((0.45, 0.12, 0.0))
    ray_origin[0] += step
    drive()
    moved = p._keyboard_pose_mat4()
    assert p._keyboard_width == pytest.approx(width)
    pushed = radius + accelerated_drag_distance(float(np.dot(step, start - p._head_position_w) / radius))
    assert np.linalg.norm(moved[:3, 3] - p._head_position_w) == pytest.approx(pushed, abs=1e-6)
    assert np.linalg.norm(moved[:3, 3] - start) > 0.1
    toward_head = p._head_position_w - moved[:3, 3]
    assert np.dot(moved[:3, 2], toward_head) > 0.0

    inputs["trigger"] = 0.0
    drive()
    settled = p._keyboard_pose_mat4().copy()
    p._head_position_w += (1.0, 0.0, 0.0)
    assert p._keyboard_pose_mat4()[:3, 3] == pytest.approx(settled[:3, 3])
    assert p._keyboard_pose_mat4()[:3, :3] == pytest.approx(settled[:3, :3])


def test_keyboard_corners_do_not_hover_or_resize():
    p = _presenter()
    pose = p._keyboard_pose_mat4()
    p._keyboard_ray_local = lambda *_a, **_kw: (2.0, 0.60, 0.60)
    p._screen_ray_hit = lambda *a, **kw: None
    inputs = {"trigger": 0.0}
    p._controller_input = lambda hand: inputs if hand == 1 else {}
    p._controller_interaction_ray = lambda hand, **_kw: (
        np.asarray(pose[:3, 3]) + np.array((0.0, 0.0, 3.0)), np.array((0.0, 0.0, -1.0)),
    )
    width = p._keyboard_width
    assert not p._handle_screen_window_input(allow_hover=True)
    assert p._keyboard_handle_hover == ()
    inputs["trigger"] = 0.95
    assert not p._handle_screen_window_input(allow_hover=True)
    assert p._window_handle_grab is None
    assert p._keyboard_width == width


def test_keyboard_shortcut_size_and_distance_changes_are_ignored():
    p = _presenter()
    before = p._keyboard_pose_mat4().copy()
    before_width = p._keyboard_width
    p._adjust_shortcut_keyboard(10.0, 10.0)
    p._dispatch_controller_shortcut("resize_keyboard", width_delta=10.0, distance_delta=10.0)
    p._dispatch_controller_shortcut("rotate_keyboard", yaw_delta=45.0, pitch_delta=30.0)
    after = p._keyboard_pose_mat4()
    assert after == pytest.approx(before)
    assert p._keyboard_width == pytest.approx(before_width)


def test_keyboard_keeps_its_pulled_distance_and_size_after_release():
    p = _presenter()
    del p._persist_panel_layout  # use the real one, which records the placement
    inputs = {"trigger": 0.0}
    start = p._keyboard_pose_mat4()[:3, 3].copy()
    radius = np.linalg.norm(start - p._head_position_w)
    width = p._keyboard_width
    ray_origin = [start + np.array((0.0, 0.0, 3.0))]
    drive = _grab_bar(p, inputs, ray_origin)

    ray_origin[0] += np.array((0.0, 0.0, 0.15))  # pull toward the head
    drive()
    pulled = np.linalg.norm(p._keyboard_pose_mat4()[:3, 3] - p._head_position_w)
    assert pulled < radius - 0.1
    inputs["trigger"] = 0.0
    drive()

    p._restore_panel_layout("keyboard")

    assert np.linalg.norm(p._keyboard_pose_mat4()[:3, 3] - p._head_position_w) == pytest.approx(pulled)
    assert p._keyboard_width == pytest.approx(width)
