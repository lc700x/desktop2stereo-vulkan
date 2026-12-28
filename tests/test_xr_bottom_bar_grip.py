"""Regression tests for the screen and keyboard bottom-bar grab gesture."""

from __future__ import annotations

import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_handles import MOVE_HANDLE, accelerated_drag_distance


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._aim_mat_l = np.eye(4)
    presenter._aim_mat_r = np.eye(4)
    presenter._grip_mat_l = None
    presenter._grip_mat_r = None
    presenter._frame_now = 1.0
    presenter._last_frame_dt = 1.0 / 90.0
    presenter._controller_input = lambda hand: {}
    presenter._reset_controller_interaction_state = lambda **_: None
    presenter._persist_screen_state = lambda **_: None
    presenter._persist_panel_layout = lambda: None
    return presenter


def _aim_at(presenter: OpenXrVulkanPresenter, target: np.ndarray, origin: np.ndarray) -> None:
    direction = np.asarray(target, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    presenter._controller_interaction_ray = lambda hand, **_kw: (
        np.asarray(origin, dtype=np.float64).copy(),
        direction.copy(),
    )


def test_keyboard_bottom_bar_uses_grip_motion_instead_of_the_static_ray():
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible

    pose = presenter._keyboard_pose_mat4()
    normal = pose[:3, 2].copy()
    target = pose[:3, 3] + pose[:3, :3] @ np.asarray(
        (0.0, -0.63 * presenter._keyboard_height, 0.0), dtype=np.float64
    )
    origin = np.asarray((0.0, 1.2, -0.1), dtype=np.float64)
    _aim_at(presenter, target, origin)
    presenter._grip_mat_r = np.eye(4)
    presenter._grip_mat_r[:3, 3] = origin
    state = {"trigger": 0.0}
    presenter._controller_input = lambda hand: state if hand == 1 else {}

    assert not presenter._handle_screen_window_input(allow_hover=True)
    state["trigger"] = 0.95
    assert presenter._handle_screen_window_input(allow_hover=True)
    grab = presenter._window_handle_grab
    assert grab is not None
    assert grab.keyboard
    assert grab.handle == MOVE_HANDLE

    start = presenter._keyboard_pose_mat4()[:3, 3].copy()
    presenter._grip_mat_r[:3, 3] += np.asarray((0.25, 0.0, 0.0))
    assert presenter._handle_screen_window_input(allow_hover=True)
    moved = presenter._keyboard_pose_mat4()[:3, 3]
    head = presenter._head_position_w
    travel = np.linalg.norm(origin + (0.25, 0.0, 0.0) - head) - np.linalg.norm(origin - head)
    expected_radius = np.linalg.norm(start - head) + accelerated_drag_distance(float(travel))
    assert np.linalg.norm(moved - head) == pytest.approx(expected_radius, abs=1e-6)
    assert np.linalg.norm(moved - start) > 0.05


def test_screen_bottom_bar_uses_grip_motion_instead_of_the_static_ray():
    presenter = _presenter()
    target = presenter._screen_uv_to_world(0.5, -0.13)
    assert target is not None
    origin = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    _aim_at(presenter, target, origin)
    presenter._grip_mat_r = np.eye(4)
    presenter._grip_mat_r[:3, 3] = origin
    state = {"trigger": 0.0}
    presenter._controller_input = lambda hand: state if hand == 1 else {}

    assert not presenter._handle_screen_window_input(allow_hover=True)
    state["trigger"] = 0.95
    assert presenter._handle_screen_window_input(allow_hover=True)
    grab = presenter._window_handle_grab
    assert grab is not None
    assert not grab.keyboard
    assert grab.handle == MOVE_HANDLE

    start = np.asarray(presenter._filament_screen[0], dtype=np.float64)
    normal = np.asarray(presenter._filament_screen_pose_mat4()[:3, 2], dtype=np.float64)
    presenter._grip_mat_r[:3, 3] += normal * 0.20
    assert presenter._handle_screen_window_input(allow_hover=True)
    moved = np.asarray(presenter._filament_screen[0], dtype=np.float64)
    assert float(np.dot(moved - start, normal)) == pytest.approx(accelerated_drag_distance(0.20), abs=1e-6)


def test_screen_bar_is_not_captured_as_blank_crop_while_the_keyboard_is_open(monkeypatch):
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible

    target = presenter._screen_uv_to_world(0.5, -0.13)
    assert target is not None
    origin = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    _aim_at(presenter, target, origin)
    monkeypatch.setattr(
        presenter,
        "_controller_input",
        lambda hand: {"trigger": 0.95} if hand == 1 else {},
    )

    # A handle is not blank space, even when another tool panel is visible.
    assert not presenter._trigger_is_on_blank(1)
    assert not presenter._handle_blank_crop_trigger()
    assert not presenter._blank_crop_captured
