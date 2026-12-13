"""The keyboard holds its world pose while the head moves."""

from __future__ import annotations

import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    return presenter


def test_keyboard_reaims_when_the_first_real_head_pose_arrives():
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = (
        (0.0, 1.0, -2.0), 2.4, 1.35, (35.0, 20.0, 10.0)
    )
    presenter._head_position_w = None
    presenter._head_forward_w = None
    presenter._head_model_matrix = None

    # Resolve the fallback screen-facing orientation before tracking is ready.
    presenter._keyboard_pose_mat4()

    presenter._head_position_w = np.asarray((1.0, 1.2, 0.2), dtype=np.float64)
    presenter._head_forward_w = np.asarray((-0.4, 0.0, -0.9), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    pose = presenter._keyboard_pose_mat4()
    toward_head = presenter._head_position_w - pose[:3, 3]
    toward_head /= np.linalg.norm(toward_head)

    assert float(np.dot(pose[:3, 2], toward_head)) > 0.99


def test_keyboard_rotation_stays_fixed_when_the_head_turns():
    presenter = _presenter()
    start = presenter._keyboard_pose_mat4().copy()

    # Walk sideways and turn the head: a resting keyboard must not follow.
    presenter._head_position_w = np.asarray((3.0, 1.6, 1.5), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.6, 0.0, -0.8), dtype=np.float64)
    moved = presenter._keyboard_pose_mat4()

    assert moved[:3, :3] == pytest.approx(start[:3, :3], abs=1e-9)
    assert moved[:3, 3] == pytest.approx(start[:3, 3], abs=1e-9)


def test_keyboard_stays_fixed_across_many_frames():
    presenter = _presenter()
    first = presenter._keyboard_pose_mat4().copy()
    for step in range(30):
        angle = 0.05 * step
        presenter._head_position_w = np.asarray(
            (2.0 * np.sin(angle), 1.6, -2.0 + 2.0 * np.cos(angle)), dtype=np.float64
        )
        presenter._head_forward_w = np.asarray((-np.sin(angle), 0.0, -np.cos(angle)))
        pose = presenter._keyboard_pose_mat4()
        assert pose[:3, :3] == pytest.approx(first[:3, :3], abs=1e-9)
        assert pose[:3, 3] == pytest.approx(first[:3, 3], abs=1e-9)


def test_removed_keyboard_rotation_shortcut_cannot_change_placement():
    presenter = _presenter()
    before = presenter._keyboard_pose_mat4().copy()
    presenter._dispatch_controller_shortcut("rotate_keyboard", yaw_delta=15.0)
    after = presenter._keyboard_pose_mat4().copy()

    assert after[:3, :3] == pytest.approx(before[:3, :3], abs=1e-9)
    assert after[:3, 3] == pytest.approx(before[:3, 3], abs=1e-9)


def test_dragging_the_keyboard_does_not_spin_it():
    presenter = _presenter()
    before = presenter._keyboard_pose_mat4().copy()
    presenter._set_keyboard_world_position(before[:3, 3] + np.asarray((0.4, 0.2, 0.3)))
    after = presenter._keyboard_pose_mat4()

    desired = before[:3, 3] + np.asarray((0.4, 0.2, 0.3)) - presenter._head_position_w
    radial = after[:3, 3] - presenter._head_position_w
    assert np.linalg.norm(radial) == pytest.approx(presenter._keyboard_panel_distance)
    assert radial / np.linalg.norm(radial) == pytest.approx(desired / np.linalg.norm(desired))
    assert after[:3, :3] == pytest.approx(before[:3, :3], abs=1e-9)
