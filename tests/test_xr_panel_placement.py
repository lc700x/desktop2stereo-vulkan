from types import SimpleNamespace

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter
from xr_viewer.panel_placement import panel_view_rect, recall_panel, view_rect
from xr_viewer.settings_menu import SETTINGS_MENU_WORLD_SIZE


def _pose(position):
    pose = np.eye(4)
    pose[:3, 3] = position
    return pose


@pytest.mark.parametrize(("prefer_below", "size"), [(True, (1.9, 0.55)), (False, SETTINGS_MENU_WORLD_SIZE)])
def test_recall_places_hidden_tools_around_screen_at_same_distance(prefer_below, size):
    head = np.eye(4)
    view = (-1.0, -0.85, 1.0, 0.85)
    screen = (-0.52, -0.33, 0.52, 0.33)
    distance = 3.3  # Both side and bottom placements fit at this radius.
    hidden = _pose((0.0, 0.0, distance))
    recalled = recall_panel(head, view, hidden, size, occluder=screen, prefer_below=prefer_below)
    x, y, z = recalled[:3, 3]
    rect = panel_view_rect(head, recalled, size)
    assert np.linalg.norm((x, y, z)) == pytest.approx(distance)
    assert z < 0.0
    if prefer_below:
        assert y < 0.0 and rect[3] < screen[1]
    else:
        assert (x > 0.0 and rect[0] > screen[2]) or (x < 0.0 and rect[2] < screen[0])
    assert view[0] < rect[0] < rect[2] < view[2]
    assert view[1] < rect[1] < rect[3] < view[3]
    assert recall_panel(head, view, recalled, size, occluder=screen, prefer_below=prefer_below) is recalled


def test_stereo_fov_uses_reported_overlap_and_keeps_partial_panel():
    left = SimpleNamespace(angle_left=-0.7, angle_right=0.6, angle_down=-0.5, angle_up=0.5)
    right = SimpleNamespace(angle_left=-0.6, angle_right=0.7, angle_down=-0.55, angle_up=0.45)
    view = view_rect((left, right))
    assert view == pytest.approx(np.tan((-0.6, -0.5, 0.6, 0.45)))
    pose = _pose((1.5, 0.0, -2.0))
    assert recall_panel(np.eye(4), view, pose, (1.0, 0.6)) is pose


def test_keyboard_and_menu_layout_round_trip_through_existing_save_callback(monkeypatch):
    writes = {}

    def save(action, *, environment, state):
        assert action == "persist_openxr_screen_state"
        writes[environment] = state
        return True

    presenter = OpenXrVulkanPresenter(on_controller_shortcut=save)
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._adjust_shortcut_keyboard(-0.4, 0.0)
    keyboard_pos = (0.2, -0.6, -2.2)
    presenter._set_keyboard_world_position(keyboard_pos)
    width = presenter._keyboard_width
    # Moving the main screen doesn't move a placed keyboard.
    presenter._filament_screen = ((3.0, 2.0, -4.0), 4.0, 2.0, (0.0, 0.0, 0.0))
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    menu_pose = ((1.12, 0.12, -2.0), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_pose = menu_pose
    presenter._close_settings_menu()

    restored = OpenXrVulkanPresenter(OpenXrVulkanConfig(filament_screen_states=writes))
    restored._head_position_w = np.zeros(3)
    restored._head_model_matrix = np.eye(4)
    restored._head_fovs = (SimpleNamespace(angle_left=-0.8, angle_right=0.8, angle_down=-0.7, angle_up=0.7),) * 2
    monkeypatch.setattr(restored, "_cancel_touch_contacts", lambda: None)
    monkeypatch.setattr(restored, "_refresh_openxr_media_state", lambda **_: None)
    restored._dispatch_controller_shortcut("toggle_keyboard")
    restored._open_settings_menu()
    assert restored._keyboard_width == pytest.approx(width)
    assert restored._keyboard_pose_mat4()[:3, 3] == pytest.approx(keyboard_pos)
    assert restored._settings_menu_pose == menu_pose


def test_initial_screen_outside_fov_is_reoriented_without_changing_size_or_roll():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.zeros(3)
    presenter._head_forward_w = np.array((0.0, 0.0, -1.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_fovs = (SimpleNamespace(angle_left=-0.7, angle_right=0.7, angle_down=-0.5, angle_up=0.5),) * 2
    # In front of the viewer but completely beyond the right edge of the frustum.
    saved = ((3.0, 0.0, -0.8), 1.2, 0.7, (0.0, 0.0, 14.0))
    recalled = presenter._screen_pose_in_front_of_head(saved)
    assert recalled[0] == pytest.approx((0.0, 0.0, -np.linalg.norm(saved[0])))
    assert recalled[1:3] == saved[1:3]
    assert recalled[3][2] == saved[3][2]
