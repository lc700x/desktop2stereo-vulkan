from types import SimpleNamespace

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import (
    KEYBOARD_FIXED_WIDTH_METERS,
    OpenXrVulkanConfig,
    OpenXrVulkanPresenter,
)
from xr_viewer.panel_placement import panel_view_rect, recall_panel, view_rect
from xr_viewer.settings_menu import SETTINGS_MENU_WORLD_SIZE


def _pose(position):
    pose = np.eye(4)
    pose[:3, 3] = position
    return pose


@pytest.mark.parametrize(("prefer_below", "size"), [(True, (1.9, 0.55)), (False, SETTINGS_MENU_WORLD_SIZE)])
def test_generic_recall_panel_keeps_its_radius_and_avoids_an_occluder(prefer_below, size):
    head = np.eye(4)
    view = (-1.0, -0.85, 1.0, 0.85)
    screen = (-0.52, -0.33, 0.52, 0.33)
    hidden = _pose((0.0, 0.0, 3.3))
    recalled = recall_panel(head, view, hidden, size, occluder=screen, prefer_below=prefer_below)
    rect = panel_view_rect(head, recalled, size)
    assert np.linalg.norm(recalled[:3, 3]) == pytest.approx(3.3)
    assert recalled[2, 3] < 0.0
    assert view[0] < rect[0] < rect[2] < view[2]
    assert view[1] < rect[1] < rect[3] < view[3]


def test_stereo_fov_uses_the_reported_overlap():
    left = SimpleNamespace(angle_left=-0.7, angle_right=0.6, angle_down=-0.5, angle_up=0.5)
    right = SimpleNamespace(angle_left=-0.6, angle_right=0.7, angle_down=-0.55, angle_up=0.45)
    assert view_rect((left, right)) == pytest.approx(np.tan((-0.6, -0.5, 0.6, 0.45)))


def _presenter(screen):
    p = OpenXrVulkanPresenter()
    p._filament_screen = screen
    p._filament_screen_initial = screen
    p._head_position_w = np.asarray((0.0, 1.6, 0.0), dtype=np.float64)
    p._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    p._head_model_matrix = np.eye(4)
    p._head_model_matrix[:3, 3] = p._head_position_w
    p._head_fovs = (
        SimpleNamespace(angle_left=-0.8, angle_right=0.8, angle_down=-0.8, angle_up=0.8),
    ) * 2
    p._refresh_openxr_media_state = lambda **_: None
    return p


@pytest.mark.parametrize(
    "screen",
    [
        ((0.0, 1.6, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0)),
        ((4.0, 4.0, -20.0), 23.09, 12.99, (35.0, 15.0, 0.0)),
    ],
)
def test_keyboard_and_menu_keep_angular_sizes_next_to_screen(screen):
    p = _presenter(screen)
    p._dispatch_controller_shortcut("toggle_keyboard")
    keyboard_pose = p._keyboard_pose_mat4()
    view = view_rect(p._head_fovs)
    span = view[2] - view[0]
    keyboard_distance = np.linalg.norm(keyboard_pose[:3, 3] - p._head_position_w)
    keyboard_rect = panel_view_rect(p._head_panel_view_matrix(), keyboard_pose, (p._keyboard_width, p._keyboard_height))
    assert (keyboard_rect[2] - keyboard_rect[0]) / span == pytest.approx(0.512, rel=0.005)
    assert keyboard_distance == pytest.approx(p._keyboard_panel_distance)
    assert keyboard_distance >= 1.1
    assert p._keyboard_height == pytest.approx(p._keyboard_width * 384 / 1280)
    nav = p._screen_uv_to_world(0.5, -0.24)
    screen_pose = p._filament_screen_pose_mat4()
    assert keyboard_pose[1, 3] < p._head_position_w[1]
    p._open_settings_menu()
    menu_pose = p._settings_menu_matrix()
    right_edge = p._screen_uv_to_world(1.0, 0.5)
    assert np.dot(menu_pose[:3, 3] - right_edge, screen_pose[:3, 0]) > p._settings_menu_world_size[0] / 2
    menu_distance = np.linalg.norm(menu_pose[:3, 3] - p._head_position_w)
    assert p._settings_menu_world_size[0] / menu_distance == pytest.approx(span * 0.32, rel=0.005)
    assert menu_pose[1, 3] == pytest.approx(p._head_position_w[1])
    assert menu_pose[:3, 1] == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)



def test_reopening_panels_recalls_the_current_view_and_ignores_old_positions():
    p = _presenter(((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0)))
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._set_keyboard_world_position((500.0, -300.0, -700.0))
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._dispatch_controller_shortcut("toggle_keyboard")
    keyboard_pose = p._keyboard_pose_mat4()
    expected_pose = p._screen_relative_tool_pose(keyboard=True)
    keyboard_radial = keyboard_pose[:3, 3] - p._head_position_w
    expected_radial = expected_pose[:3, 3] - p._head_position_w
    assert np.linalg.norm(keyboard_radial) == pytest.approx(p._keyboard_panel_distance)
    assert keyboard_radial / np.linalg.norm(keyboard_radial) == pytest.approx(
        expected_radial / np.linalg.norm(expected_radial)
    )

    p._open_settings_menu()
    p._settings_menu.close()
    p._settings_menu_pose = ((900.0, -400.0, -500.0), (0.0, 0.0, 0.0, 1.0))
    p._open_settings_menu()
    assert p._settings_menu_matrix()[:3, 3] == pytest.approx(p._default_settings_menu_pose()[:3, 3])


def test_dragged_panel_pose_survives_close_reopen_restart_and_reset():
    screen = ((0.0, 1.6, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    p = _presenter(screen)
    saved = []
    p._on_controller_shortcut = lambda action, **kw: saved.append((action, kw)) or True
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._open_settings_menu()
    keyboard = p._keyboard_pose_mat4().copy()
    keyboard[:3, 3] += (0.35, 0.12, 0.0)
    p._set_keyboard_world_position(keyboard[:3, 3])
    p._panel_custom_widths["keyboard"] = 0.82
    p._keyboard_width = 0.82
    p._keyboard_height = 0.82 * 384 / 1280
    keyboard = p._keyboard_pose_mat4().copy()
    p._persist_panel_layout("keyboard")
    menu = p._settings_menu_matrix()
    menu[:3, 3] += (0.4, -0.1, 0.0)
    p._set_settings_menu_matrix(menu)
    p._panel_custom_widths["menu"] = 1.24
    p._settings_menu_world_size = (1.24, 1.24 * SETTINGS_MENU_WORLD_SIZE[1] / SETTINGS_MENU_WORLD_SIZE[0])
    p._persist_panel_layout("menu")
    payload = saved[-1][1]["state"]
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._close_settings_menu()
    p._open_settings_menu()
    assert p._keyboard_pose_mat4() == pytest.approx(keyboard, abs=1e-6)
    assert p._settings_menu_matrix() == pytest.approx(menu, abs=1e-6)

    restored = OpenXrVulkanPresenter(OpenXrVulkanConfig(filament_screen_states={"__panel_layout__": payload}))
    restored._filament_screen = screen
    restored._head_position_w = p._head_position_w.copy()
    restored._head_model_matrix = p._head_model_matrix.copy()
    restored._refresh_openxr_media_state = lambda **_: None
    restored._dispatch_controller_shortcut("toggle_keyboard")
    restored._open_settings_menu()
    assert restored._keyboard_pose_mat4() == pytest.approx(keyboard, abs=1e-5)
    assert restored._settings_menu_matrix() == pytest.approx(menu, abs=1e-5)
    assert restored._keyboard_width == pytest.approx(0.82)
    assert restored._settings_menu_world_size[0] == pytest.approx(1.24)
    restored._reset_all_panel_positions()
    assert not restored._saved_panel_layout
    assert restored._panel_custom_widths == {"keyboard": None, "menu": None}
    assert restored._keyboard_pose_mat4()[:3, 3] != pytest.approx(keyboard[:3, 3])


@pytest.mark.parametrize("curved", [False, True])
def test_default_settings_panel_does_not_project_over_screen(curved):
    p = _presenter(((0.0, 1.6, -3.0), 3.0, 1.6875, (0.0, 0.0, 0.0)))
    p._screen_curved = curved
    p._screen_curve_half_angle = 0.72 if curved else 0.0
    p._open_settings_menu()
    head = p._head_panel_view_matrix()
    screen_rect = panel_view_rect(head, p._filament_screen_pose_mat4(), (3.0, 1.6875))
    menu_rect = panel_view_rect(head, p._settings_menu_matrix(), p._settings_menu_world_size)
    overlap_x = max(0.0, min(menu_rect[2], screen_rect[2]) - max(menu_rect[0], screen_rect[0]))
    overlap_y = max(0.0, min(menu_rect[3], screen_rect[3]) - max(menu_rect[1], screen_rect[1]))
    assert overlap_x * overlap_y == pytest.approx(0.0)


def test_nearby_saved_settings_panel_keeps_angular_size_when_reopened_beside_distant_screen():
    p = _presenter(((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0)))
    pose = _pose((0.4, 1.6, -1.0))
    p._set_settings_menu_matrix(pose)
    p._persist_panel_layout("menu")
    distance = np.linalg.norm(pose[:3, 3] - p._head_position_w)
    p._update_tool_size_at_distance(False, distance)
    expected_size = p._settings_menu_world_size
    for _ in range(3):
        p._open_settings_menu()
        assert p._settings_menu_matrix() == pytest.approx(pose)
        assert p._settings_menu_world_size == pytest.approx(expected_size)
        p._close_settings_menu()
        # Moving the screen must not resize a previously placed settings panel.
        p._filament_screen = ((0.0, 1.6, -30.0), 30.0, 16.875, (0.0, 0.0, 0.0))
    p._settings_menu.open()
    p._recall_visible_tool_panels()
    assert p._settings_menu_world_size == pytest.approx(expected_size)


def test_keyboard_distance_controls_change_radius_without_resizing():
    p = _presenter(((0.0, 1.6, -20.0), 23.09, 12.99, (0.0, 0.0, 0.0)))
    p._dispatch_controller_shortcut("toggle_keyboard")
    old_pose = p._keyboard_pose_mat4().copy()
    old_radius = np.linalg.norm(old_pose[:3, 3] - p._head_position_w)
    old_width = p._keyboard_width
    assert old_radius == pytest.approx(p._keyboard_panel_distance)
    assert p._set_window_handle_radial_distance("keyboard", 20.0)
    assert np.linalg.norm(p._keyboard_pose_mat4()[:3, 3] - p._head_position_w) == pytest.approx(20.0)
    assert p._keyboard_width == pytest.approx(old_width)
    p._persist_panel_layout("keyboard")
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._dispatch_controller_shortcut("toggle_keyboard")
    assert p._window_handle_radial_distance("keyboard") == pytest.approx(20.0)
    assert p._keyboard_width == pytest.approx(old_width)
    p._panel_user_placed.clear()
    p._panel_restored.clear()
    data = p._saved_panel_layout["keyboard"]
    direction = np.asarray(data["position"])
    data["position"] = (direction * 2.0).tolist()
    assert p._restore_panel_layout("keyboard")
    radial = p._keyboard_pose_mat4()[:3, 3] - p._head_position_w
    assert np.linalg.norm(radial) == pytest.approx(40.0)
    assert radial / np.linalg.norm(radial) == pytest.approx(direction / np.linalg.norm(direction))


def test_legacy_panel_world_coordinates_are_removed_but_screen_state_is_preserved():
    callbacks = []
    states = {
        "Default": {"position": [0.0, 1.6, -3.0], "width": 2.4},
        "__panel_layout__": {
            "keyboard": {"position": [800.0, -400.0, -500.0], "width": 17.0},
            "menu": {"position": [1000.0, 0.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0]},
        },
    }
    p = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_screen_states=states),
        on_controller_shortcut=lambda action, **values: callbacks.append((action, values)) or True,
    )
    p._load_panel_layout()
    assert "__panel_layout__" not in p.config.filament_screen_states
    assert p.config.filament_screen_states["Default"] == states["Default"]
    assert p._keyboard_world_position is None
    assert p._settings_menu_pose is None
    assert p._keyboard_width == pytest.approx(KEYBOARD_FIXED_WIDTH_METERS)
    assert callbacks == [
        ("reset_openxr_screen_state", {"environment": "__panel_layout__"}),
    ]


def test_long_reset_restores_all_panel_positions_and_default_tool_sizes():
    p = _presenter(((0.0, 1.6, -4.0), 4.0, 2.25, (0.0, 0.0, 0.0)))
    p._filament_screen_initial = ((0.0, 1.6, -4.0), 4.0, 2.25, (0.0, 0.0, 0.0))
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._open_settings_menu()
    screen_size = p._filament_screen[1:3]
    p._filament_screen = ((3.0, 1.6, -4.0), 3.0, 1.6875, (15.0, 0.0, 0.0))
    p._set_keyboard_world_position((8.0, 8.0, 8.0))
    p._panel_custom_widths["keyboard"] = 1.8
    p._keyboard_width = 1.8
    p._keyboard_height = 1.8 * 384 / 1280
    p._panel_custom_widths["menu"] = 2.4
    p._settings_menu_world_size = (2.4, 2.4 * SETTINGS_MENU_WORLD_SIZE[1] / SETTINGS_MENU_WORLD_SIZE[0])
    p._set_settings_menu_matrix(_pose((7.0, 7.0, 7.0)))

    p._reset_all_panel_positions()

    assert np.asarray(p._filament_screen[0]) == pytest.approx((0.0, 1.6, -4.0))
    assert p._filament_screen[1:3] == pytest.approx((3.0, 1.6875))
    keyboard_pose = p._keyboard_pose_mat4()
    expected_pose = p._screen_relative_tool_pose(keyboard=True)
    keyboard_radial = keyboard_pose[:3, 3] - p._head_position_w
    expected_radial = expected_pose[:3, 3] - p._head_position_w
    assert np.linalg.norm(keyboard_radial) == pytest.approx(p._keyboard_panel_distance)
    assert keyboard_radial / np.linalg.norm(keyboard_radial) == pytest.approx(
        expected_radial / np.linalg.norm(expected_radial)
    )
    assert p._settings_menu_matrix()[:3, 3] == pytest.approx(p._default_settings_menu_pose()[:3, 3])
    assert p._keyboard_visible and p._settings_menu.visible
    assert screen_size == (4.0, 2.25)
    assert p._panel_custom_widths == {"keyboard": None, "menu": None}
    assert p._keyboard_width != pytest.approx(1.8)
    assert p._settings_menu_world_size[0] != pytest.approx(2.4)


def test_environment_or_seat_change_marks_visible_tools_for_recall():
    p = _presenter(((0.0, 1.6, -4.0), 4.0, 2.25, (0.0, 0.0, 0.0)))
    p._settings_menu.open()
    p._settings_menu_pose = ((20.0, 20.0, 20.0), (0.0, 0.0, 0.0, 1.0))
    p._keyboard_visible = True
    p._move_settings_menu_with_profile_head(np.eye(4))
    assert p._tool_panels_recall_pending
    p._head_model_matrix = np.eye(4)
    p._head_model_matrix[:3, 3] = p._head_position_w
    p._recall_visible_tool_panels()
    assert not p._tool_panels_recall_pending
    assert p._settings_menu_matrix()[:3, 3] == pytest.approx(p._default_settings_menu_pose()[:3, 3])
    keyboard_pose = p._keyboard_pose_mat4()
    expected_pose = p._screen_relative_tool_pose(keyboard=True)
    keyboard_radial = keyboard_pose[:3, 3] - p._head_position_w
    expected_radial = expected_pose[:3, 3] - p._head_position_w
    assert np.linalg.norm(keyboard_radial) == pytest.approx(p._keyboard_panel_distance)
    assert keyboard_radial / np.linalg.norm(keyboard_radial) == pytest.approx(
        expected_radial / np.linalg.norm(expected_radial)
    )
