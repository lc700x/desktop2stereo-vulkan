"""Spherical handle movement and scene-level input ownership regressions."""

import math

import numpy as np
import pytest
from xr_viewer import core_openxr_vulkan as xr_core
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.panel_placement import panel_view_rect, recall_panel
from xr_viewer.screen_handles import MOVE_HANDLE, ScreenHandleGrab


def _yaw(angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))


@pytest.mark.parametrize("keyboard", [False, True])
@pytest.mark.parametrize("angle", [-80, -45, 45, 80])
@pytest.mark.parametrize("sweep_hand", [False, True])
def test_sideways_bar_drag_preserves_head_distance(keyboard, angle, sweep_hand):
    head = np.array((0.0, 1.6, 0.0))
    start = head + (0.0, 0.0, -3.0)
    hand = head + (0.0, -0.2, -0.5)
    grab = ScreenHandleGrab(
        1, "trigger", MOVE_HANDLE, (start, 2.4, 1.35, (0.0, 0.0, 0.0)),
        hand.copy(), np.array((0.0, 0.0, -1.0)), 2.5, np.zeros(3),
        keyboard=keyboard, resize_normal=np.array((0.0, 0.0, 1.0)),
        grip_start_position=hand.copy(), grip_start_rotation=np.eye(3),
    )
    rotation = _yaw(angle)
    moved_hand = head + rotation @ (hand - head) if sweep_hand else hand
    for _ in range(4):
        result = grab.apply(
            moved_hand, rotation @ grab.direction, head,
            grip_position=moved_hand, grip_rotation=rotation,
        )
        grab.screen = result
        assert np.linalg.norm(np.asarray(result[0]) - head) == pytest.approx(3.0, abs=1e-6)
    assert abs(result[0][0]) > 1.0
    assert result[1:3] == (2.4, 1.35)


def _scene():
    p = OpenXrVulkanPresenter()
    p._head_position_w = np.array((0.0, 1.6, 0.0))
    p._head_forward_w = np.array((0.0, 0.0, -1.0))
    p._head_model_matrix = np.eye(4)
    p._filament_screen = ((0.0, 1.6, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    p._last_frame_dt = 1.0 / 90.0
    p._controller_inputs = ({}, {})
    p._controller_input = lambda hand: p._controller_inputs[hand]
    p._reset_controller_interaction_state = lambda **_: None
    p._persist_panel_layout = lambda: None
    p._persist_screen_state = lambda **_: None
    p._handle_keyboard_input = lambda: None
    p._handle_controller_shortcuts = lambda **_: None
    p._handle_controller_guide_input = lambda *_: None
    # Exercise transforms without forwarding any test events to Windows.
    p._physical_input_has_priority = lambda: True
    return p


def test_scene_dispatch_preserves_screen_grip_while_menu_is_visible():
    p = _scene()
    p._settings_menu.open()
    p._settings_menu_pose = ((-1.2, 1.6, -1.0), (0.0, 0.0, 0.0, 1.0))
    p._settings_menu_ray_hit = lambda hand: None
    p._controller_inputs = ({}, {"grip": 0.9, "joystick_y": -1.0})
    p._screen_ray_hit_for_hand = lambda hand: (0.5, 0.5) if hand else None
    before = np.array(p._filament_screen[0])
    for _ in range(40):
        p._frame_now += p._last_frame_dt
        p._handle_controller_scene_input()
    assert p._settings_menu.visible
    assert p._grip_target_r == "screen"
    assert np.linalg.norm(np.array(p._filament_screen[0]) - before) > 0.05


def test_two_grips_can_move_different_objects_without_thumbstick():
    p = _scene()
    p._dispatch_controller_shortcut("toggle_keyboard")
    p._grip_mat_l = np.eye(4)
    p._grip_mat_r = np.eye(4)
    p._kb_hover_l = 0
    p._controller_inputs = ({"grip": 0.9}, {"grip": 0.9})
    p._hand_keyboard_hit = lambda hand: hand == 0
    p._screen_ray_hit_for_hand = lambda hand: (0.5, 0.5) if hand else None
    p._screen_hit_world_for_hand = lambda hand: np.array(p._filament_screen[0]) + (0.0, 0.0, 0.0)
    local = [0.0]
    p._controller_interaction_ray = lambda hand, **_: (np.array((local[0], 1.0, 0.0)), np.array((0., 0., -1.)))
    p._handle_vulkan_pointer_input()
    assert (p._grip_target_l, p._grip_target_r) == ("keyboard", "screen")
    start = p._keyboard_pose_mat4()[:3, 3].copy()
    local[0] = 0.15
    p._handle_vulkan_pointer_input()
    assert np.linalg.norm(p._keyboard_pose_mat4()[:3, 3] - start) > 0.05


def test_opening_menu_does_not_turn_an_already_held_trigger_into_dismiss():
    p = _scene()
    p._controller_inputs = ({"trigger": 0.95}, {})
    p._settings_menu_ray_hit = lambda hand: None
    p._open_settings_menu()
    assert p._settings_menu.visible
    p._handle_settings_menu_input()
    assert p._settings_menu.visible
    p._controller_inputs = ({"trigger": 0.0}, {})
    p._handle_settings_menu_input()
    p._controller_inputs = ({"trigger": 0.95}, {})
    p._handle_settings_menu_input()
    assert not p._settings_menu.visible


def test_reopening_settings_recalls_a_panel_with_only_a_sliver_visible():
    head = np.eye(4)
    pose = np.eye(4)
    pose[:3, 3] = (-1.2, 0.0, -1.0)
    size = (0.95, 0.77)
    result = recall_panel(head, (-0.84, -1.0, 0.84, 1.0), pose, size, min_visible_fraction=0.9)
    rect = panel_view_rect(head, result, size)
    assert result is not pose
    assert -0.84 <= rect[0] < rect[2] <= 0.84
    assert np.linalg.norm(result[:3, 3]) == pytest.approx(np.linalg.norm(pose[:3, 3]))


def test_scene_reset_releases_virtual_keys_without_interrupting_input(monkeypatch):
    p = OpenXrVulkanPresenter()
    events = []
    monkeypatch.setattr(xr_core.ctypes.windll.user32, "keybd_event", lambda *args: events.append(args))
    monkeypatch.setattr(xr_core, "_physical_key_down", lambda key: False)
    p._kb_held_mods_r = (True, False, False, False, 0x41)
    p._reset_controller_interaction_state(desktop_only=True)
    assert [(event[0], event[2]) for event in events] == [(0x41, 0x0002), (0x10, 0x0002)]
    assert p._kb_held_mods_r is None
