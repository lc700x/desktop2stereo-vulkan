"""Independent grip ownership while several panels are visible."""

from __future__ import annotations

import numpy as np
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


def _presenter() -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._grip_mat_l = np.eye(4)
    presenter._grip_mat_r = np.eye(4)
    presenter._last_frame_dt = 1.0 / 72.0
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._window_handles_wait_for_release = False
    return presenter


def test_right_stick_controls_screen_while_left_hand_grips_keyboard(monkeypatch):
    presenter = _presenter()
    presenter._kb_hover_l = 0
    presenter._kb_hover_r = None
    inputs = (
        {"grip": 0.9, "joystick_x": 0.0, "joystick_y": 0.0},
        {"grip": 0.9, "joystick_x": 0.0, "joystick_y": -1.0},
    )
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: inputs[hand])
    monkeypatch.setattr(
        presenter,
        "_screen_ray_hit_for_hand",
        lambda hand: None if hand == 0 else (0.5, 0.5),
    )
    monkeypatch.setattr(presenter, "_physical_input_has_priority", lambda: False)

    presenter._handle_vulkan_pointer_input()

    assert presenter._grip_target_l == "keyboard"
    assert presenter._grip_target_r == "screen"
    assert presenter._window_handle_distance_panel == "screen"
    assert presenter._window_handle_distance_target is not None


def test_menu_hand_does_not_steal_the_other_hands_screen_grip(monkeypatch):
    presenter = _presenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu_pose = ((0.0, 1.4, -1.1), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_cursor_hits = ((0.5, 0.5), None)
    inputs = (
        {"grip": 0.9, "joystick_x": 0.0, "joystick_y": 0.0},
        {"grip": 0.9, "joystick_x": 0.0, "joystick_y": -1.0},
    )
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: inputs[hand])
    monkeypatch.setattr(
        presenter,
        "_screen_ray_hit_for_hand",
        lambda hand: None if hand == 0 else (0.5, 0.5),
    )
    monkeypatch.setattr(presenter, "_physical_input_has_priority", lambda: False)

    presenter._handle_vulkan_pointer_input()

    assert presenter._grip_target_l is None
    assert presenter._grip_target_r == "screen"
    assert presenter._window_handle_distance_panel == "screen"
