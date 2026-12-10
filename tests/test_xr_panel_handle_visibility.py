"""Every panel owns its handles: no other panel or menu can take them away."""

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
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 5.0
    presenter._screen_crop_editing = True
    return presenter


def test_screen_keeps_its_handles_while_the_keyboard_is_visible():
    presenter = _presenter()
    keyboard_off = presenter._screen_exterior_handle_spec()
    assert keyboard_off is not None

    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible

    # The keyboard showing must not take the screen's handles away.
    assert presenter._screen_exterior_handle_spec() is not None
    assert presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4()) is not None


def test_handles_ignore_hover_timeouts_and_the_settings_panel():
    presenter = _presenter()
    presenter._frame_now = 500.0  # far past any hover window
    assert presenter._screen_exterior_handle_spec() is not None

    presenter._settings_menu.open()
    presenter._settings_menu_pose = ((0.0, 1.2, -1.1), (0.0, 0.0, 0.0, 1.0))
    assert presenter._screen_exterior_handle_spec() is not None


def test_simultaneous_handle_layers_use_distinct_swapchain_keys():
    presenter = _presenter()
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._settings_menu.open()
    presenter._settings_menu_pose = ((0.0, 1.2, -1.1), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu_handle_until = presenter._frame_now

    screen = presenter._screen_exterior_handle_spec()
    keyboard = presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4())
    menu = presenter._settings_menu_handle_spec()

    assert screen is not None
    assert keyboard is not None
    assert menu is not None
    assert {screen[0], keyboard[0], menu[0]} == {
        "screen_crop_handles",
        "keyboard_handles",
        "settings_menu_handles",
    }


def test_handles_disappear_with_their_own_panel():
    presenter = _presenter()
    assert presenter._screen_exterior_handle_spec() is not None
    presenter._filament_screen = None
    assert presenter._screen_exterior_handle_spec() is None

    # The keyboard hides with its own flag, not because the screen is gone.
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert presenter._keyboard_visible
    assert presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4()) is not None
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    assert not presenter._keyboard_visible
    assert presenter._keyboard_exterior_handle_spec(presenter._keyboard_pose_mat4()) is None


def test_resizing_a_panel_keeps_its_marks_at_one_visual_size():
    presenter = _presenter()
    distance = 20.0
    wide = presenter._handle_stroke_scale(12.99, distance)
    narrow = presenter._handle_stroke_scale(6.50, distance)

    # Half the panel needs twice the atlas scale: the mark keeps its size.
    assert wide == pytest.approx(1.0, abs=0.01)
    assert narrow == pytest.approx(2.0, abs=0.02)
    assert 12.99 * wide == pytest.approx(6.50 * narrow, rel=0.02)
