import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


@pytest.fixture
def menu_panel(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu_pose = ((0.0, 1.2, -1.1), (0.0, 0.0, 0.0, 1.0))
    presenter._settings_menu.open()
    presenter._frame_now = 10.0
    presenter._grip_mat_r = np.eye(4)
    buttons = {}
    aim = [0.5, 0.5]

    def controller_ray(hand):
        if hand == 0:
            return None, None
        direction = np.array((0.0, 0.0, -1.0))
        return presenter._settings_menu_point_world(tuple(aim)) - direction, direction

    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    monkeypatch.setattr(presenter, "_controller_interaction_ray", controller_ray)
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: buttons if hand == 1 else {})
    monkeypatch.setattr(presenter, "_refresh_openxr_media_state", lambda: None)
    monkeypatch.setattr(presenter, "_flush_openxr_settings_and_screen_state", lambda: None)
    return presenter, buttons, aim


def test_menu_handle_reveals_at_bottom_and_hides_away_from_edge(menu_panel):
    presenter, _, aim = menu_panel
    assert presenter._handle_settings_menu_input()
    assert presenter._settings_menu_handle_spec() is None
    aim[:] = (0.50, 0.98)
    presenter._handle_settings_menu_input()
    idle = presenter._settings_menu_handle_spec()
    assert idle is not None
    aim[1] = 1.13
    presenter._handle_settings_menu_input()
    hovered = presenter._settings_menu_handle_spec()
    assert hovered[0] == "settings_menu_handles"
    assert hovered[4] == pytest.approx(presenter._settings_menu_pose[1])
    # This fixture has no screen and no keyboard, so neither owns handles:
    # the settings panel no longer suppresses them either way.
    assert presenter._screen_exterior_handle_spec() is None
    assert presenter._keyboard_exterior_handle_spec(np.eye(4)) is None
    assert not np.array_equal(idle[1], hovered[1])
    ys, xs = np.where(hovered[1][:, :, 3] > 128)
    assert 0.48 < xs.mean() / hovered[1].shape[1] < 0.52
    assert (ys > hovered[1].shape[0] * 0.88).all()  # no corner/edge grips

    presenter._controller_input_disabled = True
    assert presenter._settings_menu_handle_spec() is None
    presenter._controller_input_disabled = False
    aim[:] = (0.5, 0.6)
    presenter._frame_now += 0.1
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_handle_spec() is not None
    presenter._frame_now += 0.2
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_handle_spec() is None


@pytest.mark.parametrize("button", ["grip", "trigger"])
def test_menu_handle_drag_keeps_menu_open_and_moves_in_depth(menu_panel, button):
    presenter, buttons, aim = menu_panel
    aim[:] = (0.50, 1.13)
    buttons[button] = 0.45
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_grab_hand is None
    buttons[button] = 0.95
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_grab_hand == 1
    assert presenter._settings_menu.active_key is None
    assert presenter._settings_menu_grab_local_uv == pytest.approx(aim)

    old_position = presenter._settings_menu_pose[0]
    delta = np.array((0.2, -0.1, -0.3))
    presenter._grip_mat_r[:3, 3] = delta
    aim[:] = (0.98, 1.5)  # drag stays captured outside the hit band
    presenter._frame_now += 1.0
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_pose[0] == pytest.approx(old_position + delta)
    assert presenter._settings_menu_handle_spec() is not None

    buttons[button] = 0.0
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_grab_hand is None
    assert presenter._settings_menu.visible
    presenter._frame_now += 0.3
    presenter._handle_settings_menu_input()
    assert presenter._settings_menu_handle_spec() is None
    buttons["trigger"] = 0.95
    presenter._handle_settings_menu_input()
    assert not presenter._settings_menu.visible  # real outside clicks still dismiss
