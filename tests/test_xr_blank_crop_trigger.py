import numpy as np
import pytest
from viewer.controller_help import get_controller_help_rows
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


@pytest.fixture
def blank_crop(monkeypatch):
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._aim_mat_r = np.eye(4)
    inputs = {"trigger": 0.0}
    hit = [1.5, 0.5]
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: inputs if hand else {})
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_a, **_kw: tuple(hit))
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _: (np.zeros(3), np.ones(3)))
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _: (8, 8))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)
    monkeypatch.setattr(presenter, "_open_settings_menu", presenter._settings_menu.open)

    def sample(time, trigger):
        inputs["trigger"] = trigger
        presenter._frame_now = float(time)
        return presenter._handle_blank_crop_trigger()

    return presenter, sample, hit


def test_short_trigger_on_blank_toggles_the_navigation_menu(blank_crop):
    presenter, sample, _ = blank_crop
    assert not presenter._navigation_open
    assert sample(1, 0.85)
    assert sample(1.3, 0.30)
    assert presenter._navigation_open
    assert not presenter._settings_menu.visible
    assert presenter._screen_crop_enabled
    assert sample(2, 0.85)
    assert sample(2.3, 0.30)
    assert not presenter._navigation_open


def test_blank_click_hides_navigation_and_open_settings_panel(blank_crop):
    presenter, sample, _ = blank_crop
    presenter._navigation_open = True
    presenter._settings_menu.open()
    assert sample(1, 0.85)
    assert sample(1.3, 0.30)
    assert not presenter._navigation_open
    assert not presenter._settings_menu.visible


def test_holding_right_trigger_toggles_crop_once_and_consumes_the_release(blank_crop):
    presenter, sample, _ = blank_crop
    presenter._set_manual_crop_edges((10.0, 0.0, 0.0, 0.0))
    assert presenter._screen_crop_enabled
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.0, 0.9, 1.0))
    assert sample(1, 0.9)
    assert sample(1.79, 0.9)
    assert presenter._screen_crop_enabled
    assert sample(1.81, 0.9)
    assert not presenter._screen_crop_enabled
    assert presenter._screen_crop_uv() == (0.0, 0.0, 1.0, 1.0)
    assert presenter._crop_wait_for_release
    assert sample(3, 0.9)
    assert sample(3.1, 0.0)
    assert not presenter._settings_menu.visible
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert not presenter._crop_wait_for_release
    assert sample(4, 0.9)
    assert sample(4.81, 0.9)
    assert presenter._screen_crop_enabled
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.0, 0.9, 1.0))
    assert sample(4.9, 0.0)
    assert not presenter._settings_menu.visible


@pytest.mark.parametrize("target", ["screen", "size", "menu", "media", "keyboard", "crop"])
def test_moving_off_blank_onto_other_targets_cancels_the_press(blank_crop, monkeypatch, target):
    presenter, sample, hit = blank_crop
    assert presenter._screen_crop_enabled
    if target == "crop":
        presenter._screen_crop_editing = True
    assert sample(1, 0.9)
    if target in {"screen", "size", "crop"}:
        hit[:] = {
            "screen": (0.5, 0.5),
            "size": (1.06, 1.06),
            "crop": (-0.06, 0.5),
        }[target]
    elif target == "menu":
        presenter._settings_menu.open()
        monkeypatch.setattr(presenter, "_settings_menu_ray_hit", lambda _hand: (0.5, 0.5))
    elif target == "media":
        presenter._media_overlay_state = {"browser_visible": True}
        monkeypatch.setattr(presenter, "_media_overlay_ray_hit", lambda *a, **kw: (0.5, 0.5))
    else:
        presenter._keyboard_visible = True
        monkeypatch.setattr(presenter, "_keyboard_ray_local", lambda *a: (2.0, 0.0, 0.0))
    assert sample(1.5, 0.9)
    assert presenter._blank_crop_started_at is None
    presenter._settings_menu.close()
    presenter._keyboard_visible = False
    presenter._media_overlay_state = {}
    hit[:] = (1.5, 0.5)
    assert sample(2.5, 0.9)
    assert sample(3, 0.0)
    assert not presenter._settings_menu.visible
    assert presenter._screen_crop_enabled


def test_original_image_move_handle_does_not_arm_blank_crop_hold(blank_crop):
    presenter, sample, hit = blank_crop
    presenter._screen_crop_enabled = False
    presenter._screen_crop_editing = False
    assert sample(1, 0.9)
    hit[:] = (0.5, -0.13)
    assert sample(1.5, 0.9)
    assert presenter._blank_crop_started_at is None


def test_holding_over_screen_then_pointing_to_blank_does_not_arm_crop(blank_crop):
    presenter, sample, hit = blank_crop
    hit[:] = (0.5, 0.5)
    assert not sample(1, 0.9)
    hit[:] = (1.5, 0.5)
    assert not sample(2, 0.9)
    assert not sample(3, 0.0)
    assert presenter._screen_crop_enabled


def test_cancelled_capture_cannot_rearm_on_focus_return_or_dual_trigger_release(blank_crop):
    presenter, sample, _ = blank_crop
    assert sample(1, 0.9)
    presenter._cancel_blank_crop_trigger()
    assert sample(2, 0.9)
    assert sample(2.1, 0.0)
    assert presenter._screen_crop_enabled
    assert not presenter._settings_menu.visible
    assert sample(3, 0.9)
    assert sample(3.81, 0.9)
    assert not presenter._screen_crop_enabled


@pytest.mark.parametrize(("lang", "hold", "crop"), [("CN", "长按 0.8s", "裁切"), ("EN", "Hold 0.8s", "crop")])
def test_both_operation_guides_list_crop_hold(lang, hold, crop):
    for rows in get_controller_help_rows(lang):
        assert any(gesture == hold and crop in action for _, gesture, action, _ in rows)


@pytest.mark.parametrize(("release_at", "on_blank", "opens"), [(1.3, True, True), (2.0, True, False), (1.3, False, False)])
def test_left_trigger_click_on_blank_toggles_the_navigation_menu(blank_crop, monkeypatch, release_at, on_blank, opens):
    presenter, _, hit = blank_crop
    presenter._aim_mat_l = np.eye(4)
    hit[:] = (1.5, 0.5) if on_blank else (0.5, 0.5)
    inputs = {"trigger": 0.0}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: {} if hand else inputs)

    def sample(time, trigger):
        inputs["trigger"] = trigger
        presenter._frame_now = float(time)
        return presenter._handle_left_blank_trigger()

    assert sample(1, 0.9) is on_blank
    assert sample(release_at, 0.0) is on_blank
    assert presenter._navigation_open is opens
    # The crop hold belongs to the right hand only.
    assert presenter._screen_crop_enabled
