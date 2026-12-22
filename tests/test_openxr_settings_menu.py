import os
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from gui.config import discover_environment_keys, get_environment_model_entries
from gui.localization import gettext_for
from xr_viewer import desktop_settings_menu
from xr_viewer.desktop_settings_menu import DesktopOpenXrSettingsWindow
from xr_viewer.settings_menu import (
    _CONTENT_LEFT,
    _CONTENT_PANEL_LEFT,
    _CONTENT_PANEL_RIGHT,
    _CONTENT_PANEL_WIDTH,
    _CONTENT_RIGHT,
    _CONTENT_TOP,
    _CONTENT_WIDTH,
    _MENU_CONTROL_GAP,
    _MENU_GROUP_GAP,
    _MENU_GROUP_PADDING,
    _MENU_SECONDARY_BUTTON_HEIGHT,
    _MENU_SECONDARY_BUTTON_WIDTH,
    _MENU_SLIDER_ROW_STEP,
    _MENU_SLIDER_STEP_TARGET_HEIGHT,
    _MENU_TITLE_CARD_GAP,
    _MENU_TITLE_HEIGHT,
    _PAGE_CONTENT_TOP,
    _SCREEN_CONTENT_TOP,
    _SCREEN_NAV_TOP,
    _SIDEBAR_CONTROL_LEFT,
    _SIDEBAR_CONTROL_WIDTH,
    _SIDEBAR_PANEL_RIGHT,
    PICTURE_DEFAULTS,
    SETTINGS_MENU_TEXTURE_SIZE,
    SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD,
    SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD,
    MenuControl,
    OpenXrSettingsMenu,
    clamp_picture_values,
)


def test_desktop_launcher_returns_when_settings_panel_closes():
    window = DesktopOpenXrSettingsWindow.__new__(DesktopOpenXrSettingsWindow)
    window._started = threading.Event()
    window._started.set()
    window._closed = threading.Event()
    window._flet_commands = queue.Queue()
    window._icon_visible = True
    window._flet_process = type("RunningProcess", (), {"is_alive": lambda self: True})()

    assert window.set_panel_visible(True) is True
    assert window._icon_visible is False
    command, revision = window._flet_commands.get_nowait()
    assert command == "__show_flet__"
    assert revision > 0

    assert window.set_panel_visible(False) is True
    assert window._icon_visible is True
    command, revision = window._flet_commands.get_nowait()
    assert command == "__show_icon__"
    assert revision > 0

    window.toggle_icon_visibility()
    assert window._icon_visible is True
    command, revision = window._flet_commands.get_nowait()
    assert command == "__show_icon__"
    assert revision > 0


@pytest.mark.skipif(os.name != "nt", reason="Windows native window visibility")
def test_hidden_desktop_launcher_is_shown_without_activation(monkeypatch):
    class FakeFunction:
        def __init__(self, function):
            self.function = function

        def __call__(self, *args):
            return self.function(*args)

    state = {"visible": False}
    calls = []

    def show_window(hwnd, mode):
        calls.append((hwnd, mode))
        state["visible"] = True
        return False  # ShowWindow returns the previous visibility.

    user32 = SimpleNamespace(
        IsWindow=FakeFunction(lambda hwnd: hwnd == 123),
        IsWindowVisible=FakeFunction(lambda _hwnd: state["visible"]),
        ShowWindow=FakeFunction(show_window),
    )
    monkeypatch.setattr(
        desktop_settings_menu.ctypes,
        "WinDLL",
        lambda *_args, **_kwargs: user32,
    )

    assert desktop_settings_menu._ensure_windows_drawer_visible(123) is True
    assert calls == [(123, 4)]
    assert desktop_settings_menu._ensure_windows_drawer_visible(123) is True
    assert calls == [(123, 4)]
    assert desktop_settings_menu._ensure_windows_drawer_visible(999) is False


def test_picture_layout_exposes_all_planned_controls():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    keys = {control.key for control in menu.controls()}
    assert {
        "openxr_render_scale", "color_brightness", "color_contrast", "color_saturation", "color_gamma",
        "color_temperature", "color_tint", "vulkan_projection_min_lod",
        "vulkan_projection_max_lod", "vulkan_projection_mip_lod_bias",
        "vulkan_projection_rcas_sharpness",
    } <= keys


def test_media_controls_are_not_exposed_in_main_settings_menu():
    menu = OpenXrSettingsMenu()

    assert "media" not in menu.tabs
    assert menu.set_tab("media") is False
    controls = {control.key for control in menu.controls()}
    assert not any(key.startswith("media") for key in controls)


def test_screen_tab_precedes_picture_tab_in_shared_layout():
    menu = OpenXrSettingsMenu()
    tabs = [
        control.key for control in menu.controls(show_glow=True)
        if control.key.startswith("tab:")
    ]

    assert tabs == [
        "tab:screen", "tab:depth", "tab:glow", "tab:room", "tab:picture",
    ]


def test_screen_is_the_default_openxr_settings_tab():
    menu = OpenXrSettingsMenu()

    assert menu.tab == "screen"


def test_screen_rotation_actions_have_localized_ascii_labels():
    menu = OpenXrSettingsMenu()
    controls = {
        control.key: control for control in menu.controls(lang="CN")
        if control.key.startswith("screen:rotate:")
    }

    assert gettext_for("EN", controls["screen:rotate:-90"].label) == "Rotate -90"
    assert gettext_for("EN", controls["screen:rotate:+90"].label) == "Rotate +90"
    assert gettext_for("CN", controls["screen:rotate:-90"].label) == "\u5de6\u8f6c 90 \u5ea6"
    assert gettext_for("CN", controls["screen:rotate:+90"].label) == "\u53f3\u8f6c 90 \u5ea6"


def test_slider_hit_and_quantization():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    brightness = next(control for control in menu.controls() if control.key == "color_brightness")
    x0, y0, x1, y1 = brightness.rect
    control = menu.hit_test(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
    assert control is not None and control.key == "color_brightness"
    assert control.value_from_u((x0 + x1) * 0.5) == 1.1


def test_outside_click_opens_only_after_deliberate_trigger_press():
    menu = OpenXrSettingsMenu()
    light_press = SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD - 0.01
    assert menu.sample_trigger(0, light_press, outside_targets=True) is False
    assert menu.sample_trigger(0, SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD, outside_targets=True) is False
    assert menu.sample_trigger(0, SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD, outside_targets=True) is False
    assert menu.sample_trigger(0, SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD, outside_targets=True) is True
    assert menu.sample_trigger(1, SETTINGS_MENU_TRIGGER_PRESS_THRESHOLD, outside_targets=False) is False
    assert menu.sample_trigger(1, SETTINGS_MENU_TRIGGER_RELEASE_THRESHOLD, outside_targets=False) is False


def test_disabled_curve_control_does_not_hit():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    subtle = next(
        control for control in menu.controls(allow_curve=False)
        if control.key == "screen:type:subtle"
    )
    x0, y0, x1, y1 = subtle.rect
    assert menu.hit_test(
        ((x0 + x1) * 0.5, (y0 + y1) * 0.5), allow_curve=False
    ) is None


def test_min_lod_never_exceeds_max_lod():
    values = clamp_picture_values({
        "vulkan_projection_min_lod": 1.5,
        "vulkan_projection_max_lod": 0.5,
    })
    assert values["vulkan_projection_min_lod"] == 0.5


def test_tab_switch_rebuilds_page_controls():
    menu = OpenXrSettingsMenu()
    assert menu.set_tab("picture") is True
    assert menu.set_tab("screen") is True
    keys = {control.key for control in menu.controls()}
    assert {
        "screen:width", "screen:height", "screen:type:flat",
        "screen:type:subtle", "screen:type:medium", "screen:type:deep",
    } <= keys
    assert "color_brightness" not in keys


def test_depth_tab_exposes_runtime_depth_controls():
    menu = OpenXrSettingsMenu()
    assert menu.set_tab("depth") is True
    controls = {control.key: control for control in menu.controls()}
    keys = set(controls)
    assert {
        "depth_strength", "depth:toggle_stereo",
        "depth:toggle_cross_eyed", "reset:depth_stereo",
    } <= keys
    assert {controls[key].group for key in (
        "depth_strength", "depth:toggle_stereo",
        "depth:toggle_cross_eyed", "reset:depth_stereo",
    )} == {"depth_stereo"}
    assert controls["depth:toggle_stereo"].kind == "toggle"
    assert controls["depth:toggle_cross_eyed"].kind == "toggle"
    depth = next(control for control in menu.controls() if control.key == "depth_strength")
    assert (depth.minimum, depth.maximum, depth.step) == (0.0, 1.0, 0.05)


def test_glow_tab_is_visible_only_for_default_environment():
    menu = OpenXrSettingsMenu()
    assert "tab:glow" not in {control.key for control in menu.controls()}
    assert "tab:glow" in {
        control.key for control in menu.controls(show_glow=True)
    }
    menu.set_tab("glow")
    assert {
        "glow:surround", "glow:glow", "glow:veil", "glow:off",
        "glow:transparency", "reset:glow_modes", "reset:glow_transparency",
    } <= {control.key for control in menu.controls(show_glow=True)}
    transparency = next(
        control for control in menu.controls(show_glow=True)
        if control.key == "glow:transparency"
    )
    assert (
        transparency.minimum,
        transparency.maximum,
        transparency.step,
    ) == (0.0, 1.0, 0.05)
    assert not any(
        control.key.startswith("glow:") for control in menu.controls()
    )


def test_sidebar_navigation_has_fixed_aligned_targets_for_every_locale():
    menu = OpenXrSettingsMenu()
    english = [
        control for control in menu.controls(show_glow=True, lang="EN")
        if control.key.startswith("tab:")
    ]
    chinese = [
        control for control in menu.controls(show_glow=True, lang="CN")
        if control.key.startswith("tab:")
    ]
    assert len(english) == 5
    assert all(
        tuple(round(value * size) for value, size in zip(
            control.rect, SETTINGS_MENU_TEXTURE_SIZE * 2
        )) == (
            _SIDEBAR_CONTROL_LEFT,
            64 + index * 80,
            _SIDEBAR_CONTROL_LEFT + _SIDEBAR_CONTROL_WIDTH,
            128 + index * 80,
        )
        for index, control in enumerate(english)
    )
    assert all(
        (right.rect[1] - left.rect[3]) * SETTINGS_MENU_TEXTURE_SIZE[1] == pytest.approx(16)
        for left, right in zip(english, english[1:])
    )
    assert all(
        round((control.rect[2] - control.rect[0]) * SETTINGS_MENU_TEXTURE_SIZE[0]) % 8 == 0
        for control in chinese
    )
    assert {
        tuple(round(value * size) for value, size in zip(
            control.rect, SETTINGS_MENU_TEXTURE_SIZE * 2
        ))
        for control in chinese
    } == {
        tuple(round(value * size) for value, size in zip(
            control.rect, SETTINGS_MENU_TEXTURE_SIZE * 2
        ))
        for control in english
    }


def test_stop_target_is_fixed_on_every_page_and_disabled_while_stopping():
    menu = OpenXrSettingsMenu()
    for tab in menu.tabs:
        menu.set_tab(tab)
        stop = next(item for item in menu.controls(show_glow=True) if item.key == "runtime:stop")
        assert stop.label == "Stop"
        assert stop.enabled
        assert tuple(round(value * size) for value, size in zip(
            stop.rect, (1024, 832, 1024, 832)
        )) == (
            _SIDEBAR_CONTROL_LEFT, 704,
            _SIDEBAR_CONTROL_LEFT + _SIDEBAR_CONTROL_WIDTH, 768,
        )
        assert menu.hit_test(
            (
                (_SIDEBAR_CONTROL_LEFT * 2 + _SIDEBAR_CONTROL_WIDTH) / (2 * 1024),
                (704 + 768) / (2 * 832),
            ),
            show_glow=True,
        ).key == "runtime:stop"

    assert menu.set_stopping()
    stopping = next(item for item in menu.controls(show_glow=True) if item.key == "runtime:stop")
    assert stopping.label == "Stop"
    assert not stopping.enabled
    assert not menu.set_stopping()


def test_screen_layout_has_shape_and_placement_resets_in_their_cards():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    controls = {control.key: control for control in menu.controls()}
    keys = set(controls)
    assert {
        "screen:distance", "screen:rotate:-90",
        "screen:rotate:+90", "reset:screen_rotation",
    } <= keys
    assert controls["reset:screen_shape"].group == "screen_shape"
    assert controls["reset:screen_rotation"].group == "screen_rotation"
    assert controls["reset:screen_placement"].group == "screen_placement"
    height = next(control for control in menu.controls() if control.key == "screen:height")
    assert (height.minimum, height.maximum, height.step) == (-10.0, 10.0, 0.05)
    distance = controls["screen:distance"]
    assert (distance.minimum, distance.maximum, distance.step) == (0.25, 20.0, 0.05)
    rotations = [
        controls[key] for key in ("screen:rotate:-90", "screen:rotate:+90")
    ]
    assert max(control.rect[3] for control in rotations) < (
        controls["screen:width"].rect[1] - 0.05
    )


def test_custom_curve_slider_is_only_present_when_custom_is_selected():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    assert "screen:curve_half_angle_deg" not in {
        control.key for control in menu.controls()
    }

    menu.screen_curve_custom = True
    layout = menu.layout()
    controls = {control.key: control for control in layout.controls}
    slider = controls["screen:curve_half_angle_deg"]
    assert (slider.minimum, slider.maximum, slider.step) == (0.0, 90.0, 1.0)
    assert slider.group == "screen_shape"
    assert slider.rect[1] < controls["reset:screen_shape"].rect[1]
    assert controls["screen:type:custom"].group == "screen_shape"


def test_room_heading_uses_the_reduced_non_screen_content_gap():
    menu = OpenXrSettingsMenu()
    menu.room_models = (("studio", "Studio"),)
    menu.set_tab("room")
    layout = menu.layout()
    groups = {group.key: group for group in layout.groups}
    heading = groups["room_page_heading"]
    assert round(groups["room_models"].rect[1] * 832) - round(heading.rect[3] * 832) == (
        _MENU_TITLE_CARD_GAP
    )


def test_screen_rotation_buttons_align_to_slider_edges_and_have_equal_spacing():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    layout = menu.layout()
    controls = {control.key: control for control in layout.controls}
    rotations = (
        controls["screen:rotate:-90"],
        controls["screen:rotate:+90"],
    )
    shape_group = next(group for group in layout.groups if group.key == "screen_shape")
    rotation_group = next(group for group in layout.groups if group.key == "screen_rotation")
    width, height = SETTINGS_MENU_TEXTURE_SIZE

    assert tuple(control.icon for control in rotations) == (
        "rotate_left", "rotate_right",
    )
    assert tuple(control.group for control in rotations) == (
        "screen_rotation", "screen_rotation",
    )
    slider_minus = controls["step:minus:screen:width"]
    slider_plus = controls["step:plus:screen:width"]
    assert rotations[0].rect[0] == pytest.approx(slider_minus.rect[0])
    assert rotations[1].rect[2] == pytest.approx(slider_plus.rect[2])
    assert (rotations[0].rect[2] - rotations[0].rect[0]) * width == pytest.approx(
        (rotations[1].rect[2] - rotations[1].rect[0]) * width
    )
    assert (rotations[1].rect[0] - rotations[0].rect[2]) * width == pytest.approx(16)
    row_center = (rotations[0].rect[0] + rotations[1].rect[2]) * width / 2
    rotation_center = (rotation_group.rect[0] + rotation_group.rect[2]) * width / 2
    shape_bottom = shape_group.rect[3] * SETTINGS_MENU_TEXTURE_SIZE[1]
    rotation_top = rotation_group.rect[1] * SETTINGS_MENU_TEXTURE_SIZE[1]
    shape_control_bottom = controls["screen:type:deep"].rect[3] * height
    vertical_toggle = controls["screen:curve_vertical"]
    shape_reset = controls["reset:screen_shape"]
    rotation_reset = controls["reset:screen_rotation"]
    placement_group = next(
        group for group in layout.groups if group.key == "screen_placement"
    )
    assert row_center == pytest.approx(rotation_center)
    assert rotation_top - shape_bottom == pytest.approx(_MENU_CONTROL_GAP)
    assert vertical_toggle.rect[1] * height - shape_control_bottom == pytest.approx(
        _MENU_CONTROL_GAP
    )
    assert shape_reset.rect[1] * height - vertical_toggle.rect[3] * height == pytest.approx(
        _MENU_CONTROL_GAP
    )
    assert (shape_reset.rect[3] - shape_reset.rect[1]) * height == pytest.approx(
        _MENU_SECONDARY_BUTTON_HEIGHT
    )
    assert rotation_reset.group == "screen_rotation"
    assert rotation_reset.rect[1] * height - max(
        control.rect[3] * height for control in rotations
    ) == pytest.approx(_MENU_CONTROL_GAP)
    assert rotation_group.rect[3] * height - rotation_reset.rect[3] * height == pytest.approx(
        _MENU_CONTROL_GAP
    )
    assert placement_group.rect[1] * height - rotation_group.rect[3] * height == pytest.approx(
        _MENU_CONTROL_GAP
    )
    assert layout.content_viewport[3] * height == pytest.approx(784)
    assert placement_group.rect[3] * height - layout.content_viewport[3] * height == pytest.approx(
        layout.scroll_max
    )
    placement_sliders = tuple(
        controls[key] for key in (
            "screen:width", "screen:height", "screen:distance",
        )
    )
    assert tuple(
        (next_row.rect[1] - row.rect[1]) * height
        for row, next_row in zip(placement_sliders, placement_sliders[1:])
    ) == pytest.approx((_MENU_SLIDER_ROW_STEP, _MENU_SLIDER_ROW_STEP))
    placement_reset = controls["reset:screen_placement"]
    last_step = controls["step:minus:screen:distance"]
    assert placement_reset.rect[1] * height - last_step.rect[3] * height == pytest.approx(
        _MENU_CONTROL_GAP
    )
    assert (placement_reset.rect[3] - placement_reset.rect[1]) * height == pytest.approx(
        _MENU_SECONDARY_BUTTON_HEIGHT
    )
    assert gettext_for("CN", rotation_group.title) == "\u5c4f\u5e55\u65cb\u8f6c"


def test_screen_crop_section_has_independent_crop_controls_and_navigation():
    menu = OpenXrSettingsMenu()
    assert menu.screen_section == "layout"
    assert menu.set_screen_section("crop") is True
    controls = {control.key: control for control in menu.controls()}

    assert {
        "screen:section:layout", "screen:section:crop",
        "screen:auto_crop", "screen:dynamic_crop", "screen:reset_crop",
        "screen:crop_left", "screen:crop_top", "screen:crop_right", "screen:crop_bottom",
    } <= controls.keys()
    assert "screen:edit_crop" not in controls
    assert "screen:crop_enabled" not in controls
    assert controls["screen:dynamic_crop"].kind == "toggle"
    assert controls["screen:reset_crop"].group == "screen_crop"
    assert controls["screen:crop_bottom"].group == "screen_crop"
    assert (
        controls["screen:crop_left"].minimum,
        controls["screen:crop_left"].maximum,
        controls["screen:crop_left"].step,
    ) == (0.0, 90.0, 1.0)
    assert "screen:width" not in controls

    assert menu.set_screen_section("layout") is True
    assert "screen:width" in {control.key for control in menu.controls()}


def test_screen_heading_band_navigation_and_content_share_one_top_rhythm():
    menu = OpenXrSettingsMenu()
    layout = menu.layout()
    groups = {group.key: group for group in layout.groups}
    controls = {control.key: control for control in layout.controls}
    heading = groups["screen_page_heading"]
    navigation = groups["screen_navigation"]
    section_tabs = [
        controls["screen:section:layout"],
        controls["screen:section:crop"],
    ]
    type_controls = [
        controls[f"screen:type:{name}"]
        for name in ("flat", "subtle", "medium", "deep")
    ]

    def px(value):
        return round(value * 832)

    # 16 px panel inset, a 24 px heading band, one 8 px step, then the 48 px
    # section navigation, and one 16 px gutter before the scrolled content.
    assert px(heading.rect[1]) == _CONTENT_TOP == 48
    assert px(heading.rect[3]) - px(heading.rect[1]) == _MENU_TITLE_HEIGHT
    assert heading.primary
    assert px(navigation.rect[1]) - px(heading.rect[3]) == 8
    assert min(px(group.rect[1]) for group in layout.groups if not group.fixed) == 144
    assert 144 - px(navigation.rect[3]) == _MENU_GROUP_PADDING

    assert min(control.rect[1] for control in section_tabs) == pytest.approx(
        _SCREEN_NAV_TOP / 832
    )
    assert max(control.rect[3] for control in section_tabs) < min(
        control.rect[1] for control in type_controls
    )
    assert min(control.rect[1] for control in type_controls) == pytest.approx(
        (_SCREEN_CONTENT_TOP + _MENU_TITLE_HEIGHT + _MENU_TITLE_CARD_GAP
         + _MENU_GROUP_PADDING) / 832
    )
    assert min(
        right.rect[0] - left.rect[2]
        for left, right in zip(type_controls, type_controls[1:])
    ) == pytest.approx(16 / SETTINGS_MENU_TEXTURE_SIZE[0])
    rotations = [
        controls["screen:rotate:-90"],
        controls["screen:rotate:+90"],
    ]
    assert max(control.rect[3] for control in type_controls) < min(
        control.rect[1] for control in rotations
    )
    assert rotations[0].rect[2] < rotations[1].rect[0]


def test_room_tab_exposes_models_three_seats_and_live_sliders():
    menu = OpenXrSettingsMenu()
    menu.room_models = (("3d_a", "Room A"), ("3d_b", "Room B"))
    menu.set_tab("room")
    controls = {control.key: control for control in menu.controls()}
    assert {
        "room:model:3d_a", "room:model:3d_b",
        "room:seat:front", "room:seat:middle", "room:seat:back",
        "room:seat_height", "room:exposure",
        "room:toggle_screen_reflection", "reset:room_seats",
        "reset:room_scene",
    } <= controls.keys()
    assert (controls["room:seat_height"].minimum, controls["room:seat_height"].maximum) == (-3.0, 3.0)
    assert (controls["room:exposure"].minimum, controls["room:exposure"].maximum) == (-8.0, 8.0)
    assert [
        controls[f"room:seat:{seat}"].label
        for seat in ("front", "middle", "back")
    ] == ["Front", "Middle", "Back"]
    assert controls["room:toggle_screen_reflection"].kind == "toggle"


def test_room_tab_remains_available_before_an_environment_is_selected():
    menu = OpenXrSettingsMenu()

    assert "tab:room" in {control.key for control in menu.controls()}
    assert menu.set_tab("room") is True


def test_room_menu_includes_every_discovered_virtual_room():
    entries = get_environment_model_entries("EN")
    keys = tuple(key for key, _label in entries)
    expected_virtual_rooms = {
        "3d_artemis",
        "3d_bedroom",
        "3d_cinema",
        "3d_home",
        "3d_livingRoom",
        "3d_penthouse",
        "3d_theater",
    }

    assert keys == tuple(discover_environment_keys())
    assert keys[0] == "Default"
    assert expected_virtual_rooms <= set(keys)
    environments_root = (
        Path(__file__).resolve().parents[1]
        / "src" / "desktop2stereo" / "xr_viewer" / "environments"
    )
    for key in keys:
        preview_path = environments_root / key / "preview.jpg"
        assert preview_path.is_file(), key
        with Image.open(preview_path) as preview:
            assert preview.size == (640, 360), key

    menu = OpenXrSettingsMenu()
    menu.room_models = entries
    menu.set_tab("room")
    controls = menu.controls()
    room_controls = {
        control.key.removeprefix("room:model:"): control
        for control in controls
        if control.key.startswith("room:model:")
    }
    assert set(room_controls) == set(keys)
    assert all(control.label for control in room_controls.values())


def test_room_tab_keeps_three_model_rows_above_seat_and_live_controls():
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Room {index}") for index in range(15)
    )
    menu.set_tab("room")
    layout = menu.layout()
    groups = {group.key: group for group in layout.groups}
    controls = {control.key: control for control in layout.controls}
    model_bottom = max(
        control.rect[3] for key, control in controls.items()
        if key.startswith("room:model:")
    )
    seat_top = min(
        controls[f"room:seat:{seat}"].rect[1]
        for seat in ("front", "middle", "back")
    )
    reflection = controls["room:toggle_screen_reflection"]
    seat_height = controls["room:seat_height"]
    exposure = controls["room:exposure"]

    assert model_bottom < seat_top
    room_column_width = (_CONTENT_PANEL_WIDTH - _MENU_CONTROL_GAP) // 2
    room_column_content_width = room_column_width - 2 * _MENU_GROUP_PADDING
    assert reflection.rect[2] - reflection.rect[0] == pytest.approx(
        room_column_content_width / 1024
    )
    assert seat_height.rect[3] < controls["reset:room_seats"].rect[1]
    assert controls["reset:room_seats"].rect[0] < reflection.rect[0]
    assert groups["room_seats"].rect[1] == pytest.approx(
        groups["room_scene"].rect[1]
    )
    assert groups["room_seats"].rect[3] > groups["room_scene"].rect[3]
    assert reflection.rect[3] < exposure.rect[1]
    assert exposure.rect[3] < controls["reset:room_scene"].rect[1]


def test_picture_resets_are_scoped_to_quality_and_color_cards():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    control_list = menu.controls()
    controls = {control.key: control for control in control_list}
    assert all(
        control.rect[0] * SETTINGS_MENU_TEXTURE_SIZE[0] >= _CONTENT_PANEL_LEFT
        for control in control_list
        if not control.key.startswith("tab:") and control.key != "runtime:stop"
    )
    assert controls["reset:render_quality"].group == "render_quality"
    assert controls["reset:color_adjustment"].group == "color_adjustment"
    assert "section:reset_defaults" not in controls
    assert set(PICTURE_DEFAULTS) == {
        key for key, control in controls.items() if control.kind == "slider"
    }
    assert controls["openxr_render_scale"].group == "render_resolution"
    assert controls["openxr:render_auto"].group == "render_resolution"
    assert "close" not in controls


def test_picture_resolution_card_has_separate_non_overlapping_controls():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    controls = {control.key: control for control in menu.controls()}
    pixels = lambda control: tuple(round(value * size) for value, size in zip(
        control.rect, (1024, 832, 1024, 832)
    ))

    auto = pixels(controls["openxr:render_auto"])
    resolution_steps = [
        pixels(controls[key]) for key in (
            "step:minus:openxr_render_scale", "step:plus:openxr_render_scale",
        )
    ]
    resolution_group = next(
        group for group in menu.layout().groups
        if group.key == "render_resolution"
    )
    quality_group = next(
        group for group in menu.layout().groups
        if group.key == "render_quality"
    )
    resolution_group_pixels = tuple(round(value * size) for value, size in zip(
        resolution_group.rect, (1024, 832, 1024, 832)
    ))
    quality_group_pixels = tuple(round(value * size) for value, size in zip(
        quality_group.rect, (1024, 832, 1024, 832)
    ))

    assert auto[3] < min(step[1] for step in resolution_steps)
    assert max(step[3] for step in resolution_steps) < resolution_group_pixels[3]
    assert resolution_group_pixels[3] < quality_group_pixels[1]


def test_each_page_uses_the_shared_title_band_and_content_origin():
    menu = OpenXrSettingsMenu()
    for tab in menu.tabs:
        menu.set_tab(tab)
        layout = menu.layout(show_glow=True)
        content_groups = [group for group in layout.groups if not group.fixed]
        assert content_groups
        expected_top = _SCREEN_CONTENT_TOP if tab == "screen" else _PAGE_CONTENT_TOP
        assert min(round(group.rect[1] * 832) for group in content_groups) == expected_top
        heading = next(
            group for group in layout.groups
            if group.key == f"{tab}_page_heading"
        )
        assert heading.fixed
        assert heading.primary
        assert heading.title == tab.title()
        assert round(heading.rect[1] * 832) == _CONTENT_TOP
        assert round(heading.rect[3] * 832) - round(heading.rect[1] * 832) == _MENU_TITLE_HEIGHT


def test_screen_reset_stays_in_placement_card_below_secondary_navigation():
    menu = OpenXrSettingsMenu()
    controls = {control.key: control for control in menu.controls()}
    toolbar = [
        controls[key] for key in (
            "screen:section:layout", "screen:section:crop",
            "screen:section:passthrough",
        )
    ]
    boxes = [tuple(round(value * size) for value, size in zip(
        control.rect, (1024, 832, 1024, 832)
    )) for control in toolbar]
    navigation_width = (_CONTENT_WIDTH - 2 * _MENU_CONTROL_GAP) // 3
    assert boxes == [
        (
            _CONTENT_LEFT,
            _SCREEN_NAV_TOP,
            _CONTENT_LEFT + navigation_width,
            _SCREEN_NAV_TOP + 48,
        ),
        (
            _CONTENT_LEFT + navigation_width + _MENU_CONTROL_GAP,
            _SCREEN_NAV_TOP,
            _CONTENT_LEFT + 2 * navigation_width + _MENU_CONTROL_GAP,
            _SCREEN_NAV_TOP + 48,
        ),
        (
            _CONTENT_RIGHT - navigation_width,
            _SCREEN_NAV_TOP,
            _CONTENT_RIGHT,
            _SCREEN_NAV_TOP + 48,
        ),
    ]
    assert [
        right[0] - left[2]
        for left, right in zip(boxes, boxes[1:])
    ] == [_MENU_CONTROL_GAP, _MENU_CONTROL_GAP]
    assert controls["reset:screen_placement"].group == "screen_placement"
    assert controls["reset:screen_placement"].rect[1] > toolbar[-1].rect[3]


@pytest.mark.parametrize("tab", OpenXrSettingsMenu.tabs)
def test_all_page_controls_follow_the_shared_8px_grid(tab):
    menu = OpenXrSettingsMenu()
    menu.set_tab(tab)
    controls = menu.controls(show_glow=True, lang="CN")
    for control in controls:
        pixels = tuple(round(value * size) for value, size in zip(
            control.rect, (1024, 832, 1024, 832)
        ))
        # Equal columns can expose odd pixel edges when the available width is
        # divided by three or four; their gaps still follow the shared grid.
        x_pixels = (pixels[0], pixels[2])
        y_pixels = (pixels[1], pixels[3])
        allow_equal_column_rounding = control.key.startswith(
            ("room:model:", "room:seat:", "screen:type:")
        )
        assert all(
            value % 2 == 0 or allow_equal_column_rounding
            for value in x_pixels
        ), (tab, control.key, pixels)
        assert all(value % 8 == 0 for value in y_pixels), (tab, control.key, pixels)


def test_sibling_controls_keep_visible_spacing_without_overlap():
    menu = OpenXrSettingsMenu()
    menu.room_models = (("cinema", "Cinema"), ("home", "Home"))
    for tab in menu.tabs:
        menu.set_tab(tab)
        sections = ("layout", "crop", "passthrough") if tab == "screen" else (None,)
        for section in sections:
            if section is not None:
                menu.set_screen_section(section)
            layout = menu.layout(show_glow=True)
            groups_by_key = {group.key: group for group in layout.groups}
            controls_by_group: dict[str, list[MenuControl]] = {}
            for control in layout.controls:
                if control.fixed or not control.group:
                    continue
                if control.group not in groups_by_key:
                    continue
                controls_by_group.setdefault(control.group, []).append(control)

            for group_key, group_controls in controls_by_group.items():
                boxes = [
                    tuple(
                        round(value * size)
                        for value, size in zip(
                            control.rect, (1024, 832, 1024, 832)
                        )
                    )
                    for control in group_controls
                ]
                for index, first in enumerate(boxes):
                    for second in boxes[index + 1:]:
                        overlap_x = min(first[2], second[2]) - max(first[0], second[0])
                        overlap_y = min(first[3], second[3]) - max(first[1], second[1])
                        assert overlap_x <= 0 or overlap_y <= 0, (
                            tab, section, group_key, first, second
                        )
                        if overlap_y > 0:
                            horizontal_gap = max(
                                second[0] - first[2], first[0] - second[2]
                            )
                            assert horizontal_gap >= 8, (
                                tab, section, group_key, horizontal_gap, first, second
                            )
                        if overlap_x > 0:
                            vertical_gap = max(
                                second[1] - first[3], first[1] - second[3]
                            )
                            assert vertical_gap >= 8, (
                                tab, section, group_key, vertical_gap, first, second
                            )


def test_shared_page_layout_uses_groups_without_repeating_sidebar_page_titles():
    menu = OpenXrSettingsMenu()
    repeated_titles = {
        "Video appearance", "Stereo depth", "Glow effects",
        "Screen geometry", "Screen crop",
    }
    for tab in menu.tabs:
        menu.set_tab(tab)
        layout = menu.layout(show_glow=True, lang="EN")
        assert not repeated_titles.intersection(
            control.label for control in layout.controls
        )
        assert layout.groups
        for group in layout.groups:
            pixels = tuple(round(value * size) for value, size in zip(
                group.rect, (1024, 832, 1024, 832)
            ))
            x_pixels = (pixels[0], pixels[2])
            y_pixels = (pixels[1], pixels[3])
            assert all(value % 2 == 0 for value in x_pixels), (tab, group.key, pixels)
            assert all(value % 8 == 0 for value in y_pixels), (tab, group.key, pixels)


def test_layout_cache_reuses_geometry_until_a_layout_input_changes():
    menu = OpenXrSettingsMenu()
    initial = menu.layout()
    assert menu.layout() is initial

    slider_key = "screen:width"
    initial_slider = next(
        item for item in initial.controls if item.key == slider_key
    )
    minimum = menu.layout(values={slider_key: initial_slider.minimum})
    minimum_controls = {item.key: item for item in minimum.controls}
    assert minimum_controls[slider_key] is initial_slider
    assert not minimum_controls[f"step:minus:{slider_key}"].enabled

    maximum = menu.layout(values={slider_key: initial_slider.maximum})
    maximum_controls = {item.key: item for item in maximum.controls}
    assert maximum_controls[slider_key] is initial_slider
    assert maximum_controls[f"step:minus:{slider_key}"].enabled
    assert not maximum_controls[f"step:plus:{slider_key}"].enabled
    assert menu.layout(values={slider_key: initial_slider.maximum}) is maximum

    menu.set_tab("picture")
    picture = menu.layout()
    assert picture is not initial
    assert menu.layout() is picture

    menu.room_models = (("studio", "Studio"),)
    menu.set_tab("room")
    room = menu.layout()
    menu.room_models = (("studio", "Studio"), ("office", "Office"))
    assert menu.layout() is not room


def test_content_groups_share_equal_left_and_right_edges():
    assert _CONTENT_PANEL_LEFT - _SIDEBAR_PANEL_RIGHT == _MENU_GROUP_GAP
    assert _CONTENT_LEFT - _CONTENT_PANEL_LEFT == _MENU_GROUP_PADDING
    assert _CONTENT_PANEL_RIGHT - _CONTENT_RIGHT == _MENU_GROUP_PADDING

    menu = OpenXrSettingsMenu()
    for tab in menu.tabs:
        menu.set_tab(tab)
        layout = menu.layout(show_glow=True, lang="EN")
        if tab in {"picture", "room"}:
            split_groups = {group.key: group for group in layout.groups}
            if tab == "picture":
                left_key, right_key = "render_quality", "color_adjustment"
            else:
                left_key, right_key = "room_seats", "room_scene"
            left_edges = tuple(
                round(value * 1024)
                for value in split_groups[left_key].rect
            )[::2]
            right_edges = tuple(
                round(value * 1024)
                for value in split_groups[right_key].rect
            )[::2]
            gap = round(
                (split_groups[right_key].rect[0]
                 - split_groups[left_key].rect[2]) * 1024
            )
            half_width = (_CONTENT_PANEL_WIDTH - _MENU_CONTROL_GAP) // 2
            assert left_edges == (
                _CONTENT_PANEL_LEFT, _CONTENT_PANEL_LEFT + half_width,
            )
            assert right_edges == (
                _CONTENT_PANEL_LEFT + half_width + _MENU_CONTROL_GAP,
                _CONTENT_PANEL_RIGHT,
            )
            assert gap == _MENU_CONTROL_GAP
            if tab == "room" and "room_models" in split_groups:
                model_edges = tuple(
                    round(value * 1024)
                    for value in split_groups["room_models"].rect
                )[::2]
                assert model_edges == (_CONTENT_PANEL_LEFT, _CONTENT_PANEL_RIGHT)
            continue
        assert layout.groups
        for group in layout.groups:
            left, _top, right, _bottom = tuple(round(value * 1024) for value in group.rect)
            assert left == _CONTENT_PANEL_LEFT, (tab, group.key, left)
            assert right == _CONTENT_PANEL_RIGHT, (tab, group.key, right)


@pytest.mark.parametrize("model_count", (0, 1, 5, 15, 20))
def test_room_model_grid_wraps_to_three_columns_and_computes_scroll_extent(model_count):
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Environment {index}") for index in range(model_count)
    )
    menu.set_tab("room")
    layout = menu.layout()
    models = [
        item for item in layout.controls if item.key.startswith("room:model:")
    ]

    assert len(models) == model_count
    assert ("room_models" in {group.key for group in layout.groups}) == (model_count > 0)
    columns = min(3, model_count) if model_count else 0
    max_column_width = {
        1: _CONTENT_WIDTH,
        2: (_CONTENT_WIDTH - _MENU_CONTROL_GAP) // 2,
        3: (_CONTENT_WIDTH - 2 * _MENU_CONTROL_GAP) // 3,
    }.get(columns, 0)
    assert all(
        (item.rect[2] - item.rect[0]) * 1024 <= max_column_width
        for item in models
    )
    if model_count <= 1:
        assert layout.scroll_max == 0
    elif model_count <= 5:
        assert layout.scroll_max == 24
    else:
        assert layout.scroll_max > 0

    pixel_boxes = [
        tuple(round(value * size) for value, size in zip(
            item.rect, (1024, 832, 1024, 832)
        ))
        for item in models
    ]
    for index, first in enumerate(pixel_boxes):
        for second in pixel_boxes[index + 1:]:
            assert (
                first[2] <= second[0] or second[2] <= first[0]
                or first[3] <= second[1] or second[3] <= first[1]
            )


def test_room_scroll_tracks_the_content_and_clamps_at_both_ends():
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Environment {index}") for index in range(20)
    )
    menu.set_tab("room")
    before = menu.layout()
    before_y = next(
        item.rect[1] for item in before.controls if item.key == "room:seat:front"
    )

    assert menu.scroll_by_wheel_axis(-1.0, 0.05, 0.15)
    after = menu.layout()
    after_y = next(
        item.rect[1] for item in after.controls if item.key == "room:seat:front"
    )
    assert after_y < before_y
    for _ in range(100):
        menu.scroll_by_wheel_axis(-1.0, 0.1, 0.15)
    assert menu.scroll_offset == pytest.approx(menu.layout().scroll_max)
    assert menu.scroll_viewport_contains((0.5, 0.9))
    assert not menu.scroll_viewport_contains((0.1, 0.5))
    for _ in range(100):
        menu.scroll_by_wheel_axis(1.0, 0.1, 0.15)
    assert menu.scroll_offset == pytest.approx(0.0)


def test_scrolled_room_reset_buttons_remain_inside_the_viewport_and_hit_test():
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Environment {index}") for index in range(20)
    )
    menu.set_tab("room")
    menu.scroll_offset = menu.layout().scroll_max
    controls = {control.key: control for control in menu.controls()}

    for key in ("reset:room_seats", "reset:room_scene"):
        control = controls[key]
        center = (
            (control.rect[0] + control.rect[2]) * 0.5,
            (control.rect[1] + control.rect[3]) * 0.5,
        )
        assert menu.scroll_viewport_contains(center)
        assert menu.hit_test(center).key == key


@pytest.mark.parametrize(
    ("tab", "section", "reset_keys"),
    (
        ("picture", None, ("reset:render_quality", "reset:color_adjustment")),
        ("depth", None, ("reset:depth_stereo",)),
        ("glow", None, ("reset:glow_modes", "reset:glow_transparency")),
        ("room", None, ("reset:room_seats", "reset:room_scene")),
        (
            "screen", "layout",
            ("reset:screen_shape", "reset:screen_rotation", "reset:screen_placement"),
        ),
        ("screen", "crop", ("screen:reset_crop",)),
    ),
)
def test_card_resets_stay_in_their_group_and_hit_test(tab, section, reset_keys):
    menu = OpenXrSettingsMenu()
    menu.set_tab(tab)
    if section is not None:
        menu.set_screen_section(section)
    layout = menu.layout(show_glow=True)
    controls = {control.key: control for control in layout.controls}
    groups = {group.key: group for group in layout.groups}
    width, height = SETTINGS_MENU_TEXTURE_SIZE

    for key in reset_keys:
        control = controls[key]
        group = groups[control.group]
        control_box = tuple(round(value * size) for value, size in zip(
            control.rect, (width, height, width, height)
        ))
        group_box = tuple(round(value * size) for value, size in zip(
            group.rect, (width, height, width, height)
        ))
        card_top = group_box[1]
        if group.title:
            card_top += _MENU_TITLE_HEIGHT + _MENU_TITLE_CARD_GAP

        assert control_box[0] >= group_box[0] + 16
        assert control_box[2] <= group_box[2] - 16
        assert control_box[1] >= card_top + 16
        assert control_box[3] <= group_box[3] - 16
        assert group.rect[0] <= (control.rect[0] + control.rect[2]) * 0.5 <= group.rect[2]

        viewport = layout.content_viewport
        viewport_top = viewport[1] * height
        viewport_bottom = viewport[3] * height
        control_top = control.rect[1] * height
        control_bottom = control.rect[3] * height
        if control_top < viewport_top or control_bottom > viewport_bottom:
            menu.scroll_offset = min(
                layout.scroll_max,
                max(0.0, (control_top + control_bottom - viewport_top - viewport_bottom) * 0.5),
            )
        control = next(
            item for item in menu.controls(show_glow=True) if item.key == key
        )

        center = (
            (control.rect[0] + control.rect[2]) * 0.5,
            (control.rect[1] + control.rect[3]) * 0.5,
        )
        assert menu.hit_test(center, show_glow=True).key == key


def test_group_cards_use_balanced_insets_and_consistent_vertical_gaps():
    menu = OpenXrSettingsMenu()
    cases = (
        ("screen", "screen_shape", "screen_rotation", 144, 408, 424, 608, 16),
        ("screen", "screen_rotation", "screen_placement", 424, 608, 624, 1032, 16),
        ("glow", "glow_modes", "glow_transparency", 88, 368, 384, 600, 16),
    )
    for (
        tab, first_key, second_key, first_top, first_bottom,
        second_top, second_bottom, gap,
    ) in cases:
        menu.set_tab(tab)
        layout = menu.layout(show_glow=True)
        groups = {group.key: group for group in layout.groups}
        first = tuple(round(value * 832) for value in groups[first_key].rect)
        second = tuple(round(value * 832) for value in groups[second_key].rect)
        assert (first[1], first[3]) == (first_top, first_bottom)
        assert (second[1], second[3]) == (second_top, second_bottom)
        assert second[1] - first[3] == gap

    menu.set_tab("depth")
    depth_groups = {group.key: group for group in menu.layout().groups}
    assert tuple(round(value * 832) for value in depth_groups["depth_stereo"].rect)[1::2] == (
        88, 368,
    )


def test_glow_mode_resets_have_consistent_spacing_from_controls_and_card_edges():
    menu = OpenXrSettingsMenu()
    menu.set_tab("glow")
    layout = menu.layout(show_glow=True)
    groups = {group.key: group for group in layout.groups}
    controls = {control.key: control for control in layout.controls}

    def pixel_rect(rect):
        return tuple(round(value * size) for value, size in zip(
            rect,
            (SETTINGS_MENU_TEXTURE_SIZE[0], SETTINGS_MENU_TEXTURE_SIZE[1]) * 2,
        ))

    modes = [
        pixel_rect(controls[key].rect)
        for key in ("glow:surround", "glow:glow", "glow:veil", "glow:off")
    ]
    mode_reset = pixel_rect(controls["reset:glow_modes"].rect)
    mode_card = pixel_rect(groups["glow_modes"].rect)
    transparency_steps = [
        pixel_rect(controls[key].rect)
        for key in (
            "step:minus:glow:transparency",
            "step:plus:glow:transparency",
        )
    ]
    transparency_reset = pixel_rect(controls["reset:glow_transparency"].rect)
    transparency_card = pixel_rect(groups["glow_transparency"].rect)

    assert mode_reset[1] - max(rect[3] for rect in modes) == 16
    assert mode_card[3] - mode_reset[3] == 16
    assert transparency_card[1] - mode_card[3] == 16
    assert transparency_reset[1] - max(rect[3] for rect in transparency_steps) == 16
    assert transparency_card[3] - transparency_reset[3] == 16


@pytest.mark.parametrize("tab", OpenXrSettingsMenu.tabs)
def test_controls_respect_their_cards_content_safe_area(tab):
    menu = OpenXrSettingsMenu()
    menu.set_tab(tab)
    if tab == "room":
        menu.room_models = tuple(
            (f"room_{index}", f"Environment {index}") for index in range(5)
        )
    if tab == "screen":
        sections = ("layout", "crop")
    else:
        sections = (None,)

    for section in sections:
        if section is not None:
            menu.set_screen_section(section)
        layout = menu.layout(show_glow=True)
        groups = {group.key: group for group in layout.groups}
        for control in layout.controls:
            group = groups.get(control.group)
            if group is None or control.fixed:
                continue
            width, height = SETTINGS_MENU_TEXTURE_SIZE
            control_box = tuple(round(value * size) for value, size in zip(
                control.rect, (width, height, width, height)
            ))
            group_box = tuple(round(value * size) for value, size in zip(
                group.rect, (width, height, width, height)
            ))
            card_top = group_box[1]
            if group.title:
                card_top += _MENU_TITLE_HEIGHT + _MENU_TITLE_CARD_GAP

            assert control_box[0] >= group_box[0] + 16, control.key
            assert control_box[2] <= group_box[2] - 16, control.key
            assert control_box[1] >= card_top + 16, control.key
            assert control_box[3] <= group_box[3] - 16, control.key


def test_room_groups_keep_symmetric_grid_spacing_and_content_padding():
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple((f"room_{index}", f"Room {index}") for index in range(5))
    menu.set_tab("room")
    layout = menu.layout()
    groups = {group.key: group for group in layout.groups}
    controls = {control.key: control for control in layout.controls}
    models = [control for control in layout.controls if control.key.startswith("room:model:")]
    boxes = [tuple(round(value * size) for value, size in zip(
        control.rect, (1024, 832, 1024, 832)
    )) for control in models]

    column_width = (_CONTENT_WIDTH - 2 * _MENU_CONTROL_GAP) // 3
    assert [box[2] - box[0] for box in boxes if box[1] == boxes[0][1]] == [
        column_width,
        column_width,
        column_width,
    ]
    assert [
        boxes[index + 1][0] - boxes[index][2] for index in range(2)
    ] == [_MENU_CONTROL_GAP, _MENU_CONTROL_GAP]
    assert groups["room_seats"].rect[1] * 832 - groups["room_models"].rect[3] * 832 == pytest.approx(16)
    seat = controls["room:seat:front"]
    seat_group = groups["room_seats"]
    assert seat.rect[1] * 832 - (seat_group.rect[1] * 832 + 40) == pytest.approx(16)


def test_openxr_render_scale_uses_half_to_quadruple_range():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    control = next(
        item for item in menu.controls() if item.key == "openxr_render_scale"
    )
    assert (control.minimum, control.maximum, control.step) == (0.5, 4.0, 0.05)
    assert control.value_from_u(control.rect[0]) == 0.5
    assert control.value_from_u(control.rect[2]) == 4.0


def test_slider_minus_and_plus_are_independent_hit_targets():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    slider = next(
        item for item in menu.controls() if item.key == "color_brightness"
    )
    minus = next(
        item for item in menu.controls()
        if item.key == "step:minus:color_brightness"
    )
    plus = next(
        item for item in menu.controls()
        if item.key == "step:plus:color_brightness"
    )
    for expected, control in ((minus.key, minus), (plus.key, plus)):
        x0, y0, x1, y1 = control.rect
        hit = menu.hit_test(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
        assert hit is not None and hit.key == expected
        assert (x1 - x0) * SETTINGS_MENU_TEXTURE_SIZE[0] >= 48
        assert (y1 - y0) * SETTINGS_MENU_TEXTURE_SIZE[1] >= 48
    assert minus.rect[2] < slider.rect[0]
    assert plus.rect[0] > slider.rect[2]


def test_all_reset_actions_share_the_secondary_button_size():
    menu = OpenXrSettingsMenu()
    size = SETTINGS_MENU_TEXTURE_SIZE
    for tab in menu.tabs:
        menu.set_tab(tab)
        sections = ("layout", "crop") if tab == "screen" else (None,)
        for section in sections:
            if section is not None:
                menu.set_screen_section(section)
            for control in menu.controls(show_glow=True):
                if not (
                    control.key.startswith("reset:")
                    or control.key in {"screen:reset_crop", "section:reset_defaults"}
                ):
                    continue
                assert (control.rect[2] - control.rect[0]) * size[0] == pytest.approx(
                    _MENU_SECONDARY_BUTTON_WIDTH
                )
                assert (control.rect[3] - control.rect[1]) * size[1] == pytest.approx(
                    _MENU_SECONDARY_BUTTON_HEIGHT
                )


def test_scrollbar_gutter_stays_outside_cards_and_controls():
    from xr_viewer.settings_menu import (
        _MENU_SCROLLBAR_LEFT,
        _MENU_SCROLLBAR_WIDTH,
    )

    menu = OpenXrSettingsMenu()
    layout = menu.layout()
    content_groups = [group for group in layout.groups if not group.fixed]
    group_right = round(max(group.rect[2] for group in content_groups) * 1024)
    control_right = round(max(
        control.rect[2] for control in layout.controls if not control.fixed
    ) * 1024)

    assert layout.scroll_max > 0
    assert _MENU_SCROLLBAR_LEFT - group_right >= _MENU_CONTROL_GAP
    assert _MENU_SCROLLBAR_LEFT + _MENU_SCROLLBAR_WIDTH < 1024 - 24
    assert control_right <= group_right - _MENU_GROUP_PADDING


def test_every_slider_uses_a_consistent_rhythm_and_separate_icon_button_slop():
    menu = OpenXrSettingsMenu()
    for tab in menu.tabs:
        menu.set_tab(tab)
        sections = ("layout", "crop") if tab == "screen" else (None,)
        for section in sections:
            if section is not None:
                menu.set_screen_section(section)
            controls = menu.controls(show_glow=True)
            sliders_by_group = {}
            for control in controls:
                if control.kind == "slider":
                    assert (control.rect[3] - control.rect[1]) * 832 == pytest.approx(48)
                    sliders_by_group.setdefault(control.group, []).append(control)
                if control.kind == "slider_step":
                    assert (control.rect[3] - control.rect[1]) * 832 == pytest.approx(
                        _MENU_SLIDER_STEP_TARGET_HEIGHT
                    )
                    assert (control.rect[2] - control.rect[0]) * 1024 >= 48
            for sliders in sliders_by_group.values():
                sliders.sort(key=lambda item: item.rect[1])
                assert all(
                    (right.rect[1] - left.rect[1]) * 832 == pytest.approx(
                        _MENU_SLIDER_ROW_STEP
                    )
                    for left, right in zip(sliders, sliders[1:])
                )


def test_slider_step_icon_buttons_disable_at_their_value_limits():
    menu = OpenXrSettingsMenu()
    slider_key = "screen:width"
    slider = next(item for item in menu.controls() if item.key == slider_key)
    minus = next(
        item for item in menu.controls()
        if item.key == f"step:minus:{slider_key}"
    )
    plus = next(
        item for item in menu.controls()
        if item.key == f"step:plus:{slider_key}"
    )

    minimum_controls = {
        item.key: item for item in menu.controls(values={slider_key: slider.minimum})
    }
    maximum_controls = {
        item.key: item for item in menu.controls(values={slider_key: slider.maximum})
    }

    assert not minimum_controls[minus.key].enabled
    assert minimum_controls[plus.key].enabled
    assert maximum_controls[minus.key].enabled
    assert not maximum_controls[plus.key].enabled
    assert menu.hit_test(
        ((minus.rect[0] + minus.rect[2]) / 2, (minus.rect[1] + minus.rect[3]) / 2),
        values={slider_key: slider.minimum},
    ) is None


def test_vertical_curve_toggle_lives_in_screen_shape_and_is_disabled_when_flat():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")

    flat = {control.key: control for control in menu.controls(
        allow_curve=True, values={"screen:curve": False, "screen:curve_half_angle": 0.0}
    )}
    curved = {control.key: control for control in menu.controls(
        allow_curve=True, values={"screen:curve": True, "screen:curve_half_angle": 0.72}
    )}
    locked = {control.key: control for control in menu.controls(
        allow_curve=False, values={"screen:curve": True, "screen:curve_half_angle": 0.72}
    )}

    toggle = curved["screen:curve_vertical"]
    assert (toggle.label, toggle.kind, toggle.group) == (
        "Vertical", "toggle", "screen_shape",
    )
    assert toggle.enabled is True
    assert flat["screen:curve_vertical"].enabled is False
    assert locked["screen:curve_vertical"].enabled is False
    assert flat["screen:curve_vertical"].rect[1] < flat["reset:screen_shape"].rect[1]
