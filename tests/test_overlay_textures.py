from __future__ import annotations

import numpy as np
import pytest
from gui.localization import MESSAGE_CATALOGS, gettext_for, normalize_locale
from PIL import Image, ImageDraw
from xr_viewer.overlay_textures import (
    _fit_overlay_font,
    build_controller_callout_rgba,
    build_screen_adjust_osd_rgba,
    build_screen_preset_osd_rgba,
    build_settings_menu_rgba,
    load_overlay_font,
)
from xr_viewer.settings_menu import (
    _CONTENT_LEFT,
    _CONTENT_PANEL_LEFT,
    _CONTENT_RIGHT,
    _CONTENT_WIDTH,
    _MENU_CONTROL_GAP,
    _MENU_SCROLLBAR_LEFT,
    _MENU_SCROLLBAR_WIDTH,
    _MENU_SLIDER_LABEL_OFFSET,
    _SCREEN_LAYOUT_CONTENT_BOTTOM,
    OPENXR_MENU_COLORS,
    SETTINGS_MENU_TEXTURE_SIZE,
    OpenXrSettingsMenu,
)


def _token_rgb(name):
    value = OPENXR_MENU_COLORS[name].lstrip("#")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def _token_rgba(name, alpha=255):
    return _token_rgb(name) + (alpha,)


def _composite_rgba(foreground, background):
    source_alpha = foreground[3] / 255.0
    background_alpha = background[3] / 255.0
    output_alpha = source_alpha + background_alpha * (1.0 - source_alpha)
    if output_alpha <= 0.0:
        return 0, 0, 0, 0
    channels = tuple(
        round(
            (
                foreground[index] * source_alpha
                + background[index] * background_alpha * (1.0 - source_alpha)
            )
            / output_alpha
        )
        for index in range(3)
    )
    return channels + (round(output_alpha * 255.0),)


def test_openxr_settings_menu_text_uses_every_gui_locale_catalog():
    keys = (
        "Picture", "Depth", "Glow", "Room", "Screen",
        "Surround Glow", "Veil", "OFF", "Glow effects",
        "Screen reflection light", "Reset picture", "Reset depth",
        "Reset placement",
        "B button", "Hold: show operation guide",
    )
    for locale, catalog in MESSAGE_CATALOGS.items():
        assert all(key in catalog for key in keys), locale
        assert all(gettext_for(locale, key) == catalog[key] for key in keys)
    assert normalize_locale("zh-CN") == "CN"
    for catalog in MESSAGE_CATALOGS.values():
        assert {"Stop", "Stopping...", "Stopped"} <= catalog.keys()


def test_settings_menu_uses_inter_without_changing_other_overlay_fonts():
    draw = ImageDraw.Draw(Image.new("RGBA", (256, 64)))
    font = _fit_overlay_font(draw, "Quest", 18, 256, prefer_cjk=False, bold=True)

    assert font.path.endswith("InterVariable.ttf")
    assert _fit_overlay_font(draw, "Quest", 18, 256, prefer_cjk=False, bold=True) is font
    other_font = load_overlay_font(18, bold=True)
    assert not str(getattr(other_font, "path", "")).endswith("InterVariable.ttf")


def test_screen_rotation_buttons_render_direction_icons_with_their_labels():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    rgba = build_settings_menu_rgba(menu, {})
    controls = {control.key: control for control in menu.controls()}
    text_color = np.asarray(_token_rgb("text_primary"), dtype=np.float32)
    background_color = np.asarray(
        _token_rgb("surface_container_high"), dtype=np.float32
    )
    icon_regions = []
    probe_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    for key in ("screen:rotate:-90", "screen:rotate:+90"):
        x0, y0, x1, y1 = tuple(
            int(round(value * size))
            for value, size in zip(
                controls[key].rect,
                (rgba.shape[1], rgba.shape[0], rgba.shape[1], rgba.shape[0]),
            )
        )
        center_y = (y0 + y1) // 2
        control = controls[key]
        label = gettext_for("EN", control.label)
        icon_font = load_overlay_font(24)
        icon = "\u21ba" if control.icon == "rotate_left" else "\u21bb"
        icon_box = probe_draw.textbbox((0, 0), icon, font=icon_font)
        glyph_width = icon_box[2] - icon_box[0]
        label_font = _fit_overlay_font(
            probe_draw, label, 18, x1 - x0 - 48,
            prefer_cjk=False, minimum=18,
        )
        label_box = probe_draw.textbbox((0, 0), label, font=label_font)
        group_width = 24 + 8 + label_box[2] - label_box[0]
        group_left = (x0 + x1 - group_width) / 2
        icon_left = group_left + (24 - glyph_width) / 2 - icon_box[0]
        icon_region = rgba[
            center_y - 14:center_y + 14,
            int(round(icon_left - 4)):int(round(icon_left + glyph_width + 4)),
            :3,
        ]
        pixels = icon_region.astype(np.float32)
        nearer_to_glyph = (
            np.linalg.norm(pixels - text_color, axis=2)
            < np.linalg.norm(pixels - background_color, axis=2)
        )
        assert np.count_nonzero(nearer_to_glyph) >= 50
        icon_regions.append(icon_region.copy())

    assert not np.array_equal(icon_regions[0], icon_regions[1])


def test_menu_cursor_position_is_not_rasterized_into_the_full_panel_texture():
    menu = OpenXrSettingsMenu()
    first = build_settings_menu_rgba(menu, {}, cursor_uv=(0.2, 0.3))
    second = build_settings_menu_rgba(menu, {}, cursor_uv=(0.8, 0.7))

    assert np.array_equal(first, second)


@pytest.mark.parametrize("locale", tuple(MESSAGE_CATALOGS))
@pytest.mark.parametrize("size", ((1024, 768), (2048, 1536)))
def test_controller_callout_copy_is_localized_and_fits_inside_its_box(locale, size):
    rgba = build_controller_callout_rgba(lang=locale, size=size)
    width, height = size
    scale_x, scale_y = width / 1024, height / 768
    body_top = int(260 * scale_y)
    body_bottom = int(310 * scale_y)
    box_right = int(950 * scale_x)

    assert rgba.shape == (height, width, 4)
    assert not np.any(rgba[body_top:body_bottom, box_right + 1:, 3])


def test_settings_menu_canvas_has_room_below_bottom_controls():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    rgba = build_settings_menu_rgba(menu, {}, lang="CN")
    assert rgba.shape[:2] == (
        SETTINGS_MENU_TEXTURE_SIZE[1], SETTINGS_MENU_TEXTURE_SIZE[0]
    )
    controls = {control.key: control for control in menu.controls()}
    assert controls["reset:screen_placement"].group == "screen_placement"
    stop = controls["runtime:stop"]
    assert int(stop.rect[3] * rgba.shape[0]) == 768
    layout = menu.layout()
    group_bottom = max(
        group.rect[3] * rgba.shape[0]
        for group in layout.groups
        if not group.fixed
    )
    assert _SCREEN_LAYOUT_CONTENT_BOTTOM == 784
    assert group_bottom - layout.content_viewport[3] * rgba.shape[0] == pytest.approx(
        layout.scroll_max
    )
    assert layout.scroll_max > 0


def test_settings_menu_shows_a_right_scrollbar_only_when_content_overflows():
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Environment {index}") for index in range(20)
    )
    menu.set_tab("room")
    layout = menu.layout()
    viewport = tuple(round(value * size) for value, size in zip(
        layout.content_viewport, (1024, 832, 1024, 832)
    ))
    scrollbar_x = _MENU_SCROLLBAR_LEFT + _MENU_SCROLLBAR_WIDTH // 2
    track_top = viewport[1] + 8
    track_bottom = viewport[3] - 8
    at_top = build_settings_menu_rgba(menu, {})

    assert tuple(at_top[track_top + 20, scrollbar_x, :3]) == _token_rgb("text_secondary")
    assert tuple(at_top[track_bottom - 8, scrollbar_x, :3]) == _token_rgb("surface_container_high")

    menu.scroll_offset = layout.scroll_max
    at_bottom = build_settings_menu_rgba(menu, {})
    assert tuple(at_bottom[track_top + 20, scrollbar_x, :3]) == _token_rgb("surface_container_high")
    assert tuple(at_bottom[track_bottom - 8, scrollbar_x, :3]) == _token_rgb("text_secondary")

    menu = OpenXrSettingsMenu()
    menu.set_tab("room")
    no_overflow = build_settings_menu_rgba(menu, {})
    no_overflow_track = no_overflow[
        track_top:track_bottom,
        _MENU_SCROLLBAR_LEFT:_MENU_SCROLLBAR_LEFT + _MENU_SCROLLBAR_WIDTH,
        :3,
    ]
    assert not np.any(np.all(no_overflow_track == _token_rgb("text_secondary"), axis=2))


def test_settings_menu_omits_the_global_title_and_left_aligns_section_headings():
    menu = OpenXrSettingsMenu()
    rgba = build_settings_menu_rgba(menu, {})

    shell = _token_rgba("surface", 250)
    assert tuple(rgba[20, SETTINGS_MENU_TEXTURE_SIZE[0] // 2]) == shell
    title_pixels = rgba[48:96, _CONTENT_PANEL_LEFT:_CONTENT_PANEL_LEFT + 240, :3]
    title_mask = np.all(title_pixels == _token_rgb("text_primary"), axis=2)
    xs = np.where(title_mask.any(axis=0))[0]
    assert xs.size
    assert 15 <= xs.min() <= 19
    assert xs.max() < 210


@pytest.mark.parametrize(
    ("tab", "screen_section", "show_glow"),
    (
        ("picture", "layout", False),
        ("depth", "layout", False),
        ("glow", "layout", True),
        ("room", "layout", False),
        ("screen", "layout", False),
        ("screen", "crop", False),
    ),
)
def test_each_settings_group_heading_aligns_to_its_own_card(
    tab, screen_section, show_glow,
):
    menu = OpenXrSettingsMenu()
    menu.room_models = (("studio", "Studio"), ("office", "Office"))
    menu.set_tab(tab)
    if screen_section != "layout":
        menu.set_screen_section(screen_section)
    values = {"show_glow_tab": show_glow}
    layout = menu.layout(show_glow=show_glow, lang="EN", values=values)
    rgba = build_settings_menu_rgba(menu, values, lang="EN")
    muted = _token_rgb("text_secondary")
    shell = _token_rgba("surface", 250)
    card = _composite_rgba(
        _token_rgba("surface_container", 232), shell
    )
    titled_groups = [group for group in layout.groups if group.title]

    assert titled_groups
    assert all(group.title != "OpenXR Settings" for group in titled_groups)
    for group in titled_groups:
        x0, y0, x1, y1 = tuple(
            round(value * size)
            for value, size in zip(group.rect, (1024, 832, 1024, 832))
        )
        title_area = rgba[y0:y0 + 36, x0:x1, :3]
        title_colour = _token_rgb("text_primary") if group.primary else muted
        title_mask = np.all(title_area == title_colour, axis=2)
        ys, xs = np.where(title_mask)
        assert xs.size, (tab, group.key, group.title)
        assert 15 <= xs.min() <= 19, (tab, group.key, group.title, int(xs.min()))
        assert y0 <= y0 + int(ys.min()) < y0 + 24
        if not group.fixed:
            center_x = (x0 + x1) // 2
            assert tuple(rgba[y0 + 36, center_x]) == shell
            assert tuple(rgba[y0 + 41, center_x]) == card


def test_settings_menu_content_card_has_balanced_bottom_inset():
    menu = OpenXrSettingsMenu()
    rgba = build_settings_menu_rgba(menu, {})
    center_x = SETTINGS_MENU_TEXTURE_SIZE[0] // 2
    height = SETTINGS_MENU_TEXTURE_SIZE[1]

    assert tuple(rgba[height - 37, center_x]) == _token_rgba("surface", 250)
    assert tuple(rgba[height - 25, center_x]) == _token_rgba("surface", 250)


def test_screen_subsections_use_navigation_rail_glass_states():
    menu = OpenXrSettingsMenu()
    rgba = build_settings_menu_rgba(menu, {})

    controls = {control.key: control for control in menu.controls()}
    layout_x = round(
        (controls["screen:section:layout"].rect[0]
         + controls["screen:section:layout"].rect[2]) * 512
    )
    crop_x = round(
        (controls["screen:section:crop"].rect[0]
         + controls["screen:section:crop"].rect[2]) * 512
    )
    assert tuple(rgba[88, layout_x]) == _token_rgba("selection_container")
    assert tuple(rgba[88, crop_x]) == _token_rgba("surface", 244)
    assert tuple(rgba[120, layout_x]) == _token_rgba("selection_container")
    assert tuple(rgba[120, crop_x]) == _token_rgba("surface", 244)


def test_settings_menu_shell_has_equal_texture_edge_margins():
    menu = OpenXrSettingsMenu()
    rgba = build_settings_menu_rgba(menu, {})
    shell = _token_rgba("surface", 250)
    transparent = (0, 0, 0, 0)
    edge_x = 20
    center_x = 636
    center_y = SETTINGS_MENU_TEXTURE_SIZE[1] // 2
    assert tuple(rgba[100, edge_x]) == shell
    assert tuple(rgba[110, edge_x]) == shell
    assert tuple(rgba[115, edge_x]) == shell
    assert tuple(rgba[15, edge_x]) == transparent
    assert tuple(rgba[center_y, 20]) == shell
    assert tuple(rgba[center_y, 15]) == transparent
    assert tuple(rgba[811, center_x]) == shell
    assert tuple(rgba[813, center_x]) == _token_rgba("primary_hover", 224)
    assert tuple(rgba[816, center_x]) == (0, 0, 0, 72)
    assert tuple(rgba[821, center_x]) == transparent
    assert tuple(rgba[center_y, 1003]) == shell
    assert tuple(rgba[center_y, 1005]) == _token_rgba("primary_hover", 224)
    assert tuple(rgba[center_y, 1008]) == (0, 0, 0, 72)
    assert tuple(rgba[center_y, 1011]) == transparent


@pytest.mark.parametrize("tab", OpenXrSettingsMenu.tabs)
def test_settings_menu_has_no_decorative_borders_or_dividers(tab) -> None:
    menu = OpenXrSettingsMenu()
    menu.room_models = tuple(
        (f"room_{index}", f"Room {index}") for index in range(15)
    )
    menu.set_tab(tab)
    rgba = build_settings_menu_rgba(menu, {}, lang="EN")
    outline = tuple(
        int(OPENXR_MENU_COLORS["outline"][index:index + 2], 16)
        for index in (1, 3, 5)
    )
    assert not np.any(np.all(rgba[:, :, :3] == outline, axis=2))


def test_openxr_settings_menu_text_is_centered_and_active_selection_has_no_underline():
    menu = OpenXrSettingsMenu()
    rgba = build_settings_menu_rgba(menu, {}, lang="EN")

    def visible_text_center(color, box):
        x0, y0, x1, y1 = box
        region = rgba[y0:y1, x0:x1, :3]
        mask = np.all(region == color, axis=2)
        ys, xs = np.where(mask)
        assert xs.size
        return (xs.min() + xs.max()) / 2 + x0

    text_primary = _token_rgb("text_primary")
    selection_text = _token_rgb("selection_text")
    assert visible_text_center(selection_text, (100, 64, 232, 128)) == pytest.approx(130, abs=6)
    assert tuple(rgba[72, 56, :3]) == _token_rgb("primary")

    controls = {control.key: control for control in menu.controls()}
    minus = controls["step:minus:screen:width"]
    plus = controls["step:plus:screen:width"]
    text_left = max(_CONTENT_LEFT, round(minus.rect[0] * rgba.shape[1]))
    text_right = min(_CONTENT_RIGHT, round(plus.rect[2] * rgba.shape[1]))
    slider = controls["screen:width"]
    slider_center_y = round(
        (slider.rect[1] + slider.rect[3]) * rgba.shape[0] / 2
    )
    label_top = slider_center_y - _MENU_SLIDER_LABEL_OFFSET
    text_region = rgba[label_top:label_top + 24, text_left:text_right, :3]
    text_mask = np.any(
        np.all(text_region == text_primary, axis=2)
        | np.all(text_region == _token_rgb("text_secondary"), axis=2),
        axis=0,
    )
    text_x = np.where(text_mask)[0]
    assert text_x.size
    slider_text_center = (text_x.min() + text_x.max()) / 2 + text_left
    assert slider_text_center == pytest.approx((text_left + text_right) / 2, abs=4)

    flat = next(control for control in menu.controls() if control.key == "screen:type:flat")
    center_x = round((flat.rect[0] + flat.rect[2]) * 0.5 * rgba.shape[1])
    bottom_y = round(flat.rect[3] * rgba.shape[0]) - 2
    below_y = round(flat.rect[3] * rgba.shape[0]) + 8
    assert tuple(rgba[bottom_y, center_x]) == _token_rgba("primary")
    assert tuple(rgba[below_y, center_x]) == _composite_rgba(
        _token_rgba("surface_container", 232),
        _token_rgba("surface", 250),
    )
    stop = controls["runtime:stop"]
    stop_box = tuple(round(value * size) for value, size in zip(
        stop.rect, (rgba.shape[1], rgba.shape[0], rgba.shape[1], rgba.shape[0])
    ))
    stop_region = rgba[stop_box[1]:stop_box[3], stop_box[0]:stop_box[2], :3]
    assert tuple(rgba[stop_box[1] + 10, (stop_box[0] + stop_box[2]) // 2]) == _token_rgba("destructive")
    assert np.any(np.all(stop_region == _token_rgb("destructive_text"), axis=2))


def test_room_cards_render_real_environment_previews():
    menu = OpenXrSettingsMenu()
    menu.room_models = (
        ("3d_cinema", "3D Cinema"),
        ("hdr_universe", "HDR Universe"),
    )
    menu.set_tab("room")
    values = {
        "show_glow_tab": True,
        "room:model": "3d_cinema",
    }
    rgba = build_settings_menu_rgba(menu, values, lang="EN")
    controls = {
        control.key: control
        for control in menu.controls(show_glow=True, values=values)
        if control.key.startswith("room:model:")
    }

    assert set(controls) == {"room:model:3d_cinema", "room:model:hdr_universe"}
    for control in controls.values():
        x0, y0, x1, y1 = tuple(
            round(value * size)
            for value, size in zip(
                control.rect, (1024, 832, 1024, 832)
            )
        )
        preview = rgba[y0 + 8:y1 - 48, x0 + 8:x1 - 8, :3]
        assert preview.std() > 8.0
        assert len(np.unique(preview.reshape(-1, 3), axis=0)) >= 256


def test_selected_settings_tab_icon_uses_maximum_contrast_white():
    menu = OpenXrSettingsMenu()
    tab = next(control for control in menu.controls() if control.key == "tab:screen")
    rgba = build_settings_menu_rgba(menu, {}, lang="EN")
    x0, y0, _x1, _y1 = tuple(
        round(value * size)
        for value, size in zip(tab.rect, (1024, 832, 1024, 832))
    )
    icon_region = rgba[y0 + 8:y0 + 56, x0 + 8:x0 + 48, :3]

    assert np.count_nonzero(
        np.all(icon_region == _token_rgb("selection_text"), axis=2)
    ) >= 100
    assert not np.any(
        np.all(icon_region == _token_rgb("primary_hover"), axis=2)
    )


def test_slider_text_keeps_a_safe_inset_inside_its_control_shell():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    controls = {control.key: control for control in menu.controls()}
    slider = controls["color_brightness"]
    minus = controls["step:minus:color_brightness"]
    plus = controls["step:plus:color_brightness"]
    rgba = build_settings_menu_rgba(
        menu, {"color_brightness": 1.0}, lang="EN"
    )

    def pixel_rect(control):
        return tuple(
            round(value * size)
            for value, size in zip(
                control.rect, (1024, 832, 1024, 832)
            )
        )

    _x0, y0, _x1, y1 = pixel_rect(slider)
    center_y = (y0 + y1) // 2
    label_top = center_y - _MENU_SLIDER_LABEL_OFFSET
    row_left = pixel_rect(minus)[0]
    row_right = pixel_rect(plus)[2]
    text_colors = (
        _token_rgb("text_primary"),
        _token_rgb("text_secondary"),
    )
    for inset_region in (
        rgba[label_top - 2:label_top + 24, row_left:row_left + 15, :3],
        rgba[label_top - 2:label_top + 24, row_right - 15:row_right, :3],
    ):
        mask = np.zeros(inset_region.shape[:2], dtype=bool)
        for color in text_colors:
            mask |= np.all(inset_region == color, axis=2)
        assert not np.any(mask)

    text_band = rgba[
        label_top - 2:label_top + 26,
        row_left + 16:row_right - 15,
        :3,
    ]
    label_ys, _label_xs = np.where(
        np.all(text_band == _token_rgb("text_primary"), axis=2)
    )
    value_ys, _value_xs = np.where(
        np.all(text_band == _token_rgb("text_secondary"), axis=2)
    )
    assert label_ys.size and value_ys.size
    assert (label_ys.min() + label_ys.max()) / 2 == pytest.approx(
        (value_ys.min() + value_ys.max()) / 2,
        abs=2.0,
    )


def test_screen_shape_choices_have_equal_width_and_symmetric_spacing():
    menu = OpenXrSettingsMenu()
    controls = [
        item for item in menu.controls()
        if item.key.startswith("screen:type:")
    ]
    boxes = [
        tuple(round(value * size) for value, size in zip(
            control.rect, (1024, 832, 1024, 832)
        ))
        for control in controls
    ]
    widths = [right - left for left, _top, right, _bottom in boxes]
    gaps = [
        next_left - right
        for (_, _, right, _), (next_left, _, _, _) in zip(boxes, boxes[1:])
    ]

    expected_width = (_CONTENT_WIDTH - 4 * _MENU_CONTROL_GAP) // 5
    assert widths == [expected_width] * 5
    assert gaps == [_MENU_CONTROL_GAP] * 4
    assert boxes[0][0] - _CONTENT_LEFT == _CONTENT_RIGHT - boxes[-1][2]


def test_custom_curve_choice_renders_without_selection_key_error():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    values = {
        "screen:curve_custom": True,
        "screen:curve_half_angle": np.deg2rad(45.0),
        "screen:curve_half_angle_deg": 45.0,
    }
    rgba = build_settings_menu_rgba(menu, values)
    assert rgba.shape[:2] == (832, 1024)
    assert np.any(rgba[..., 3])


@pytest.mark.parametrize(("value", "at_left"), ((0.25, True), (2.0, False)))
def test_openxr_slider_handle_stays_inside_the_rail_at_both_limits(value, at_left):
    menu = OpenXrSettingsMenu()
    controls = {control.key: control for control in menu.controls()}
    slider = controls["screen:width"]
    rgba = build_settings_menu_rgba(menu, {"screen:width": value}, lang="EN")
    x0, y0, x1, y1 = slider.rect
    x0, x1 = round(x0 * 1024), round(x1 * 1024)
    center_y = round((y0 + y1) * 832 / 2)
    handle_x = x0 + 10 if at_left else x1 - 10

    assert tuple(rgba[center_y, handle_x, :3]) == _token_rgb("text_primary")


def test_openxr_slider_icon_buttons_show_meta_hover_press_and_disabled_states():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    controls = {control.key: control for control in menu.controls()}
    plus_key = "step:plus:color_brightness"
    plus = controls[plus_key]
    center_x = round((plus.rect[0] + plus.rect[2]) * 1024 / 2)
    center_y = round((plus.rect[1] + plus.rect[3]) * 832 / 2)

    hovered = build_settings_menu_rgba(
        menu,
        {"color_brightness": 1.1},
        hover_key=plus_key,
        lang="EN",
    )
    menu.active_key = plus_key
    pressed = build_settings_menu_rgba(
        menu,
        {"color_brightness": 1.1},
        hover_key=plus_key,
        lang="EN",
    )
    at_limit = build_settings_menu_rgba(
        menu,
        {"color_brightness": 2.0},
        lang="EN",
    )

    assert tuple(hovered[center_y - 12, center_x, :3]) == _token_rgb("primary_hover")
    assert tuple(pressed[center_y - 12, center_x, :3]) == _token_rgb("primary")
    assert tuple(at_limit[center_y - 12, center_x]) == _composite_rgba(
        _token_rgba("surface_container", 232),
        _token_rgba("surface", 250),
    )


def test_openxr_hover_keeps_the_selected_option_visual():
    menu = OpenXrSettingsMenu()
    selected = next(control for control in menu.controls() if control.key == "screen:type:flat")
    normal = build_settings_menu_rgba(menu, {})
    hovered = build_settings_menu_rgba(menu, {}, hover_key=selected.key)
    sample_x = round((selected.rect[0] + selected.rect[2]) * 1024 / 2)
    sample_y = round(selected.rect[1] * 832) + 8

    assert tuple(normal[sample_y, sample_x]) == _token_rgba("selection_container")
    assert tuple(hovered[sample_y, sample_x]) == _token_rgba("selection_container")


def test_openxr_unselected_option_uses_navigation_glass_and_hover_highlight():
    menu = OpenXrSettingsMenu()
    control = next(control for control in menu.controls() if control.key == "screen:type:subtle")
    normal = build_settings_menu_rgba(menu, {})
    hovered = build_settings_menu_rgba(menu, {}, hover_key=control.key)
    sample_x = round((control.rect[0] + control.rect[2]) * 1024 / 2)
    sample_y = round(control.rect[1] * 832) + 8

    shell = _token_rgba("surface", 250)
    assert tuple(normal[sample_y, sample_x]) == _composite_rgba(
        _token_rgba("surface", 244), shell
    )
    assert tuple(hovered[sample_y, sample_x]) == _composite_rgba(
        _token_rgba("surface_container_high", 248), shell
    )


def test_openxr_step_buttons_use_navigation_glass():
    menu = OpenXrSettingsMenu()
    menu.set_tab("picture")
    control = next(
        control
        for control in menu.controls()
        if control.key == "step:plus:vulkan_projection_min_lod"
    )
    rgba = build_settings_menu_rgba(menu, {}, lang="EN")
    x0, y0, x1, y1 = control.rect
    center_x = round(((x0 + x1) * 0.5) * rgba.shape[1])
    center_y = round(((y0 + y1) * 0.5) * rgba.shape[0])

    sample = tuple(rgba[center_y - 12, center_x])
    assert sample == _composite_rgba(
        _token_rgba("surface", 244),
        _token_rgba("surface", 250),
    )
    assert sample != _token_rgba("primary_container")


def test_openxr_unselected_navigation_tab_uses_navigation_glass():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")
    control = next(
        control for control in menu.controls() if control.key == "tab:depth"
    )
    rgba = build_settings_menu_rgba(menu, {})
    x0, y0, _x1, y1 = control.rect
    sample_x = round(x0 * rgba.shape[1]) + 8
    sample_y = round(((y0 + y1) * 0.5) * rgba.shape[0])

    assert tuple(rgba[sample_y, sample_x]) == _token_rgba("surface", 244)
    assert tuple(rgba[sample_y, sample_x]) != _token_rgba("primary_container")


def test_openxr_stop_uses_main_gui_danger_palette():
    from theme_tokens import MOONLIGHT_BLUE_COLORS

    assert (
        OPENXR_MENU_COLORS["destructive"]
        == MOONLIGHT_BLUE_COLORS["action_destructive"]
    )
    assert (
        OPENXR_MENU_COLORS["destructive_hover"]
        == MOONLIGHT_BLUE_COLORS["action_destructive_hover"]
    )
    assert (
        OPENXR_MENU_COLORS["destructive_pressed"]
        == MOONLIGHT_BLUE_COLORS["action_destructive_pressed"]
    )
    assert (
        OPENXR_MENU_COLORS["destructive_text"]
        == MOONLIGHT_BLUE_COLORS["action_destructive_text"]
    )
    assert _token_rgb("destructive_text") == (255, 255, 255)


def test_openxr_boolean_settings_render_as_borderless_meta_switches():
    menu = OpenXrSettingsMenu()
    menu.set_tab("depth")
    controls = {control.key: control for control in menu.controls()}
    toggle = controls["depth:toggle_stereo"]
    box = tuple(round(value * size) for value, size in zip(
        toggle.rect, (1024, 832, 1024, 832)
    ))
    switch_x0 = box[2] - 18 - 72
    switch_y = (box[1] + box[3]) // 2

    inactive = build_settings_menu_rgba(
        menu, {"depth_strength": 0.0}, lang="EN"
    )
    active = build_settings_menu_rgba(
        menu, {"depth_strength": 0.25}, lang="EN"
    )

    assert tuple(inactive[switch_y, switch_x0 + 40, :3]) == _token_rgb("track")
    assert tuple(active[switch_y, switch_x0 + 40, :3]) == _token_rgb("switch_track_active")
    assert controls["depth:toggle_stereo"].kind == "toggle"


def test_settings_menu_palette_keeps_light_text_legible_in_control_states():
    def luminance(color):
        channels = []
        for channel in color:
            value = channel / 255
            channels.append(
                value / 12.92 if value <= 0.04045
                else ((value + 0.055) / 1.055) ** 2.4
            )
        return sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), channels))

    def contrast(first, second):
        bright, dark = sorted((luminance(first), luminance(second)), reverse=True)
        return (bright + 0.05) / (dark + 0.05)

    surface = _token_rgb("surface_container")
    light_text = _token_rgb("text_primary")
    selected = _token_rgb("selection_container")
    primary = _token_rgb("primary")
    hover = _token_rgb("primary_hover")
    green = _token_rgb("switch_track_active")
    destructive = _token_rgb("destructive")
    destructive_hover = _token_rgb("destructive_hover")
    destructive_text = _token_rgb("destructive_text")
    assert contrast(light_text, surface) >= 4.5
    assert contrast(_token_rgb("text_secondary"), surface) >= 4.5
    # Disabled text is intentionally subdued in the reference palette; keep
    # it visibly distinct without requiring the contrast reserved for active text.
    assert contrast(_token_rgb("text_disabled"), _token_rgb("surface_container_high")) >= 2.0
    assert contrast(light_text, selected) >= 3.0
    assert contrast(light_text, primary) >= 3.0
    assert contrast(light_text, hover) >= 2.0
    assert contrast(destructive_text, destructive) >= 4.5
    assert contrast(destructive_text, destructive_hover) >= 4.5
    assert contrast(green, _token_rgb("surface")) >= 3.0


def test_screen_preset_osd_matches_legacy_colors_and_centering():
    rgba = build_screen_preset_osd_rgba("1000\" IMAX")

    assert rgba.shape == (78, 768, 4)
    assert np.any(np.all(rgba[:, :, :3] == (32, 32, 36), axis=2))
    assert np.any(np.all(rgba[:, :, :3] == (150, 158, 185), axis=2))
    assert np.any(np.all(rgba[:, :, :3] == (0, 210, 230), axis=2))


def test_screen_adjust_osd_is_centered_with_monochrome_text():
    rgba = build_screen_adjust_osd_rgba(2.4, 3.5)

    assert rgba.shape == (78, 512, 4)
    assert rgba.dtype == np.uint8
    assert rgba.flags.c_contiguous
    assert tuple(rgba[0, 0]) == (0, 0, 0, 0)
    assert np.any(np.all(rgba[:, :, :3] == (32, 32, 36), axis=2))
    assert np.any(np.all(rgba[:, :, :3] == (245, 248, 255), axis=2))
    assert not np.any(np.all(rgba[:, :, :3] == (0, 210, 230), axis=2))
    assert rgba[0, 22, 3] == 0

    alpha = rgba[:, :, 3]
    occupied = np.where(alpha > 0)
    assert occupied[1].min() < 32
    assert occupied[1].max() > 480


def test_vertical_curve_switch_track_follows_shared_value():
    menu = OpenXrSettingsMenu()
    menu.set_tab("screen")

    def switch_sample(vertical: bool) -> tuple[int, int, int]:
        values = {
            "screen:curve": True,
            "screen:curve_half_angle": 0.72,
            "screen:curve_vertical": vertical,
            "screen:curve_custom": False,
        }
        toggle = next(
            control for control in menu.controls(values=values)
            if control.key == "screen:curve_vertical"
        )
        box = tuple(round(value * size) for value, size in zip(
            toggle.rect, (1024, 832, 1024, 832)
        ))
        switch_width = min(72, max(48, (box[2] - box[0]) // 4))
        switch_x0 = box[2] - 16 - switch_width
        switch_y = (box[1] + box[3]) // 2
        rgba = build_settings_menu_rgba(menu, values, lang="EN")
        return tuple(int(channel) for channel in rgba[switch_y, switch_x0 + 40, :3])

    assert switch_sample(True) == _token_rgb("switch_track_active")
    assert switch_sample(False) == _token_rgb("track")
