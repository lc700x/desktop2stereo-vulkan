from __future__ import annotations

import flet as ft
from gui.ui_components import (
    action_button_style,
    make_environment_preview_card,
    make_semantic_slider,
    make_stateful_tile,
)
from theme_tokens import MOONLIGHT_BLUE_COLORS, MOONLIGHT_BLUE_RADII


def test_shared_action_styles_use_semantic_tokens_and_round_shapes():
    state = ft.ControlState
    primary = action_button_style("primary")
    surface = action_button_style("surface")
    danger = action_button_style("danger")

    assert primary.bgcolor[state.DEFAULT] == MOONLIGHT_BLUE_COLORS["primary"]
    assert primary.bgcolor[state.HOVERED] == MOONLIGHT_BLUE_COLORS["primary_hover"]
    assert surface.bgcolor[state.DEFAULT] == MOONLIGHT_BLUE_COLORS["surface"]
    assert surface.side is not None
    assert danger.bgcolor[state.DEFAULT] == MOONLIGHT_BLUE_COLORS["action_destructive"]
    for style in (primary, surface, danger):
        assert style.elevation == 0
        assert style.shape.radius == MOONLIGHT_BLUE_RADII["button"]


def test_shared_tiles_use_rounded_button_states_without_rectangular_overlays():
    tile = make_stateful_tile(
        ft.Text("Cinema"),
        selected=False,
        on_click=lambda _event: None,
        height=120,
    )

    assert isinstance(tile, ft.Container)
    assert tile.clip_behavior == ft.ClipBehavior.HARD_EDGE
    assert tile.border_radius == MOONLIGHT_BLUE_RADII["control"]
    assert tile.border.top.width == 1
    assert isinstance(tile.content, ft.FilledButton)
    assert tile.content.on_click is not None


def test_environment_preview_card_uses_real_image_and_selected_badge():
    from xr_viewer.desktop_settings_menu import _environment_preview_png

    image = _environment_preview_png("3d_cinema")
    card = make_environment_preview_card(
        label="Cinema",
        image_src=image,
        selected=True,
        on_click=lambda _event: None,
        width=160,
        height=120,
        expand=1,
    )

    assert image.startswith(b"\x89PNG")
    assert isinstance(card, ft.Container)
    assert card.border.top.width == 2
    assert card.bgcolor == MOONLIGHT_BLUE_COLORS["primary"]
    assert isinstance(card.content, ft.FilledButton)
    button = card.content
    assert button.style.bgcolor[ft.ControlState.DEFAULT] == MOONLIGHT_BLUE_COLORS["primary_container"]
    preview = button.content.controls[0].content
    assert isinstance(preview, ft.Image)
    assert preview.src == image


def test_environment_preview_resolver_has_fallback_and_cache():
    from xr_viewer.desktop_settings_menu import _environment_preview_png

    _environment_preview_png.cache_clear()
    first = _environment_preview_png("3d_cinema")
    second = _environment_preview_png("3d_cinema")
    fallback = _environment_preview_png("missing-environment")

    assert first == second
    assert first.startswith(b"\x89PNG")
    assert fallback.startswith(b"\x89PNG")
    assert _environment_preview_png.cache_info().hits >= 1


def test_curvature_preview_artifacts_are_distinct_and_use_shared_tokens():
    from xr_viewer.desktop_settings_menu import _curvature_preview_png

    flat = _curvature_preview_png(0, "text_primary")
    deep = _curvature_preview_png(20, "text_primary")

    assert flat.startswith(b"\x89PNG")
    assert deep.startswith(b"\x89PNG")
    assert flat != deep


def test_media_slider_keeps_distinct_volume_fill_and_hover_roles():
    volume = make_semantic_slider("volume", value=0.5)
    seek = make_semantic_slider("seek", value=0.5)

    assert volume.active_color == MOONLIGHT_BLUE_COLORS["media_volume_fill"]
    assert volume.inactive_color == MOONLIGHT_BLUE_COLORS["media_volume_track"]
    assert volume.thumb_color == MOONLIGHT_BLUE_COLORS["media_volume_fill_hover"]
    assert seek.active_color == MOONLIGHT_BLUE_COLORS["primary"]
    assert seek.inactive_color == MOONLIGHT_BLUE_COLORS["track"]
    assert seek.thumb_color == MOONLIGHT_BLUE_COLORS["text_primary"]
