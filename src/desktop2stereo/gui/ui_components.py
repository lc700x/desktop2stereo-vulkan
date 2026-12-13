"""Shared Flet controls for the Desktop2Stereo Moonlight Blue UI.

The in-headset OpenXR menu remains the visual source of truth.  These helpers
keep the desktop main menu, its OpenXR controls mirror, and media controls on
the same semantic colors, radii, spacing, and interaction states.
"""

from __future__ import annotations

from typing import Any, Literal

import flet as ft
from theme_tokens import (
    MOONLIGHT_BLUE_COLORS,
    MOONLIGHT_BLUE_RADII,
    MOONLIGHT_BLUE_SPACING,
)

ButtonVariant = Literal["primary", "secondary", "surface", "selected", "danger"]
SliderKind = Literal["primary", "seek", "volume"]


def ui_color(token: str) -> str:
    """Return a shared semantic color token."""
    return MOONLIGHT_BLUE_COLORS[token]


def ui_radius(role: str) -> int:
    """Return a shared corner radius in logical pixels."""
    return MOONLIGHT_BLUE_RADII[role]


def ui_spacing(role: str) -> int:
    """Return a shared spacing interval in logical pixels."""
    return MOONLIGHT_BLUE_SPACING[role]


def panel_border(color_token: str = "outline", *, opacity: float = 0.55) -> ft.Border:
    """Build the standard one-pixel panel or control outline."""
    side = ft.BorderSide(1, ft.Colors.with_opacity(opacity, ui_color(color_token)))
    return ft.Border(side, side, side, side)


def action_button_style(
    variant: ButtonVariant,
    *,
    radius: int | None = None,
    padding: ft.Padding | None = None,
    text_size: int | None = None,
    animation_duration: int = 120,
) -> ft.ButtonStyle:
    """Return one semantic interaction-state style for an action button."""
    state = ft.ControlState
    neutral = ui_color("surface")
    bordered = False

    if variant in {"primary", "selected"}:
        backgrounds = {
            state.DEFAULT: ui_color("primary"),
            state.HOVERED: ui_color("primary_hover"),
            state.PRESSED: ui_color("primary_container"),
            state.FOCUSED: ui_color("primary_hover"),
            state.DISABLED: neutral,
        }
        foregrounds = {
            state.DEFAULT: ui_color("primary_state_text"),
            state.HOVERED: ui_color("primary_state_text"),
            state.PRESSED: ui_color("primary_state_text"),
            state.FOCUSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        }
    elif variant == "secondary":
        backgrounds = {
            state.DEFAULT: ui_color("primary_container"),
            state.HOVERED: ui_color("primary_hover"),
            state.PRESSED: ui_color("primary"),
            state.FOCUSED: ui_color("primary_hover"),
            state.DISABLED: neutral,
        }
        foregrounds = {
            state.DEFAULT: ui_color("primary_state_text"),
            state.HOVERED: ui_color("primary_state_text"),
            state.PRESSED: ui_color("primary_state_text"),
            state.FOCUSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        }
    elif variant == "surface":
        bordered = True
        backgrounds = {
            state.DEFAULT: ui_color("surface"),
            state.HOVERED: ui_color("primary_hover"),
            state.PRESSED: ui_color("primary"),
            state.FOCUSED: ui_color("primary_hover"),
            state.DISABLED: ui_color("surface_container"),
        }
        foregrounds = {
            state.DEFAULT: ui_color("text_primary"),
            state.HOVERED: ui_color("primary_state_text"),
            state.PRESSED: ui_color("primary_state_text"),
            state.FOCUSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        }
    elif variant == "danger":
        backgrounds = {
            state.DEFAULT: ui_color("action_destructive"),
            state.HOVERED: ui_color("action_destructive_hover"),
            state.PRESSED: ui_color("action_destructive_pressed"),
            state.FOCUSED: ui_color("action_destructive_hover"),
            state.DISABLED: neutral,
        }
        foregrounds = {
            state.DEFAULT: ui_color("action_destructive_text"),
            state.HOVERED: ui_color("action_destructive_text"),
            state.PRESSED: ui_color("action_destructive_text"),
            state.FOCUSED: ui_color("action_destructive_text"),
            state.DISABLED: ui_color("text_disabled"),
        }
    else:
        raise ValueError(f"Unknown UI button variant: {variant}")

    return ft.ButtonStyle(
        bgcolor=backgrounds,
        color=foregrounds,
        icon_color=foregrounds,
        elevation=0,
        side=(ft.BorderSide(1, ft.Colors.with_opacity(0.42, ui_color("outline"))) if bordered else None),
        shape=ft.RoundedRectangleBorder(radius=radius or ui_radius("button")),
        padding=padding or ft.Padding.symmetric(horizontal=12, vertical=4),
        text_style=ft.TextStyle(
            size=text_size,
            weight=ft.FontWeight.W_600,
        ),
        animation_duration=animation_duration,
    )


def make_action_button(
    label: str,
    variant: ButtonVariant,
    on_click: Any,
    *,
    icon: Any | None = None,
    filled: bool = False,
    width: int | None = None,
    height: int | None = None,
    expand: int | None = None,
    disabled: bool = False,
    tooltip: str | None = None,
    radius: int | None = None,
    padding: ft.Padding | None = None,
    text_size: int | None = None,
    style: ft.ButtonStyle | None = None,
) -> ft.Control:
    """Create a standard text button with semantic state colors."""
    button_type = ft.FilledButton if filled else ft.Button
    return button_type(
        content=ft.Text(
            label,
            size=text_size,
            weight=ft.FontWeight.W_600,
            text_align=ft.TextAlign.CENTER,
        ),
        icon=icon,
        on_click=on_click,
        disabled=disabled,
        width=width,
        height=height,
        expand=expand,
        tooltip=tooltip,
        style=style
        or action_button_style(
            variant,
            radius=radius,
            padding=padding,
            text_size=text_size,
        ),
    )


def navigation_button_style(active: bool) -> ft.ButtonStyle:
    """Return the sidebar navigation interaction style."""
    state = ft.ControlState
    return ft.ButtonStyle(
        bgcolor={
            state.DEFAULT: (ui_color("selection_container") if active else ui_color("surface")),
            state.HOVERED: ui_color("surface_container_high"),
            state.FOCUSED: ui_color("surface_container_high"),
            state.PRESSED: ui_color("primary"),
            state.DISABLED: ui_color("surface_container"),
        },
        color={
            state.DEFAULT: ui_color("selection_text"),
            state.HOVERED: ui_color("selection_text"),
            state.FOCUSED: ui_color("selection_text"),
            state.PRESSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        },
        icon_color={
            state.DEFAULT: (ui_color("selection_text") if active else ui_color("text_primary")),
            state.HOVERED: ui_color("primary_hover"),
            state.FOCUSED: ui_color("primary_hover"),
            state.PRESSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        },
        elevation=0,
        padding=ft.Padding.symmetric(horizontal=8, vertical=4),
        text_style=ft.TextStyle(size=14, weight=ft.FontWeight.W_600),
        shape=ft.RoundedRectangleBorder(radius=ui_radius("control")),
        alignment=ft.Alignment.CENTER_LEFT,
    )


def make_semantic_slider(
    kind: SliderKind,
    *,
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
    divisions: int | None = None,
    width: int | None = None,
    height: int | None = None,
    expand: int | None = None,
    disabled: bool = False,
    on_change: Any = None,
    on_change_end: Any = None,
) -> ft.Slider:
    """Create a slider with the shared accent or media-volume color roles."""
    if kind == "volume":
        active_color = ui_color("media_volume_fill")
        inactive_color = ui_color("media_volume_track")
        thumb_color = ui_color("media_volume_fill_hover")
        hover_color = ui_color("media_volume_fill_hover")
    else:
        active_color = ui_color("primary")
        inactive_color = ui_color("track")
        thumb_color = ui_color("text_primary")
        hover_color = ui_color("primary_hover")

    state = ft.ControlState
    return ft.Slider(
        value=value,
        min=minimum,
        max=maximum,
        divisions=divisions,
        active_color=active_color,
        inactive_color=inactive_color,
        thumb_color=thumb_color,
        overlay_color={
            state.HOVERED: ft.Colors.with_opacity(0.20, hover_color),
            state.FOCUSED: ft.Colors.with_opacity(0.24, ui_color("outline")),
            state.PRESSED: ft.Colors.with_opacity(0.28, hover_color),
        },
        width=width,
        height=height,
        expand=expand,
        disabled=disabled,
        on_change=on_change,
        on_change_end=on_change_end,
    )


def choice_tile_style(*, selected: bool = False, enabled: bool = True, radius: int | None = None) -> ft.ButtonStyle:
    """Return the rounded state style used by image and choice tiles."""
    state = ft.ControlState
    tile_radius = radius or ui_radius("control")
    return ft.ButtonStyle(
        bgcolor={
            state.DEFAULT: (ui_color("primary_container") if selected else ui_color("surface")),
            state.HOVERED: ui_color("primary_hover"),
            state.FOCUSED: ui_color("primary_hover"),
            state.PRESSED: ui_color("primary"),
            state.DISABLED: ui_color("surface_container"),
        },
        color={
            state.DEFAULT: ui_color("text_primary"),
            state.HOVERED: ui_color("primary_state_text"),
            state.FOCUSED: ui_color("primary_state_text"),
            state.PRESSED: ui_color("primary_state_text"),
            state.DISABLED: ui_color("text_disabled"),
        },
        elevation=0,
        padding=0,
        shape=ft.RoundedRectangleBorder(radius=tile_radius),
    )


def make_stateful_tile(
    content: ft.Control,
    *,
    selected: bool = False,
    enabled: bool = True,
    on_click: Any = None,
    width: int | None = None,
    height: int | None = None,
    expand: int | None = None,
    radius: int | None = None,
    padding: int | ft.Padding | None = None,
    tooltip: str | None = None,
) -> ft.Container:
    """Create a rounded selectable tile with a truthful outer state border."""
    del padding
    tile_radius = radius or ui_radius("control")
    border_width = 2 if selected else 1
    border = ft.BorderSide(
        border_width,
        ui_color("primary") if selected else ft.Colors.with_opacity(0.42, ui_color("outline")),
    )
    inner_width = max(1, width - 2 * border_width) if width is not None else None
    inner_height = max(1, height - 2 * border_width) if height is not None else None
    button = ft.FilledButton(
        content=content,
        width=inner_width,
        height=inner_height,
        expand=True if height is None else None,
        disabled=not enabled,
        tooltip=tooltip,
        on_click=on_click if enabled else None,
        style=choice_tile_style(
            selected=selected,
            enabled=enabled,
            radius=max(1, tile_radius - border_width),
        ),
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )
    return ft.Container(
        content=button,
        width=width,
        height=height,
        expand=expand,
        padding=border_width,
        bgcolor=ui_color("primary") if selected else ft.Colors.TRANSPARENT,
        border=ft.Border(border, border, border, border),
        border_radius=tile_radius,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
        tooltip=tooltip,
    )


def make_environment_preview_card(
    *,
    label: str,
    image_src: str | bytes | None,
    selected: bool,
    on_click: Any,
    enabled: bool = True,
    width: int | None = None,
    height: int | None = None,
    expand: int | None = None,
    radius: int | None = None,
    tooltip: str | None = None,
) -> ft.Container:
    """Create the headset-style environment thumbnail and selection badge."""
    label_row = ft.Row(
        controls=[
            ft.Text(
                label,
                size=13,
                weight=ft.FontWeight.W_600,
                color=ui_color("text_primary"),
                max_lines=1,
                no_wrap=True,
                overflow=ft.TextOverflow.ELLIPSIS,
                expand=True,
            ),
            ft.Icon(
                ft.Icons.CHECK_CIRCLE,
                size=16,
                color=ui_color("selection_text"),
            )
            if selected
            else ft.Container(width=0),
        ],
        spacing=6,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    label_panel = ft.Container(
        content=label_row,
        padding=ft.Padding.symmetric(horizontal=10, vertical=7),
        bgcolor=(
            ft.Colors.with_opacity(0.92, ui_color("primary_container"))
            if selected
            else ft.Colors.with_opacity(0.84, ui_color("surface_header"))
        ),
        border_radius=ft.BorderRadius.only(
            bottom_left=radius or ui_radius("control"),
            bottom_right=radius or ui_radius("control"),
        ),
    )
    content = ft.Column(
        controls=[
            ft.Container(
                content=(
                    ft.Image(
                        src=image_src,
                        fit=ft.BoxFit.COVER,
                        expand=True,
                    )
                    if image_src is not None
                    else ft.Container(expand=True, bgcolor=ui_color("surface"))
                ),
                expand=True,
                clip_behavior=ft.ClipBehavior.HARD_EDGE,
            ),
            label_panel,
        ],
        spacing=0,
        expand=True,
    )
    return make_stateful_tile(
        content,
        selected=selected,
        enabled=enabled,
        on_click=on_click,
        width=width,
        height=height,
        expand=expand,
        radius=radius,
        padding=0,
        tooltip=tooltip,
    )
