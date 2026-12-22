from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_crop import crop_handle_at, crop_handles_rgba, crop_margin_steps, drag_crop_edges
from xr_viewer.screen_handles import CROP_BUTTON, HANDLE_ATLAS_SCALE


@pytest.mark.parametrize("curved", [False, True])
def test_independent_crop_preserves_original_surface_at_both_new_corners(curved):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.2, 1.4, -2.7), 3.0, 1.8, (15.0, -12.0, 6.0))
    presenter._screen_curved = curved
    presenter._screen_curve_half_angle = 0.55
    expected_start = presenter._screen_uv_to_world(0.23, 0.12)
    expected_end = presenter._screen_uv_to_world(0.87, 0.92)

    presenter._set_manual_crop_edges((23.0, 8.0, 13.0, 12.0))

    assert presenter._screen_crop_uv() == pytest.approx((0.23, 0.08, 0.64, 0.80))
    assert presenter._screen_uv_to_world(0.0, 0.0) == pytest.approx(expected_start, abs=1e-6)
    assert presenter._screen_uv_to_world(1.0, 1.0) == pytest.approx(expected_end, abs=1e-6)
    payload = presenter._screen_state_payload()
    assert presenter._normalize_screen_state(payload)["crop_edges_percent"] == (23.0, 8.0, 13.0, 12.0)


def test_crop_master_switches_between_cropped_and_original_and_persists(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._settings_menu.set_screen_section("crop")
    presenter._set_manual_crop_edges((10.0, 5.0, 15.0, 5.0))
    persisted = []
    monkeypatch.setattr(
        presenter,
        "_persist_screen_state",
        lambda *, force=False: persisted.append(presenter._screen_state_payload()),
    )

    assert presenter._screen_crop_enabled
    assert not presenter._screen_crop_editing
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.05, 0.75, 0.9))
    presenter._settings_menu.open()
    presenter._set_screen_crop_enabled(False)
    assert presenter._settings_menu.visible
    assert not presenter._screen_crop_enabled
    assert not presenter._screen_crop_editing
    assert presenter._settings_menu_values["screen:crop_enabled"] is False
    assert presenter._screen_crop_uv() == (0.0, 0.0, 1.0, 1.0)
    assert persisted[-1]["crop_enabled"] is False
    assert presenter._screen_crop_sides() == pytest.approx((10.0, 5.0, 15.0, 5.0))
    presenter._sync_crop_menu_editing()
    assert presenter._screen_crop_enabled
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.05, 0.75, 0.9))
    assert persisted[-1]["crop_enabled"] is True
    assert presenter._screen_crop_editing
    presenter._set_manual_crop_edges((0.0, 0.0, 0.0, 0.0))
    presenter._finish_crop_editing(cancel=True)
    assert not presenter._screen_crop_editing
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.05, 0.75, 0.9))
    presenter._settings_menu.set_tab("depth")
    presenter._sync_crop_menu_editing()
    presenter._settings_menu.set_tab("screen")
    presenter._sync_crop_menu_editing()
    assert presenter._screen_crop_editing
    presenter._settings_menu.close()
    presenter._sync_crop_menu_editing()
    assert not presenter._screen_crop_editing
    assert presenter._screen_crop_enabled
    legacy = dict(persisted[-1])
    legacy.pop("crop_enabled")
    assert presenter._normalize_screen_state(legacy)["crop_enabled"] is True


def test_crop_edit_mode_cursor_tracks_outer_handle(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._screen_crop_edges = (10.0, 0.0, 0.0, 0.0)
    presenter._aim_mat_r = np.eye(4)
    right = {"trigger": 0.9}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: right if hand else {})
    monkeypatch.setattr(
        presenter,
        "_controller_interaction_ray",
        lambda _hand, **_kwargs: (np.zeros(3), np.asarray((0.0, 0.0, -1.0))),
    )
    monkeypatch.setattr(
        presenter, "_screen_ray_hit",
        lambda *_a, **_kw: (0.05, 0.5),
    )
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _screen: (8, 8))

    assert presenter._screen_crop_enabled
    assert presenter._screen_exterior_handle_spec() is None
    presenter._frame_now = 1.0
    presenter._activate_navigation_button(CROP_BUTTON, 1)
    assert presenter._screen_crop_editing
    assert presenter._crop_handle_idle_until == 11.0
    right["trigger"] = 0.0
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert presenter._crop_hover == (0,)
    assert presenter._window_cursor_hits[1] == pytest.approx((-0.05 / 0.9, 0.5))
    cursor_specs = presenter._cursor_overlay_specs(
        np.ones((1, 1, 4), dtype=np.uint8), None, np.zeros(3)
    )
    assert any(spec[0] == "laser_cursor_1" for spec in cursor_specs)
    presenter._frame_now = 10.99
    presenter._expire_crop_handle_editing()
    assert presenter._screen_crop_editing
    presenter._frame_now = 11.0
    presenter._expire_crop_handle_editing()
    assert not presenter._screen_crop_editing
    assert presenter._screen_crop_enabled
    assert presenter._screen_crop_uv() == pytest.approx((0.1, 0.0, 0.9, 1.0))


def test_corner_drag_keeps_opposite_edges_and_minimum_visible_area():
    assert crop_handle_at(-0.04, 1.04) == (0, 1)
    assert crop_handle_at(0.02, 1.04) == (0, 1)
    assert crop_handle_at(-0.04, 0.98) == (0, 1)
    assert crop_handle_at(0.5, -0.04) == (3,)
    assert crop_handle_at(0.03, 0.97) == ()
    assert crop_handle_at(0.5, 0.5) == ()
    edges = drag_crop_edges((0.0, 0.0, 25.0, 50.0), (0, 1), (0.0, 1.0), (0.9, 0.0))
    assert edges == (65.0, 40.0, 25.0, 50.0)


def test_drag_and_menu_share_crop_values_and_release_remote_safely(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._settings_menu.set_screen_section("crop")
    presenter._screen_crop_editing = True
    presenter._aim_mat_l = np.eye(4)
    left = {"trigger": 0.0}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: left if hand == 0 else {})
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _: (np.zeros(3), np.ones(3)))
    hit = [-0.05, 0.50]
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_, **__: tuple(hit))

    assert presenter._handle_screen_crop_input(allow_drag=True)
    left["trigger"] = 0.92
    assert presenter._handle_screen_crop_input(allow_drag=True)
    hit[0] = 0.20
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert presenter._settings_menu_values["screen:crop_left"] == pytest.approx(25.0)
    assert presenter._settings_menu_values["screen:crop_right"] == 0.0

    presenter._apply_desktop_settings_action("screen:crop_right", 13.0)
    assert presenter._screen_crop_sides() == pytest.approx((25.0, 0.0, 13.0, 0.0))
    assert presenter._handle_screen_crop_input(allow_drag=True)
    left["trigger"] = 0.0
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert presenter._handle_screen_crop_input(allow_drag=True)


def test_exterior_overlay_keeps_video_region_transparent_and_highlights_grab():
    margins = crop_margin_steps(2.4, 1.35, 5.0)
    normal = crop_handles_rgba(margins)
    grabbed = crop_handles_rgba(margins, (0,), True)
    margin_x, margin_y = (step / 64.0 for step in margins)
    width, height = normal.shape[1], normal.shape[0]
    left = int(np.ceil(width * margin_x / (1.0 + 2.0 * margin_x)))
    top = int(np.ceil(height * margin_y / (1.0 + 2.0 * margin_y)))
    assert not np.any(normal[top:height - top, left:width - left, 3])
    assert np.count_nonzero(normal[:, :left, 3]) > 0
    assert not np.array_equal(grabbed, normal)
    assert np.array_equal(grabbed[:height // 4], normal[:height // 4])
    assert np.array_equal(grabbed[:, left:], normal[:, left:])


@pytest.mark.parametrize(("margins", "aspect_steps"), [((5, 5), 24), ((8, 8), 57), ((12, 18), 100)])
def test_cropped_screen_has_eight_white_marks_on_their_hit_targets(margins, aspect_steps):
    atlas = crop_handles_rgba(margins, aspect_steps=aspect_steps)
    height, width = atlas.shape[:2]
    pad_x, pad_y = (step / 64.0 for step in margins)
    x_bins = np.split(np.arange(width), (width // 4, 3 * width // 4))
    y_bins = np.split(np.arange(height), (height // 4, 3 * height // 4))
    expected = (((0, 1), (1,), (2, 1)), ((0,), (), (2,)), ((0, 3), (3,), (2, 3)))
    for ys, row in zip(y_bins, expected):
        for xs, sides in zip(x_bins, row):
            region = atlas[np.ix_(ys, xs)]
            yy, xx = np.where(region[:, :, 3] > 60)
            if not sides:
                assert not xx.size
                continue
            assert xx.size
            u = (np.median(xs[xx]) + 0.5) / width * (1 + 2 * pad_x) - pad_x
            v = (1 - (np.median(ys[yy]) + 0.5) / height) * (1 + 2 * pad_y) - pad_y
            assert crop_handle_at(u, v, margins) == sides
            assert np.all(region[yy, xx, :3] == 255)
    # Gaps between marks, including the four sidelines, never form an outline.
    assert not atlas[int(height * 0.22), :, 3].any()
    assert not atlas[:, int(width * 0.22), 3].any()


def test_crop_corner_has_two_straight_arms_and_a_rounded_bend():
    scale = HANDLE_ATLAS_SCALE
    alpha = crop_handles_rgba((8, 8))[:, :, 3]
    # Top left: a horizontal run, a vertical run, no ink at the square vertex.
    assert (alpha[14 * scale, 33 * scale:38 * scale] > 60).all()
    assert (alpha[16 * scale:22 * scale, 31 * scale] > 60).all()
    assert alpha[13 * scale, 30 * scale] < 32


def test_crop_toolbar_renders_icon_actions_without_font_dependency():
    atlas = crop_handles_rgba((8, 8), toolbar=True, hovered_action="Confirm")
    assert atlas.shape[2] == 4
    assert np.count_nonzero(atlas[:, :, 3]) > 0


@pytest.mark.parametrize("action", ["Reset", "Auto", "Confirm", "Cancel"])
def test_crop_tooltip_appears_below_hovered_action_in_both_languages(action):
    plain = crop_handles_rgba((8, 8), toolbar=True)
    english = crop_handles_rgba((8, 8), toolbar=True, hovered_action=action, lang="EN")
    chinese = crop_handles_rgba((8, 8), toolbar=True, hovered_action=action, lang="CN")
    lower = np.s_[int(plain.shape[0] * 0.95):, :, :]
    assert np.any(english[lower] != plain[lower])
    assert np.any(chinese[lower] != plain[lower])
    assert np.any(english[lower] != chinese[lower])


def test_all_environment_profiles_keep_crop_controls_on_flat_or_curved_screen(monkeypatch):
    root = Path(__file__).parents[1] / "src" / "desktop2stereo" / "xr_viewer" / "environments"
    profiles = sorted(root.glob("*/profile.json"))
    assert len(profiles) >= 10

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(
            BLEND_TEXTURE_SOURCE_ALPHA_BIT=1,
            UNPREMULTIPLIED_ALPHA_BIT=2,
        )
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerQuad = staticmethod(lambda **kwargs: {"layer_type": "Quad", **kwargs})
        CompositionLayerCylinderKHR = staticmethod(lambda **kwargs: {"layer_type": "CylinderKHR", **kwargs})
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.reference_space = "local"
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._quad_swapchains = [
        SimpleNamespace(handle=f"eye-{eye}", width=1200, height=1200, array_size=1)
        for eye in (0, 1)
    ]
    presenter._screen_quad_edge_alpha = False
    presenter._screen_crop_enabled = True
    presenter._screen_crop_edges = (8.0, 6.0, 8.0, 6.0)
    presenter._screen_crop_editing = True
    presenter._crop_edit_start = (presenter._screen_crop_edges, False)
    presenter._frame_now = 1.0
    monkeypatch.setattr(
        presenter,
        "_screen_fps_cylinder_layer",
        lambda *_args, eye_index=None, **_kwargs: (
            {"layer_type": "CylinderKHR", "eye": eye_index}
            if presenter._screen_curved else None
        ),
    )

    for profile_path in profiles:
        profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        authored = profile.get("screen") or {}
        width = float(authored.get("width", 2.4))
        height = float(authored.get("height", width * 9.0 / 16.0))
        position = tuple(authored.get("position", (0.0, 1.6, -3.0)))
        rotation = tuple(authored.get("rotation_deg", (0.0, 0.0, 0.0)))
        presenter._filament_screen = (position, width, height, rotation)
        presenter._screen_crop_edges = (8.0, 6.0, 8.0, 6.0)
        for curved in (False, True):
            presenter._screen_curved = curved
            presenter._screen_curve_half_angle = 0.72 if curved else 0.0
            main_layers, types = presenter._build_screen_quad_layers()
            expected = "CylinderKHR" if curved else "Quad"
            assert types == [expected, expected], profile_path.parent.name
            assert len(main_layers) == 2, profile_path.parent.name

            spec = presenter._screen_exterior_handle_spec()
            assert spec is not None, profile_path.parent.name
            key, texture, position, size, rotation = spec
            crop_layer = presenter._make_tool_quad_layer(
                {"swapchain": "crop-tools"}, texture.shape[1], texture.shape[0],
                position, size, rotation, key=key,
            )
            assert crop_layer["layer_type"] == expected, profile_path.parent.name


def test_oversized_screen_places_tools_inside_the_head_view():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.6, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_fovs = (
        type("Fov", (), dict(angle_left=-0.8, angle_right=0.8, angle_down=-0.8, angle_up=0.8))(),
    ) * 2
    presenter._filament_screen = ((0.0, 1.6, -20.0), 42.0, 23.625, (0.0, 0.0, 0.0))
    assert presenter._screen_needs_view_panel_layout()
    keyboard_pose = presenter._screen_relative_tool_pose(keyboard=True)
    menu_pose = presenter._screen_relative_tool_pose(keyboard=False)
    assert np.linalg.norm(keyboard_pose[:3, 3] - presenter._head_position_w) == pytest.approx(1.1)
    assert np.linalg.norm(menu_pose[:3, 3] - presenter._head_position_w) == pytest.approx(1.1)
    assert keyboard_pose[1, 3] < presenter._head_position_w[1]
    assert menu_pose[0, 3] > presenter._head_position_w[0]
    presenter._filament_screen = ((0.0, 1.6, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    assert not presenter._screen_needs_view_panel_layout()


def test_artemis_screen_default_is_bounded_for_its_room_scale():
    profile_path = Path(__file__).parents[1] / "src" / "desktop2stereo" / "xr_viewer" / "environments" / "3d_artemis" / "profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    screen = profile["screen"]
    assert screen["width"] == pytest.approx(112.5)
    closest_edge_z = screen["position"][2] - 2.0 * screen["width"] / np.pi
    front_seat_z = max(seat["z"] for seat in profile["view_poses"]) - profile["model_position"][2]
    front_chair_mesh_z = -945.26073
    assert closest_edge_z > max(front_seat_z, front_chair_mesh_z) + 10.0


def test_screen_quad_and_curved_crop_layers_across_all_room_profiles(monkeypatch):
    root = Path(__file__).parents[1] / "src" / "desktop2stereo" / "xr_viewer" / "environments"
    profiles = sorted(root.glob("*/profile.json"))

    class FakeXr:
        CompositionLayerFlags = SimpleNamespace(BLEND_TEXTURE_SOURCE_ALPHA_BIT=1, UNPREMULTIPLIED_ALPHA_BIT=2)
        EyeVisibility = SimpleNamespace(BOTH="both", LEFT="left", RIGHT="right")
        CompositionLayerQuad = staticmethod(lambda **kwargs: {"type": "Quad", **kwargs})
        CompositionLayerCylinderKHR = staticmethod(lambda **kwargs: {"type": "CylinderKHR", **kwargs})
        SwapchainSubImage = staticmethod(lambda **kwargs: kwargs)
        Rect2Di = staticmethod(lambda **kwargs: kwargs)
        Offset2Di = staticmethod(lambda **kwargs: kwargs)
        Extent2Di = staticmethod(lambda **kwargs: kwargs)
        Posef = staticmethod(lambda **kwargs: kwargs)
        Quaternionf = staticmethod(lambda **kwargs: kwargs)
        Vector3f = staticmethod(lambda **kwargs: kwargs)
        Extent2Df = staticmethod(lambda **kwargs: kwargs)

    presenter = OpenXrVulkanPresenter()
    presenter.xr = FakeXr()
    presenter.reference_space = "local"
    presenter._quad_swapchains = [
        SimpleNamespace(handle=f"eye-{eye}", width=1200, height=1200, array_size=1)
        for eye in (0, 1)
    ]
    presenter._screen_quad_edge_alpha = False
    presenter._openxr_cylinder_supported = True
    presenter._screen_crop_enabled = True
    presenter._screen_crop_edges = (8.0, 6.0, 8.0, 6.0)
    presenter._screen_crop_editing = True
    presenter._crop_edit_start = (presenter._screen_crop_edges, False)
    presenter._frame_now = 1.0
    monkeypatch.setattr(
        presenter,
        "_screen_fps_cylinder_layer",
        lambda *_args, eye_index=None, **_kwargs: (
            {"type": "CylinderKHR", "eye": eye_index} if presenter._screen_curved else None
        ),
    )

    for profile_path in profiles:
        profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        authored = profile.get("screen") or {}
        width = float(authored.get("width", 2.4))
        height = float(authored.get("height", width * 9.0 / 16.0))
        rotation = tuple(authored.get("rotation_deg", (0.0, 0.0, 0.0)))
        presenter._filament_screen = ((0.0, 1.6, -3.0), width, height, rotation)
        presenter._screen_curve_axis = "horizontal"
        for curved, expected in ((False, "Quad"), (True, "CylinderKHR")):
            presenter._screen_curved = curved
            presenter._screen_curve_half_angle = 0.72 if curved else 0.0
            layers, types = presenter._build_screen_quad_layers()
            assert types == [expected, expected], profile_path.parent.name
            spec = presenter._screen_exterior_handle_spec()
            assert spec is not None, profile_path.parent.name
            key, texture, position, size, rotation = spec
            crop_layer = presenter._make_tool_quad_layer(
                {"swapchain": "crop-tools"}, texture.shape[1], texture.shape[0],
                position, size, rotation, key=key,
            )
            assert crop_layer["type"] == expected, profile_path.parent.name

        presenter._screen_curve_axis = "vertical"
        presenter._screen_curved = True
        presenter._screen_curve_half_angle = 0.72
        layers, types = presenter._build_screen_quad_layers()
        assert types == ["CylinderKHR", "CylinderKHR"], profile_path.parent.name
        spec = presenter._screen_exterior_handle_spec()
        assert spec is not None, profile_path.parent.name
        key, texture, position, size, rotation = spec
        crop_layers = presenter._make_tool_quad_layer(
            {"swapchain": "crop-tools"}, texture.shape[1], texture.shape[0],
            position, size, rotation, key=key,
        )
        assert isinstance(crop_layers, list), profile_path.parent.name
        assert crop_layers, profile_path.parent.name
        assert all(layer["type"] == "Quad" for layer in crop_layers), profile_path.parent.name
        presenter._screen_curve_axis = "horizontal"
