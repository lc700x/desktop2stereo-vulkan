from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_crop import crop_handle_at, crop_handles_rgba, crop_margin_steps, drag_crop_edges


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
    presenter._aim_mat_l = np.eye(4)
    left = {"trigger": 0.0}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: left if hand == 0 else {})
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _: (np.zeros(3), np.ones(3)))
    hit = [-0.05, 0.50]
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_, **__: tuple(hit))

    presenter._apply_desktop_settings_action("screen:edit_crop", None)
    assert presenter._handle_screen_crop_input(allow_drag=True)
    left["trigger"] = 0.92
    assert presenter._handle_screen_crop_input(allow_drag=True)
    hit[0] = 0.20
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert presenter._settings_menu_values["screen:crop_left"] == pytest.approx(25.0)
    assert presenter._settings_menu_values["screen:crop_right"] == 0.0

    presenter._apply_desktop_settings_action("screen:crop_right", 13.0)
    assert presenter._screen_crop_sides() == pytest.approx((25.0, 0.0, 13.0, 0.0))
    presenter._apply_desktop_settings_action("screen:edit_crop", None)
    assert presenter._handle_screen_crop_input(allow_drag=True)
    left["trigger"] = 0.0
    assert presenter._handle_screen_crop_input(allow_drag=True)
    assert not presenter._handle_screen_crop_input(allow_drag=True)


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
            yy, xx = np.where(region[:, :, 3] > 128)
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
    alpha = crop_handles_rgba((8, 8))[:, :, 3]
    # Top left: a horizontal run, a vertical run, no ink at the square vertex.
    assert (alpha[14, 32:38] > 128).all()
    assert (alpha[16:22, 31] > 128).all()
    assert alpha[13, 30] < 64
