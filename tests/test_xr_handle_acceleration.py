"""Tests for bounded radial acceleration and simultaneous panel use."""

from __future__ import annotations

import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_handles import (
    MOVE_HANDLE,
    RADIAL_GAIN_MAX,
    RADIAL_GAIN_START,
    ScreenHandleGrab,
    accelerated_drag_distance,
    radial_drag_gain,
)


def _grab(position, head, *, keyboard: bool = False) -> tuple[ScreenHandleGrab, np.ndarray, np.ndarray]:
    """Build a display-bar grab whose hand anchor sits exactly on the bar."""
    position = np.asarray(position, dtype=np.float64)
    origin = np.asarray(head, dtype=np.float64) + np.array((0.0, -0.35, -1.0))
    direction = position - origin
    reach = float(np.linalg.norm(direction))
    direction = direction / reach
    panel = (tuple(position), 2.4, 1.35, (0.0, 0.0, 0.0))
    grab = ScreenHandleGrab(
        0, "grip", MOVE_HANDLE, panel, origin.copy(), direction.copy(), reach,
        np.zeros(3), keyboard=keyboard,
    )
    return grab, origin, direction


def _distance(result) -> float:
    return float(np.linalg.norm(np.asarray(result[0])))


def _pull(grab, origin, direction, head, step):
    """Mirror the presenter: the anchor stays at the grab start, the hand moves."""
    origin = origin + step
    result = grab.apply(origin, direction, head)
    grab.screen = result
    return result, origin


def test_radial_gain_is_continuous_and_bounded() -> None:
    assert radial_drag_gain(0.0) == RADIAL_GAIN_START == 1.0
    assert radial_drag_gain(0.15) == pytest.approx(3.5)
    assert radial_drag_gain(0.30) == RADIAL_GAIN_MAX == 6.0
    assert radial_drag_gain(10.0) == RADIAL_GAIN_MAX


def test_display_bar_pull_uses_total_travel_without_frame_accumulation() -> None:
    head = np.zeros(3)
    grab, origin, direction = _grab((0.0, 0.0, -3.0), head)

    distances = []
    for _ in range(4):
        result, origin = _pull(grab, origin, direction, head, np.array((0.0, 0.0, 0.10)))
        distances.append(_distance(result))

    deltas = [3.0 - distances[0]] + [
        distances[index - 1] - distances[index] for index in range(1, len(distances))
    ]
    expected = [accelerated_drag_distance(0.1)] + [
        accelerated_drag_distance(0.1 * (i + 1)) - accelerated_drag_distance(0.1 * i)
        for i in range(1, 4)
    ]
    assert deltas == pytest.approx(expected)


def test_display_bar_push_tracks_hand_travel_one_to_one() -> None:
    head = np.zeros(3)
    grab, origin, direction = _grab((0.0, 0.0, -3.0), head)

    result, _ = _pull(grab, origin, direction, head, np.array((0.0, 0.0, -0.12)))

    assert _distance(result) > 3.0


def test_keyboard_bar_pull_follows_the_screen_depth_curve() -> None:
    head = np.zeros(3)
    keyboard, origin, direction = _grab((0.0, -1.6, -3.0), head, keyboard=True)
    screen, screen_origin, _ = _grab((0.0, -1.6, -3.0), head)

    for _ in range(3):
        result, origin = _pull(keyboard, origin, direction, head, np.array((0.0, 0.0, 0.10)))
        expected, screen_origin = _pull(screen, screen_origin, direction, head, np.array((0.0, 0.0, 0.10)))
        assert _distance(result) == pytest.approx(_distance(expected))

    assert _distance(result) < np.linalg.norm((0.0, -1.6, -3.0)) - 0.3
    assert result[3] == (0.0, 0.0, 0.0)  # the presenter turns the keyboard to face the head


def test_settings_panel_claims_only_the_hand_pointing_at_it() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu_cursor_hits = ((0.5, 0.5), None)

    assert presenter._menu_claims_hand(0) is True
    assert presenter._menu_claims_hand(1) is False

    presenter._settings_menu.visible = False
    assert presenter._menu_claims_hand(0) is False


def test_grab_hand_keeps_its_claim_even_off_the_panel() -> None:
    presenter = OpenXrVulkanPresenter()
    presenter._settings_menu.visible = True
    presenter._settings_menu_grab_hand = 1
    presenter._settings_menu_cursor_hits = (None, None)

    assert presenter._menu_claims_hand(1) is True
    assert presenter._menu_claims_hand(0) is False
