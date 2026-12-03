from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.screen_handles import (
    MOVE_HANDLE,
    ScreenHandleGrab,
    near_window_perimeter,
    window_handle_at,
    window_handles_rgba,
)


def test_handle_regions_keep_move_bar_separate_from_resize():
    margins = (8, 8)
    assert window_handle_at(-0.06, 1.06, margins) == (0, 1)
    assert window_handle_at(0.5, -0.06, margins) == ()
    assert window_handle_at(0.5, -0.13, margins) == MOVE_HANDLE
    assert near_window_perimeter(0.96, 0.45, margins)
    assert not near_window_perimeter(0.5, 0.5, margins)


def test_six_dof_ray_grab_moves_depth_and_corner_resize_preserves_center():
    screen = ((0.0, 1.0, -2.0), 2.4, 1.2, (0.0, 0.0, 0.0))
    origin, direction = np.zeros(3), np.array([0.0, 0.0, -1.0])
    move = ScreenHandleGrab(0, "trigger", MOVE_HANDLE, screen, origin, direction, 2.0, np.zeros(3))
    moved = move.apply(np.array([0.2, -0.1, -0.5]), direction, origin)
    assert moved[0] == pytest.approx((0.2, 0.9, -2.5))
    assert moved[1:] == screen[1:]
    rotated = move.apply(origin, np.array([0.6, 0.0, -0.8]), origin)
    assert rotated[0] == pytest.approx((1.2, 1.0, -1.6))

    axis = np.array([1.2, 0.6, 0.0])
    resize = ScreenHandleGrab(1, "grip", (2, 1), screen, origin, direction, 2.0, axis)
    resized = resize.apply(axis * 0.5, direction, origin)
    assert resized[0] == screen[0]
    assert resized[1:3] == pytest.approx((3.6, 1.8))
    assert resized[3] == screen[3]


def test_hover_timeout_grip_capture_and_crop_exclusion(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 1.0
    right = {"grip": 0.0}
    hit = [0.5, -0.13]
    origin = np.zeros(3)
    direction = np.array([0.0, 0.0, -1.0])
    persisted = []
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _: (8, 8))
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: right if hand else {})
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _: (origin.copy(), direction.copy()))
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_, **__: tuple(hit))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)
    monkeypatch.setattr(presenter, "_persist_screen_state", lambda **_: persisted.append(True))

    assert presenter._screen_exterior_handle_spec() is None
    assert not presenter._handle_screen_window_input(allow_hover=True)
    normal_spec = presenter._screen_exterior_handle_spec()
    assert normal_spec is not None
    assert presenter._window_handle_hover == MOVE_HANDLE

    hit[:] = [0.5, 0.5]
    presenter._frame_now += 0.10
    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._screen_exterior_handle_spec() is not None
    presenter._frame_now += 0.20
    assert presenter._screen_exterior_handle_spec() is None

    hit[:] = [0.5, -0.13]
    right["grip"] = 0.8
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.control == "grip"
    origin[:] = [0.3, 0.0, -0.4]
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._filament_screen[0] == pytest.approx((0.3, 1.3, -2.4))

    presenter._set_screen_crop_editing(True)
    assert presenter._window_handle_grab is None
    assert persisted == [True]
    crop_spec = presenter._screen_exterior_handle_spec()
    assert crop_spec[3][1] < normal_spec[3][1]
    assert not np.array_equal(normal_spec[1], crop_spec[1])
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab is None


def test_meta_style_marks_leave_panel_and_edge_midpoints_clear():
    atlas = window_handles_rgba((8, 8))
    alpha = atlas[:, :, 3]
    # The only marks are the four arcs and the short centered display bar.
    for y in (slice(12, 24), slice(174, 188)):
        for x in (slice(20, 46), slice(338, 364)):
            assert alpha[y, x].max() > 128
    assert not (alpha[20:176, 39:345] > 8).any()
    assert not alpha[:24, 140:244].any()
    assert not alpha[70:115, :39].any()
    assert not alpha[70:115, 345:].any()
    assert alpha[192:204, 168:216].max() > 128
    assert not alpha[192:204, :120].any()


@pytest.mark.parametrize(("handle", "uv", "control"), [
    (MOVE_HANDLE, (0.5, -0.13), "trigger"), ((2, 1), (1.05, 1.05), "grip"),
])
def test_keyboard_handles_capture_only_exterior_and_manipulate_keyboard(monkeypatch, handle, uv, control):
    presenter = OpenXrVulkanPresenter()
    screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (12.0, -6.0, 0.0))
    presenter._filament_screen = screen
    presenter._set_manual_crop_edges((10.0, 4.0, 0.0, 8.0))
    presenter._screen_curved = True
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 1.0
    pose = presenter._keyboard_pose_mat4()
    width, height = presenter._keyboard_width, presenter._keyboard_height
    basis = pose[:3, :3]
    center = pose[:3, 3]
    origin, direction = center + 2.0 * basis[:, 2], -basis[:, 2]
    inputs = {}
    resets = []
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: inputs if hand else {})
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _: (origin.copy(), direction.copy()))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **kw: resets.append(kw))
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *a, **kw: pytest.fail("uses the keyboard plane"))
    monkeypatch.setattr(presenter, "_persist_screen_state", lambda **kw: pytest.fail("keyboard must not persist screen"))

    inputs[control] = 0.82
    assert not presenter._handle_screen_window_input(allow_hover=True)  # ordinary key presses pass through
    assert presenter._keyboard_exterior_handle_spec(pose) is None
    assert presenter._keyboard_plane_hit(origin, direction) == pytest.approx((0.0, 0.0), abs=1e-6)
    inputs[control] = 0.0
    origin += basis @ np.array(((uv[0] - 0.5) * width, (uv[1] - 0.5) * height, 0.0))
    assert not presenter._handle_screen_window_input(allow_hover=True)
    spec = presenter._keyboard_exterior_handle_spec(pose)
    assert spec is not None and len(spec[4]) == 4  # stays planar even on a curved screen
    assert presenter._screen_exterior_handle_spec() is None
    assert presenter._window_handle_hover == handle

    inputs[control] = 0.82
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.keyboard
    assert resets == [{"desktop_only": True}]
    delta = basis @ np.array((0.25, 0.12, -0.30))
    origin += delta
    assert presenter._handle_screen_window_input(allow_hover=True)
    if handle == MOVE_HANDLE:
        assert presenter._keyboard_pose_mat4()[:3, 3] == pytest.approx(center + delta)
        assert presenter._keyboard_width == width
    else:
        assert presenter._keyboard_pose_mat4()[:3, 3] == pytest.approx(center)
        assert presenter._keyboard_width > width
        assert presenter._keyboard_height / presenter._keyboard_width == pytest.approx(height / width)
    assert presenter._filament_screen == screen

    inputs[control] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._handle_screen_window_input(allow_hover=True)  # release can't click through
    assert presenter._window_handle_grab is None
    presenter._set_screen_crop_editing(True)
    assert presenter._keyboard_exterior_handle_spec(pose) is None
    assert presenter._screen_exterior_handle_spec() is not None
