from __future__ import annotations

import numpy as np
import pytest

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter
from xr_viewer.overlay_textures import build_cursor_rgba
from xr_viewer.screen_crop import crop_handles_rgba
from xr_viewer.screen_handles import (
    MOVE_HANDLE,
    ScreenHandleGrab,
    near_window_perimeter,
    window_corner_near,
    window_edge_gap_at,
    window_handle_at,
    window_handles_rgba,
)


def test_handle_regions_keep_move_bar_separate_from_resize():
    margins = (8, 8)
    assert window_handle_at(-0.06, 1.06, margins) == (0, 1)
    assert window_handle_at(-0.004, 1.004, margins) == ()
    assert window_corner_near(-0.004, 1.004, margins) == (0, 1)
    assert window_corner_near(1.025, 0.5, margins) == ()
    assert window_handle_at(0.5, -0.06, margins) == ()
    assert window_handle_at(0.5, -0.13, margins) == MOVE_HANDLE
    assert near_window_perimeter(0.96, 0.45, margins)
    assert not near_window_perimeter(0.5, 0.5, margins)


def test_screen_handle_orbits_head_and_keeps_roll():
    screen = ((0.0, 1.0, -2.0), 2.4, 1.2, (0.0, 0.0, 0.0))
    head = np.array((0.0, 1.0, 0.0))
    origin, direction = np.zeros(3), np.array([0.0, 0.0, -1.0])
    move = ScreenHandleGrab(0, "trigger", MOVE_HANDLE, screen, origin, direction, 2.0, np.zeros(3))
    assert move.apply(origin + direction * 0.5, direction, head) == screen
    rotated = move.apply(origin, np.array([0.6, 0.0, -0.8]), head)
    assert rotated[0] == pytest.approx((1.2, 1.0, -1.6))
    assert rotated[1:3] == screen[1:3]
    assert rotated[3] == pytest.approx((-36.86989765, 0.0, screen[3][2]))


@pytest.mark.parametrize(("x", "y"), [(-1, -1), (-1, 1), (1, -1), (1, 1)])
def test_resize_uses_grab_plane_and_scales_all_corners_from_center(x, y):
    screen = ((0.0, 1.0, -2.0), 2.4, 1.2, (5.0, -3.0, 0.0))
    origin = np.zeros(3)
    direction = np.array((0.35 * x, 0.15 * y, -1.0))
    direction /= np.linalg.norm(direction)
    axis = np.array((1.2 * x, 0.6 * y, 0.0))
    resize = ScreenHandleGrab(
        1, "grip", (0 if x < 0 else 2, 3 if y < 0 else 1), screen, origin, direction, 2.0, axis,
        resize_normal=np.array((0.0, 0.0, 1.0)),
    )
    resized = resize.apply(axis * 0.5, direction, origin)
    assert resized[0] == screen[0]
    assert resized[1:3] == pytest.approx((3.6, 1.8))
    assert resized[3] == screen[3]
    assert resize.apply(direction * 0.4, direction, origin)[1:3] == pytest.approx(screen[1:3])
    assert resize.apply(-axis * 0.25, direction, origin)[1:3] == pytest.approx((1.8, 0.9))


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
    def controller_ray(_, *, snap_to_screen=True):
        assert not snap_to_screen
        return origin.copy(), direction.copy()

    monkeypatch.setattr(presenter, "_controller_interaction_ray", controller_ray)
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
    margins = (8, 8)
    corners = ((0, 1), (2, 1), (0, 3), (2, 3))
    atlas = window_handles_rgba(margins, visible_corners=corners)
    alpha = atlas[:, :, 3]
    # The only marks are the four arcs and the short centered display bar.
    for y in (slice(3, 16), slice(182, 192)):
        for x in (slice(20, 46), slice(338, 364)):
            assert alpha[y, x].max() > 60
    assert not (alpha[20:176, 39:345] > 8).any()
    assert not alpha[:24, 140:244].any()
    assert not alpha[70:115, :39].any()
    assert not alpha[70:115, 345:].any()
    assert alpha[192:204, 168:216].max() > 60
    assert not alpha[192:204, 65:120].any()
    hovered = window_handles_rgba(margins, (0, 1), visible_corners=corners)[:, :, 3]
    grabbed = window_handles_rgba(margins, (0, 1), True, visible_corners=corners)[:, :, 3]
    top_left = np.s_[:20, :60]
    assert hovered[top_left].max() > alpha[top_left].max() + 80
    assert grabbed[top_left].sum() > hovered[top_left].sum()
    assert np.array_equal(hovered[:, 60:], alpha[:, 60:])
    ys, xs = np.where(alpha[top_left] > 60)
    assert np.ptp(xs) >= 10 and np.ptp(ys) >= 9


def test_cursor_gap_covers_the_exterior_and_the_move_bar_approach():
    margins = (8, 8)
    assert not window_edge_gap_at(0.99, 0.5, margins)
    assert not window_edge_gap_at(1.09, 0.5, margins)
    assert window_edge_gap_at(1.025, 0.5, margins)
    assert window_edge_gap_at(0.5, -0.13, margins)


@pytest.mark.parametrize(("active", "grabbed", "opacity"), [((), False, 144), (MOVE_HANDLE, False, 232),
                                                            (MOVE_HANDLE, True, 255)])
def test_window_and_crop_marks_have_single_ink_and_non_ringing_coverage(active, grabbed, opacity):
    atlas = window_handles_rgba((8, 8), active, grabbed, visible_corners=((0, 1), (2, 3)))
    crop = crop_handles_rgba((8, 8), (0, 1) if active else (), grabbed)
    assert np.all(atlas[:, :, :3] == 255)
    assert np.all(crop[:, :, :3] == 255)
    bar_profile = atlas[192:205, 192, 3].astype(int)
    peak = np.argmax(bar_profile)
    assert 0 < bar_profile[peak] <= opacity
    assert np.all(np.diff(bar_profile[:peak + 1]) >= 0)
    assert np.all(np.diff(bar_profile[peak:]) <= 0)


def test_screen_reveals_only_nearby_corner_or_gap_feedback(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 1.0
    hits = [1.024, 0.5]
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _: (8, 8))
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda *_a, **_kw: (np.zeros(3), np.ones(3)))
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_a, **_kw: tuple(hits))

    assert not presenter._handle_screen_window_input(allow_hover=True)
    rgba = presenter._screen_exterior_handle_spec()[1]
    assert not rgba[75:115, 345:, 3].any()  # No edge glint in the texture.
    assert not rgba[:25, :, 3].any()
    assert presenter._window_cursor_hits == (None, tuple(hits))
    pose = presenter._filament_screen_pose_mat4()
    cursor = build_cursor_rgba()
    specs = presenter._cursor_overlay_specs(cursor, pose, np.zeros(3))
    assert [spec[0] for spec in specs if spec[0].endswith("_1")] == ["laser_cursor_1"]
    ring = specs[-1][1]
    assert ring[32, 32, 3] == 0
    assert np.unique(ring[ring[:, :, 3] > 0], axis=0).tolist() == [[80, 180, 255, 235]]
    assert specs[-1][2] == pytest.approx((1.2576, 1.0, -1.989))
    presenter._rocm_openxr_runtime_active = True
    assert presenter._filter_tool_quad_specs_for_runtime([("laser_cursor_0",), ("laser_cursor_1",)]) == [
        ("laser_cursor_1",),
    ]

    hits[:] = [0.02, 0.98]
    assert not presenter._handle_screen_window_input(allow_hover=True)
    rgba = presenter._screen_exterior_handle_spec()[1]
    assert rgba[:18, :60, 3].any()
    assert not rgba[:25, 60:, 3].any()
    assert not rgba[75:115, 345:, 3].any()
    assert presenter._window_handle_hover == ()
    assert presenter._window_cursor_hits == (None, None)

    hits[:] = [0.5, 0.5]
    assert not presenter._handle_screen_window_input(allow_hover=True)
    rgba = presenter._screen_exterior_handle_spec()[1]
    assert not rgba[:150, :, 3].any()
    assert rgba[192:204, 168:216, 3].any()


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
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _, **_kw: (origin.copy(), direction.copy()))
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


@pytest.mark.parametrize("on_move_bar", [False, True])
def test_right_keyboard_grip_stick_controls_size_and_radius_without_jumping(monkeypatch, on_move_bar):
    presenter = OpenXrVulkanPresenter()
    screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen = screen
    presenter._head_position_w = np.array((0.0, 1.4, 0.0))
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    presenter._aim_mat_r = presenter._grip_mat_r = np.eye(4)
    presenter._last_frame_dt = 1 / 72
    pose = presenter._keyboard_pose_mat4()
    center = pose[:3, 3]
    width = presenter._keyboard_width
    direction = -pose[:3, 2]
    origin = center - direction * 2.0
    if on_move_bar:
        origin -= pose[:3, 1] * (0.63 * presenter._keyboard_height)
    buttons = {"grip": 0.9}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: buttons if hand else {})
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _, **_kw: (origin.copy(), direction.copy()))
    monkeypatch.setattr(presenter, "_screen_ray_hit_for_hand", lambda _: None)
    monkeypatch.setattr(presenter, "_physical_input_has_priority", lambda: True)
    if on_move_bar:
        def tick():
            assert presenter._handle_screen_window_input(allow_hover=True)
    else:
        tick = presenter._handle_vulkan_pointer_input
    tick()

    buttons["joystick_x"] = 1.0
    for _ in range(8):
        tick()
    enlarged_width = presenter._keyboard_width
    assert enlarged_width > width
    assert presenter._keyboard_pose_mat4()[:3, 3] == pytest.approx(center)

    buttons.update(joystick_x=0.0, joystick_y=-1.0)
    radii = [np.linalg.norm(center - presenter._head_position_w)]
    for _ in range(8):
        tick()
        radii.append(np.linalg.norm(presenter._keyboard_pose_mat4()[:3, 3] - presenter._head_position_w))
    steps = np.diff(radii)
    assert steps[0] > 0.0
    assert steps[-1] > steps[0]
    new_center = presenter._keyboard_pose_mat4()[:3, 3]
    assert np.linalg.norm(new_center - presenter._head_position_w) > np.linalg.norm(center - presenter._head_position_w)
    assert presenter._keyboard_width == enlarged_width
    buttons["joystick_y"] = 0.0
    tick()
    assert presenter._keyboard_pose_mat4()[:3, 3] == pytest.approx(new_center, abs=1e-6)
    assert presenter._keyboard_width == enlarged_width
    assert presenter._filament_screen == screen
    assert presenter._screen_distance_hold_seconds == 0.0


@pytest.mark.parametrize("button", ["trigger", "grip"])
def test_main_screen_bar_uses_the_grabbing_hands_stick_for_size_and_distance(monkeypatch, button):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.array((0.0, 1.4, 0.0))
    presenter._aim_mat_l = np.eye(4)
    presenter._last_frame_dt = 1 / 72
    presenter._frame_now = 1.0
    aim_at = presenter._screen_uv_to_world(0.5, -0.13)
    ray = aim_at - presenter._head_position_w
    ray /= np.linalg.norm(ray)
    buttons = {button: 0.95}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: buttons if hand == 0 else {})
    monkeypatch.setattr(
        presenter, "_controller_interaction_ray", lambda *_args, **_kwargs: (presenter._head_position_w, ray.copy()),
    )
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _: (8, 8))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)

    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.control == button
    buttons["joystick_x"] = 1.0
    for _ in range(6):
        assert presenter._handle_screen_window_input(allow_hover=True)
    position, width, height, _ = presenter._filament_screen
    assert width > 2.4
    assert height / width == pytest.approx(1.35 / 2.4)
    assert presenter._screen_uv_to_world(0.5, -0.13) == pytest.approx(aim_at)

    buttons.update(joystick_x=0.0, joystick_y=-1.0)
    for _ in range(6):
        assert presenter._handle_screen_window_input(allow_hover=True)
    after_distance = presenter._filament_screen
    assert np.linalg.norm(after_distance[0] - presenter._head_position_w) > (
        np.linalg.norm(position - presenter._head_position_w)
    )
    assert after_distance[1:3] == (width, height)
    buttons["joystick_y"] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._filament_screen == after_distance


@pytest.mark.parametrize("glow_mode", ["off", "glow", "surround", "veil"])
def test_adjustment_overlays_composite_above_lighting_and_controller_layers(monkeypatch, glow_mode):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_glow_mode = glow_mode
    presenter._frame_now = presenter._screen_osd_show_t = 1.0
    presenter._window_handles_until = 1.2
    presenter._window_cursor_hits = (None, (0.5, -0.13))
    presenter._screen_quad_reprojection_active = True
    lighting = [glow_mode] if glow_mode != "off" else []
    presenter._last_screen_quad_layers = [*lighting, "screen-left", "screen-right"]
    presenter.xr = presenter.session = presenter.vulkan = object()
    monkeypatch.delenv("D2S_OPENXR_DISABLE_TOOL_QUADS", raising=False)
    monkeypatch.setattr(presenter, "_upload_tool_quad", lambda key, *_: key)

    presenter._last_quad_layers = presenter._render_quad_layers(None)
    assert presenter._order_quad_and_controller_layers("controller", "controller-proxy") == [
        *lighting, "screen-left", "screen-right", "controller", "controller-proxy",
        "screen_osd", "screen_crop_handles", "laser_cursor_1",
    ]
