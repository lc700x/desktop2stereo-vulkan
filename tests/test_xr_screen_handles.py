from __future__ import annotations

import numpy as np
import pytest
from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter
from xr_viewer.overlay_textures import build_cursor_rgba
from xr_viewer.screen_crop import crop_handles_rgba
from xr_viewer.screen_handles import (
    CURVED_SCREEN_BUTTON,
    DEPTH_BUTTON,
    GLOW_BUTTON,
    HANDLE_ATLAS_SCALE,
    KEYBOARD_BUTTON,
    MAX_SCREEN_DISTANCE,
    MIN_SCREEN_DISTANCE,
    MOVE_HANDLE,
    NAVIGATION_SLIDER_TRACK,
    NAVIGATION_TEXTURE_SIZE,
    NAVIGATION_WORLD_SIZE,
    SEAT_BUTTON,
    SETTINGS_BUTTON,
    SOFT_EDGE_BUTTON,
    ScreenHandleGrab,
    accelerated_drag_distance,
    navigation_bar_button_centers,
    navigation_bar_rgba,
    navigation_button_at,
    navigation_slider_at,
    near_window_perimeter,
    window_corner_near,
    window_edge_gap_at,
    window_handle_at,
    window_handles_rgba,
)
from xr_viewer.settings_menu import SETTINGS_MENU_WORLD_SIZE


@pytest.fixture(autouse=True)
def _start_window_handle_tests_with_crop_disabled(monkeypatch):
    original_init = OpenXrVulkanPresenter.__init__

    def init_without_crop(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._screen_crop_enabled = False
        self._screen_crop_editing = False

    monkeypatch.setattr(OpenXrVulkanPresenter, "__init__", init_without_crop)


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


def test_screen_handle_drag_orbits_head_and_sets_distance():
    screen = ((0.0, 1.0, -2.0), 2.4, 1.2, (0.0, 0.0, 0.0))
    head = np.array((0.0, 1.0, 0.0))
    origin, direction = np.zeros(3), np.array([0.0, 0.0, -1.0])

    def grab() -> ScreenHandleGrab:
        return ScreenHandleGrab(0, "trigger", MOVE_HANDLE, screen, origin, direction, 2.0, np.zeros(3))

    # Pushing the display bar away and pulling it back changes the viewing
    # distance the same way grip + stick up/down does, and the panel keeps
    # facing the head at its new radius. Constrained movement is 1:1 with the
    # controller's grab point.
    pushed = grab().apply(origin + direction * 0.5, direction, head)
    assert pushed[0] == pytest.approx((0.0, 1.0, -2.0 - accelerated_drag_distance(0.5)))
    assert pushed[1:3] == screen[1:3]
    assert pushed[3][:2] == pytest.approx((0.0, 0.0))
    assert grab().apply(origin - direction * 0.5, direction, head)[0] == pytest.approx(
        (0.0, 1.0, -max(0.3, 2.0 - accelerated_drag_distance(0.5)))
    )

    # Wrist rotation changes angles at a fixed head-relative radius.
    rotated = grab().apply(origin, np.array([0.6, 0.0, -0.8]), head)
    expected_z = -1.6
    assert rotated[0] == pytest.approx((1.2, 1.0, expected_z))
    assert rotated[1:3] == screen[1:3]
    assert rotated[3] == pytest.approx(
        (-np.degrees(np.arctan2(1.2, -expected_z)), 0.0, screen[3][2])
    )

    # The radius honours the same viewing range as the stick control.
    far = grab().apply(origin + direction * 40.0, direction, head)
    assert float(np.linalg.norm(np.asarray(far[0]) - head)) == pytest.approx(
        MAX_SCREEN_DISTANCE
    )
    near = grab().apply(origin - direction * 6.0, direction, head)
    assert near[0] == pytest.approx((0.0, 1.0, -MIN_SCREEN_DISTANCE))


@pytest.mark.parametrize("keyboard", [False, True])
def test_move_bar_translation_changes_radius_without_cartesian_distance_drift(keyboard):
    screen = ((0.0, 1.0, -2.0), 2.4, 1.2, (0.0, 0.0, 0.0))
    head = np.asarray((1.0, 1.0, 0.0), dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)
    direction = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    normal = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    grab = ScreenHandleGrab(
        0,
        "trigger",
        MOVE_HANDLE,
        screen,
        origin,
        direction,
        2.0,
        np.zeros(3),
        keyboard=keyboard,
        resize_normal=normal,
    )

    moved = grab.apply(origin + normal * 0.25, direction, head)

    initial_radius = np.linalg.norm(np.asarray(screen[0]) - head)
    axis = (np.asarray(screen[0]) - head) / initial_radius
    expected_radius = initial_radius + accelerated_drag_distance(float(np.dot(normal * 0.25, axis)))
    assert np.linalg.norm(np.asarray(moved[0]) - head) == pytest.approx(expected_radius)
    assert moved[1:3] == screen[1:3]


def test_move_bar_distance_does_not_jump_when_the_head_passes_the_grab_start():
    # A hand resting at the side starts almost level with the head, so a few
    # millimetres of head movement puts the grab start behind it.
    head = np.zeros(3)
    start = np.asarray((0.2, -0.6, -0.002))
    direction = np.asarray((0.0, 0.0, -1.0))
    grab = ScreenHandleGrab(
        1, "grip", MOVE_HANDLE, ((0.0, 0.0, -1.9), 1.7, 0.95, (0.0, 0.0, 0.0)),
        start.copy(), direction, 1.9, np.zeros(3),
    )
    grab.grip_start_position, grab.grip_start_rotation = start.copy(), np.eye(3)
    grip = start + np.asarray((0.0, 0.2, -0.35))
    radii = []
    for head_z in (0.0, -0.004):
        head[2] = head_z
        grab.screen = grab.apply(grip, direction, head, grip_position=grip, grip_rotation=np.eye(3))
        radii.append(float(np.linalg.norm(np.asarray(grab.screen[0]) - head)))

    assert radii[1] == pytest.approx(radii[0], abs=0.02)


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
    presenter._set_screen_crop_enabled(False)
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

    # Handles start hidden until the cursor reaches the screen perimeter.
    assert presenter._screen_exterior_handle_spec() is None
    assert not presenter._handle_screen_window_input(allow_hover=True)
    normal_spec = presenter._screen_exterior_handle_spec()
    assert normal_spec is not None
    assert presenter._window_handle_hover == MOVE_HANDLE

    hit[:] = [0.5, 0.5]
    presenter._frame_now += 0.10
    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._screen_exterior_handle_spec() is not None
    presenter._frame_now += 0.30
    assert presenter._screen_exterior_handle_spec() is None

    hit[:] = [0.5, -0.13]
    right["grip"] = 0.8
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.control == "grip"
    origin[:] = [0.3, 0.0, -0.4]
    assert presenter._handle_screen_window_input(allow_hover=True)
    pushed = np.asarray(presenter._filament_screen[0], dtype=np.float64)
    # The drag follows the hand laterally and moves the panel along its
    # distance axis 1:1 with the grab point.
    assert pushed[0] == pytest.approx(0.3)
    assert float(np.linalg.norm(pushed)) > float(np.linalg.norm((0.0, 1.3, -2.0)))

    presenter._set_screen_crop_enabled(True)
    presenter._screen_crop_editing = True
    assert presenter._window_handle_grab is None
    assert persisted == [True, True]
    crop_spec = presenter._screen_exterior_handle_spec()
    assert crop_spec[3][1] < normal_spec[3][1]
    assert not np.array_equal(normal_spec[1], crop_spec[1])
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab is None


def test_display_bar_drag_sets_viewing_distance_like_the_grip_stick(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._set_screen_crop_enabled(False)
    presenter._head_position_w = np.array((0.0, 1.3, 0.0))
    presenter._aim_mat_r = np.eye(4)
    presenter._frame_now = 1.0
    right = {"trigger": 0.0}
    hit = [0.5, -0.13]
    origin = np.zeros(3)
    direction = np.array([0.0, 0.0, -1.0])
    monkeypatch.setattr(presenter, "_screen_crop_handle_margins", lambda _: (8, 8))
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: right if hand else {})
    monkeypatch.setattr(
        presenter,
        "_controller_interaction_ray",
        lambda _, *, snap_to_screen=True: (origin.copy(), direction.copy()),
    )
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *_, **__: tuple(hit))
    monkeypatch.setattr(presenter, "_reset_controller_interaction_state", lambda **_: None)
    monkeypatch.setattr(presenter, "_persist_screen_state", lambda **_: None)

    def radius():
        position = np.asarray(presenter._filament_screen[0], dtype=np.float64)
        return float(np.linalg.norm(position - presenter._head_position_w))

    presenter._handle_screen_window_input(allow_hover=True)
    right["trigger"] = 0.9
    assert presenter._handle_screen_window_input(allow_hover=True)
    grab = presenter._window_handle_grab
    assert grab is not None and grab.handle == MOVE_HANDLE
    start = radius()

    # Constrained handle movement follows the grab point 1:1, matching the
    # Interaction SDK MoveFromTargetProvider guidance.
    steps = []
    for _ in range(3):
        origin[2] -= 0.10
        assert presenter._handle_screen_window_input(allow_hover=True)
        steps.append(radius())
    deltas = [steps[0] - start] + [steps[index] - steps[index - 1] for index in range(1, 3)]
    assert deltas == pytest.approx([
        accelerated_drag_distance((i + 1) * 0.1) - accelerated_drag_distance(i * 0.1)
        for i in range(3)
    ], abs=1e-6)

    # Pulling it back brings the panel closer again.
    before = radius()
    origin[2] += 0.20
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert radius() < before

    right["trigger"] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)


def test_stroke_scale_thickens_the_marks_without_moving_them():
    margins = (8, 8)
    thin = window_handles_rgba(margins, (), False, aspect_steps=57, stroke_scale=1.0)
    thick = window_handles_rgba(margins, (), False, aspect_steps=57, stroke_scale=3.0)
    thin_alpha = thin[:, :, 3].astype(np.int64)
    thick_alpha = thick[:, :, 3].astype(np.int64)
    # Ink grows with the scale, so a small panel can carry screen-weight marks.
    assert thick_alpha.sum() > 2.5 * thin_alpha.sum()
    # The bar keeps its span: only its weight changes. Scaling length by the
    # stroke compensation made small keyboards show a bar wider than its hit
    # region.
    def span(alpha):
        columns = np.where(alpha.max(axis=0) > 0)[0]
        return int(columns.max() - columns.min())
    assert span(thick_alpha) == span(thin_alpha)
    # Longer marks than the thin version, measured in a centre column.
    middle = thin_alpha.shape[1] // 2
    assert (thick_alpha[:, middle] > 0).sum() > (thin_alpha[:, middle] > 0).sum()


def test_navigation_rail_renders_all_nine_icons_in_a_circular_arc():
    expected = (
        (6,), (12,), (8,), (7,), (10,), (5,), (13,), (9,), (11,),
    )
    centers = navigation_bar_button_centers()
    assert tuple(key for key, _u, _v in centers) == expected
    for key, u, v in centers:
        assert navigation_button_at(u, v) == key
    assert navigation_button_at(0.04, 0.5) == ()

    rgba = navigation_bar_rgba((), (), "")
    assert (rgba.shape[1], rgba.shape[0]) == NAVIGATION_TEXTURE_SIZE
    assert rgba[..., 3].max() > 200
    # Every larger circular target is vertically aligned with its peers.
    for key, u, v in centers:
        x, y = round(u * rgba.shape[1]), round((1.0 - v) * rgba.shape[0])
        patch = rgba[max(0, y-40):y+41, max(0, x-40):x+41]
        assert np.count_nonzero(patch[..., :3].min(axis=2) > 210) >= 20, key
    assert len({round(v, 6) for _key, _u, v in centers}) == 1
    assert round((1.0 - centers[0][2]) * rgba.shape[0]) == 145

    # The supplied sofa reference reaches the seat slot with antialiased edges.
    seat_u, _seat_v = next((u, v) for key, u, v in centers if key == SEAT_BUTTON)
    seat_patch = rgba[90:220, round(seat_u * rgba.shape[1])-48:round(seat_u * rgba.shape[1])+48]
    sofa_ink = seat_patch[..., :3].min(axis=2) > 210
    assert sofa_ink.sum() > 700
    assert np.count_nonzero(seat_patch[..., 3] > 0) > sofa_ink.sum()


def test_navigation_menu_starts_hidden_without_a_floating_hotspot():
    presenter = OpenXrVulkanPresenter()
    assert presenter._navigation_open is False
    assert not hasattr(presenter, "_navigation_hotspot_hover")


@pytest.mark.parametrize("button", [CURVED_SCREEN_BUTTON, SEAT_BUTTON, SETTINGS_BUTTON])
def test_navigation_rail_buttons_activate_from_their_own_quad(monkeypatch, button):
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.3, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    presenter._navigation_open = True
    presenter._set_screen_crop_enabled(False)
    presenter._aim_mat_l = np.eye(4)
    presenter._frame_now = 1.0
    controller = {"trigger": 0.0}
    center = next((u, v) for key, u, v in navigation_bar_button_centers() if key == button)
    actions = []
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: controller if hand == 0 else {})
    monkeypatch.setattr(presenter, "_menu_claims_hand", lambda _hand: False)
    monkeypatch.setattr(presenter, "_navigation_ray_hit", lambda _hand: (*center, 0.9))
    monkeypatch.setattr(presenter, "_pulse_haptic", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(presenter, "_refresh_settings_menu_values", lambda: None)
    monkeypatch.setattr(
        presenter, "_dispatch_controller_shortcut", lambda action, **kwargs: actions.append((action, kwargs))
    )
    seat_actions = []
    monkeypatch.setattr(
        presenter,
        "_activate_seat_or_screen_preset",
        lambda: seat_actions.append(True) or True,
    )
    if button == SETTINGS_BUTTON:
        monkeypatch.setattr(
            presenter,
            "_open_settings_menu",
            lambda _hand=None: setattr(presenter._settings_menu, "visible", True),
        )

    assert not presenter._handle_navigation_bar_input()
    assert presenter._navigation_hover == button
    controller["trigger"] = 0.9
    assert presenter._handle_navigation_bar_input()
    if button == CURVED_SCREEN_BUTTON:
        assert not presenter._screen_curved  # a short press acts on release
        controller["trigger"] = 0.0
        assert presenter._handle_navigation_bar_input()
        assert presenter._screen_curved
        assert presenter._screen_curve_half_angle == pytest.approx(0.72)
    elif button == SEAT_BUTTON:
        assert seat_actions == [True]
    else:
        assert presenter._settings_menu.visible


def test_navigation_menu_visibility_is_toggled_explicitly():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    assert presenter._navigation_bar_spec() is None
    assert presenter._toggle_navigation_menu() is True
    spec = presenter._navigation_bar_spec()
    assert spec is not None
    assert spec[0] == "navigation_bar"
    assert (spec[1].shape[1], spec[1].shape[0]) == NAVIGATION_TEXTURE_SIZE


def test_navigation_reveal_angle_is_in_the_lower_fov():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    pose = presenter._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
    local = np.linalg.inv(presenter._head_model_matrix) @ pose
    elevation = np.degrees(np.arctan2(-float(local[1, 3]), -float(local[2, 3])))
    assert elevation == pytest.approx(35.0, abs=0.2)


def test_navigation_spawns_on_fixed_horizontal_orbit_and_faces_head_once():
    presenter = OpenXrVulkanPresenter()
    head = np.asarray((1.0, 1.7, -0.5), dtype=np.float64)
    presenter._head_position_w = head
    yaw = np.deg2rad(35.0)
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, :3] = np.asarray(
        ((np.cos(yaw), 0.0, np.sin(yaw)), (0.0, 1.0, 0.0), (-np.sin(yaw), 0.0, np.cos(yaw)))
    )
    presenter._head_model_matrix[:3, 3] = head
    presenter._head_forward_w = -presenter._head_model_matrix[:3, 2]
    pose = presenter._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
    relative = pose[:3, 3] - head
    expected_drop = np.sin(np.deg2rad(35.0)) * 1.50
    expected_radius = np.cos(np.deg2rad(35.0)) * 1.50
    assert relative[1] == pytest.approx(-expected_drop)
    assert np.linalg.norm(relative[[0, 2]]) == pytest.approx(expected_radius)
    assert np.linalg.norm(relative) == pytest.approx(1.50)
    heading = np.asarray((-np.sin(yaw), 0.0, -np.cos(yaw)))
    assert relative[[0, 2]] / np.linalg.norm(relative[[0, 2]]) == pytest.approx(heading[[0, 2]])
    toward_head = head - pose[:3, 3]
    toward_head /= np.linalg.norm(toward_head)
    assert float(np.dot(pose[:3, 2], toward_head)) == pytest.approx(1.0, abs=1e-5)


def test_navigation_survives_background_passthrough_toggle():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    presenter._toggle_navigation_menu()
    before = presenter._navigation_bar_spec()
    presenter._passthrough_backdrop = True
    after = presenter._navigation_bar_spec()
    assert before is not None and after is not None
    assert after[0] == "navigation_bar"


def test_navigation_rail_stays_world_anchored_when_head_and_screen_move():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((1.0, 1.4, 0.5))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    screen = ((0.0, 1.2, -3.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen = screen
    presenter._toggle_navigation_menu()
    first = presenter._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
    first_local = np.linalg.inv(presenter._head_model_matrix) @ first

    presenter._head_position_w = np.asarray((-0.5, 1.8, -0.3))
    presenter._head_model_matrix = np.eye(4)
    yaw = np.deg2rad(35.0)
    presenter._head_model_matrix[:3, :3] = np.asarray(
        ((np.cos(yaw), 0.0, np.sin(yaw)), (0.0, 1.0, 0.0), (-np.sin(yaw), 0.0, np.cos(yaw)))
    )
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._filament_screen = ((3.0, 2.0, -8.0), 3.5, 2.0, (10.0, -4.0, 0.0))
    second = presenter._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
    second_local = np.linalg.inv(presenter._head_model_matrix) @ second

    assert second[:3, 3] == pytest.approx(first[:3, 3])
    assert second[:3, :3] == pytest.approx(first[:3, :3])
    assert not np.allclose(first_local[:3, 3], second_local[:3, 3])


def test_navigation_settings_button_opens_the_full_menu():
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    presenter._activate_navigation_button(SETTINGS_BUTTON, 0)
    assert presenter._settings_menu.visible
    assert presenter._settings_menu_pose is not None


def test_navigation_panel_owns_the_circle_cursor_and_blocks_the_screen_ray(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    presenter._window_cursor_hits = (None, None)
    presenter._window_cursor_panels = (None, None)
    monkeypatch.setattr(presenter, "_navigation_ray_hit", lambda _hand: (0.5, 0.5, 0.9))
    monkeypatch.setattr(presenter, "_menu_claims_hand", lambda _hand: False)
    monkeypatch.setattr(presenter, "_controller_interaction_ray", lambda _hand: (np.zeros(3), np.array((0.0, 0.0, -1.0))))
    specs = presenter._cursor_overlay_specs(build_cursor_rgba(), presenter._filament_screen_pose_mat4(), presenter._head_position_w)
    assert [spec[0] for spec in specs] == ["laser_cursor_0", "laser_cursor_1"]
    assert presenter._navigation_claims_hand(0)


def test_settings_menu_only_opens_above_the_navigation_rail(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    presenter._settings_menu_world_size = SETTINGS_MENU_WORLD_SIZE
    navigation = presenter._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
    menu = presenter._navigation_menu_pose()
    local_delta = navigation[:3, :3].T @ (menu[:3, 3] - navigation[:3, 3])
    assert local_delta[1] >= NAVIGATION_WORLD_SIZE[1] * 0.5 + SETTINGS_MENU_WORLD_SIZE[1] * 0.5

    inputs = {"trigger": 0.9}
    monkeypatch.setattr(presenter, "_controller_input", lambda _hand: inputs)
    monkeypatch.setattr(presenter, "_screen_ray_hit_for_hand", lambda _hand: None)
    presenter._keyboard_visible = False
    assert not presenter._handle_settings_menu_input()
    assert not presenter._settings_menu.visible


def test_seat_navigation_cycles_authored_room_seats_and_persists(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_view_poses = (
        {"name": "Front"},
        {"name": "Middle"},
        {"name": "Back"},
    )
    presenter._filament_view_pose_index = 1
    presenter._settings_menu_values["room:seat_index"] = 1
    applied = []
    persisted = []

    def apply_seat(index):
        applied.append(index)
        presenter._filament_view_pose_index = index
        presenter._settings_menu_values["room:seat_index"] = index

    monkeypatch.setattr(presenter, "_apply_settings_menu_seat", apply_seat)
    monkeypatch.setattr(
        presenter,
        "_queue_openxr_setting_persistence",
        lambda key, value, **kwargs: persisted.append((key, value, kwargs)),
    )
    monkeypatch.setattr(presenter, "_overlay_language", lambda: "CN")
    monkeypatch.setattr(
        presenter,
        "_cycle_shortcut_screen_preset",
        lambda: pytest.fail("screen preset cycle must not run in a room"),
    )

    assert presenter._activate_seat_or_screen_preset() is True
    assert presenter._activate_seat_or_screen_preset() is True
    assert presenter._activate_seat_or_screen_preset() is True

    assert applied == [2, 0, 1]
    assert [item[:2] for item in persisted] == [
        ("room:seat_index", 2),
        ("room:seat_index", 0),
        ("room:seat_index", 1),
    ]
    assert all(item[2] == {"flush": True} for item in persisted)
    assert presenter._preset_name_overlay == "座位: 中"


def test_seat_navigation_falls_back_to_screen_presets_without_a_room(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_view_poses = ()
    preset_cycles = []
    persisted = []
    monkeypatch.setattr(
        presenter,
        "_cycle_shortcut_screen_preset",
        lambda: preset_cycles.append(True),
    )
    monkeypatch.setattr(
        presenter,
        "_persist_screen_state",
        lambda **kwargs: persisted.append(kwargs),
    )
    monkeypatch.setattr(
        presenter,
        "_apply_settings_menu_seat",
        lambda _index: pytest.fail("seat switching must not run without a room"),
    )

    assert presenter._activate_seat_or_screen_preset() is True
    assert preset_cycles == [True]
    assert persisted == [{"force": True}]


def test_controller_y_double_tap_dispatch_reuses_sofa_seat_preset_action(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    activated = []
    monkeypatch.setattr(
        presenter,
        "_activate_seat_or_screen_preset",
        lambda: activated.append(True),
    )

    presenter._dispatch_controller_shortcut("activate_seat_or_screen_preset")

    assert activated == [True]


def test_seat_navigation_tooltip_switches_between_seat_and_screen_preset(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._navigation_hover = SEAT_BUTTON
    presenter._filament_view_poses = (
        {"name": "Front"},
        {"name": "Middle"},
        {"name": "Back"},
    )
    presenter._filament_view_pose_index = 1
    monkeypatch.setattr(presenter, "_overlay_language", lambda: "CN")

    _active, tooltip = presenter._navigation_button_states()
    assert tooltip == "座位 · 中"

    presenter._filament_view_poses = ()
    presenter._shortcut_screen_preset_index = 5
    _active, tooltip = presenter._navigation_button_states()
    assert tooltip == "屏幕预设 · Headset Recommended"


@pytest.mark.parametrize(
    ("button", "expected"),
    [(DEPTH_BUTTON, [0.75, 1.0, 0.0, 0.25, 0.5]),
     (CURVED_SCREEN_BUTTON, [0.72, 0.0, 0.72])],
)
def test_navigation_cycles_strength_and_updates_settings(monkeypatch, button, expected):
    p = OpenXrVulkanPresenter()
    p._head_position_w = np.asarray((0.0, 1.3, 0.0))
    p._head_model_matrix = np.eye(4)
    p._head_model_matrix[:3, 3] = p._head_position_w
    p._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    p._navigation_open = True
    p._filament_screen = ((0.0, 1.3, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    p._aim_mat_l = np.eye(4)
    p._settings_menu_values["depth_strength"] = 0.5
    inputs = {"trigger": 0.0}
    sent = []
    u, v = next((u, v) for key, u, v in navigation_bar_button_centers() if key == button)
    monkeypatch.setattr(p, "_controller_input", lambda hand: inputs if hand == 0 else {})
    monkeypatch.setattr(p, "_menu_claims_hand", lambda _hand: False)
    monkeypatch.setattr(p, "_navigation_ray_hit", lambda _hand: (u, v, 0.9))
    monkeypatch.setattr(p, "_pulse_haptic", lambda *_a, **_kw: None)
    monkeypatch.setattr(p, "_on_controller_shortcut", lambda action, **kw: sent.append((action, kw)) or True)
    monkeypatch.setattr(p, "_persist_screen_state", lambda **_kw: None)
    for target in expected:
        inputs["trigger"] = 0.0
        assert not p._handle_navigation_bar_input()
        inputs["trigger"] = 0.9
        assert p._handle_navigation_bar_input()
        if button == CURVED_SCREEN_BUTTON:
            inputs["trigger"] = 0.0
            assert p._handle_navigation_bar_input()
        if button == DEPTH_BUTTON:
            assert p._settings_menu_values["depth_strength"] == pytest.approx(target)
            assert sent[-1] == ("set_runtime_setting", {"name": "depth_strength", "value": target, "persist": True})
        else:
            assert p._screen_curve_half_angle == pytest.approx(target)
            assert p._settings_menu_values["screen:curve_half_angle"] == pytest.approx(target)
        if button == DEPTH_BUTTON:
            inputs["trigger"] = 0.0
            assert p._handle_navigation_bar_input()


def _rail_under_ray(monkeypatch, button):
    """A presenter whose left ray rests on ``button``, with a controllable clock."""
    import xr_viewer.core_openxr_vulkan as core

    p = OpenXrVulkanPresenter()
    p._navigation_open = True
    u, v = next((u, v) for key, u, v in navigation_bar_button_centers() if key == button)
    state = {"trigger": 0.0, "uv": (u, v), "now": 100.0}
    sent = []
    monkeypatch.setattr(core.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(p, "_controller_input", lambda hand: {"trigger": state["trigger"]} if hand == 0 else {})
    monkeypatch.setattr(p, "_menu_claims_hand", lambda _hand: False)
    monkeypatch.setattr(p, "_navigation_ray_hit", lambda hand: (*state["uv"], 0.9) if hand == 0 else None)
    monkeypatch.setattr(p, "_pulse_haptic", lambda *_a, **_kw: None)
    monkeypatch.setattr(p, "_on_controller_shortcut", lambda action, **kw: sent.append((action, kw)) or True)

    def step(trigger, uv=None, advance=0.0):
        state["trigger"] = trigger
        state["uv"] = uv or state["uv"]
        state["now"] += advance
        return p._handle_navigation_bar_input()

    return p, step, sent


def test_navigation_soft_edges_short_press_toggles_and_keeps_the_last_width(monkeypatch):
    p, step, sent = _rail_under_ray(monkeypatch, SOFT_EDGE_BUTTON)

    step(0.9)
    step(0.0, advance=0.1)
    assert p._screen_feather == pytest.approx(0.08)
    p._set_screen_feather(0.123)
    step(0.9)
    step(0.0, advance=0.1)
    assert p._screen_feather == 0.0
    step(0.9)
    step(0.0, advance=0.1)
    assert p._screen_feather == pytest.approx(0.123)
    assert not p._navigation_slider
    assert sent[-1] == ("persist_openxr_screen_feather", {"percent": 12.3})


def test_navigation_long_press_opens_a_slider_that_saves_on_release(monkeypatch):
    p, step, sent = _rail_under_ray(monkeypatch, SOFT_EDGE_BUTTON)
    left, right = NAVIGATION_SLIDER_TRACK

    step(0.9)
    step(0.9, advance=0.6)
    assert p._navigation_slider == SOFT_EDGE_BUTTON
    assert p._screen_feather == 0.0  # holding opens the slider without toggling
    step(0.0)
    step(0.0)

    step(0.9, uv=(right, 0.5))
    assert p._screen_feather == pytest.approx(0.15)
    step(0.9, uv=((left + right) / 2, 0.5))
    assert p._screen_feather == pytest.approx(0.075, abs=0.001)
    assert sent == []  # nothing is written while dragging
    step(0.0)
    assert [action for action, _kw in sent] == ["persist_openxr_screen_feather"]

    done = next(u / 1000 for u in range(1000) if navigation_slider_at(u / 1000, 0.5) == "done")
    step(0.9, uv=(done, 0.5))
    assert p._navigation_slider == ()


def test_navigation_slider_steps_with_plus_and_closes_with_the_rail(monkeypatch):
    p, step, _sent = _rail_under_ray(monkeypatch, CURVED_SCREEN_BUTTON)
    step(0.9)
    step(0.9, advance=0.6)
    step(0.0)
    step(0.0)
    plus = next(u / 1000 for u in range(1000) if navigation_slider_at(u / 1000, 0.5) == "plus")

    step(0.9, uv=(plus, 0.5))
    step(0.0)
    assert p._screen_curve_half_angle == pytest.approx(np.deg2rad(1.0))

    p._toggle_navigation_menu()
    assert p._navigation_slider == ()


def test_navigation_press_slid_off_the_icon_does_nothing(monkeypatch):
    p, step, sent = _rail_under_ray(monkeypatch, SOFT_EDGE_BUTTON)

    step(0.9)
    step(0.9, uv=(0.0, 0.0), advance=0.6)
    step(0.0)

    assert p._screen_feather == 0.0
    assert not p._navigation_slider
    assert sent == []


@pytest.mark.parametrize("slider", [False, True])
def test_navigation_rail_follows_the_hand_pulling_the_trigger(monkeypatch, slider):
    p, _step, _sent = _rail_under_ray(monkeypatch, CURVED_SCREEN_BUTTON)
    if slider:
        p._navigation_slider = CURVED_SCREEN_BUTTON
        minus, plus = (
            next(u / 1000 for u in range(1000) if navigation_slider_at(u / 1000, 0.5) == part)
            for part in ("minus", "plus")
        )
        hits = {0: (minus, 0.5, 0.5), 1: (plus, 0.5, 0.9)}
    else:
        centers = {key: (u, v) for key, u, v in navigation_bar_button_centers()}
        hits = {0: (*centers[KEYBOARD_BUTTON], 0.5), 1: (*centers[GLOW_BUTTON], 0.9)}
    triggers = [0.0, 0.0]
    acted = []
    monkeypatch.setattr(p, "_controller_input", lambda hand: {"trigger": triggers[hand]})
    monkeypatch.setattr(p, "_navigation_ray_hit", lambda hand: hits[hand])
    monkeypatch.setattr(p, "_activate_navigation_button", lambda key, hand: acted.append((key, hand)))
    monkeypatch.setattr(p, "_set_navigation_slider_value", lambda value, **_kw: acted.append((value, 1)))

    # The other hand rests nearer the rail; the farther one clicks twice.
    for value in (0.0, 0.9, 0.0, 0.0, 0.9, 0.0):
        triggers[1] = value
        p._handle_navigation_bar_input()

    assert acted == [(1.0, 1) if slider else (GLOW_BUTTON, 1)] * 2


def test_meta_style_marks_leave_panel_and_edge_midpoints_clear():
    margins = (8, 8)
    scale = HANDLE_ATLAS_SCALE
    corners = ((0, 1), (2, 1), (0, 3), (2, 3))
    atlas = window_handles_rgba(margins, visible_corners=corners)
    alpha = atlas[:, :, 3]
    # The only marks are the four arcs and the short centered display bar.
    for y in (slice(3 * scale, 16 * scale), slice(182 * scale, 192 * scale)):
        for x in (slice(20 * scale, 46 * scale), slice(338 * scale, 364 * scale)):
            assert alpha[y, x].max() > 60
    assert not (alpha[20 * scale:176 * scale, 39 * scale:345 * scale] > 8).any()
    assert not alpha[:24 * scale, 140 * scale:244 * scale].any()
    assert not alpha[70 * scale:115 * scale, :39 * scale].any()
    assert not alpha[70 * scale:115 * scale, 345 * scale:].any()
    assert alpha[192 * scale:204 * scale, 168 * scale:216 * scale].max() > 60
    assert not alpha[192 * scale:204 * scale, 65 * scale:120 * scale].any()
    hovered = window_handles_rgba(margins, (0, 1), visible_corners=corners)[:, :, 3]
    grabbed = window_handles_rgba(margins, (0, 1), True, visible_corners=corners)[:, :, 3]
    top_left = np.s_[:20 * scale, :60 * scale]
    assert hovered[top_left].max() > alpha[top_left].max() + 80
    assert grabbed[top_left].sum() > hovered[top_left].sum()
    assert np.array_equal(hovered[:, 60 * scale:], alpha[:, 60 * scale:])
    ys, xs = np.where(alpha[top_left] > 60)
    assert np.ptp(xs) >= 10 * scale and np.ptp(ys) >= 9 * scale


def test_handle_atlas_bakes_solid_hidpi_strokes():
    corners = ((0, 1), (2, 1), (0, 3), (2, 3))
    atlas = window_handles_rgba((8, 8), (), False, visible_corners=corners)
    height, width = atlas.shape[:2]
    # The atlas keeps the original 16:9 authoring grid at the hi-dpi scale.
    assert (width, height) == (384 * HANDLE_ATLAS_SCALE, 216 * HANDLE_ATLAS_SCALE)
    alpha = atlas[:, :, 3].astype(int)
    # A 0.55%-of-width stroke must survive as solid ink, not a one-texel smear.
    column = alpha[int(height * 0.88):int(height * 0.95), width // 2]
    assert column.max() == 144
    assert int((column >= 0.95 * 144).sum()) >= 1.5 * HANDLE_ATLAS_SCALE
    arc = alpha[: int(height * 0.10), : int(width * 0.08)]
    ink = arc[arc > 8]
    assert ink.max() == 144
    assert float((ink >= 0.95 * 144).mean()) >= 0.6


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
    bar_profile = atlas[192 * HANDLE_ATLAS_SCALE:205 * HANDLE_ATLAS_SCALE, 192 * HANDLE_ATLAS_SCALE, 3].astype(int)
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
    s = rgba.shape[1] // 384
    assert not rgba[75 * s:115 * s, 345 * s:, 3].any()  # No edge glint in the texture.
    assert not rgba[:25 * s, :, 3].any()
    assert presenter._window_cursor_hits == (None, tuple(hits))
    pose = presenter._filament_screen_pose_mat4()
    cursor = build_cursor_rgba()
    specs = presenter._cursor_overlay_specs(cursor, pose, np.zeros(3))
    assert [spec[0] for spec in specs if spec[0].endswith("_1")] == ["laser_cursor_1"]
    ring = specs[-1][1]
    # The hit ring keeps a solid white centre wherever the ray lands.
    assert ring[32, 32].tolist() == [255, 255, 255, 235]
    assert np.unique(ring[ring[:, :, 3] > 0], axis=0).tolist() == [
        [80, 180, 255, 235],
        [255, 255, 255, 235],
    ]
    assert specs[-1][2] == pytest.approx((1.2576, 1.0, -1.989))
    presenter._rocm_openxr_runtime_active = True
    assert presenter._filter_tool_quad_specs_for_runtime([("laser_cursor_0",), ("laser_cursor_1",)]) == [
        ("laser_cursor_1",),
    ]

    hits[:] = [0.02, 0.98]
    assert not presenter._handle_screen_window_input(allow_hover=True)
    rgba = presenter._screen_exterior_handle_spec()[1]
    assert rgba[:18 * s, :60 * s, 3].any()
    assert not rgba[:25 * s, 60 * s:, 3].any()
    assert not rgba[75 * s:115 * s, 345 * s:, 3].any()
    assert presenter._window_handle_hover == ()
    assert presenter._window_cursor_hits == (None, None)

    hits[:] = [0.5, 0.5]
    assert not presenter._handle_screen_window_input(allow_hover=True)
    rgba = presenter._screen_exterior_handle_spec()[1]
    # Navigation no longer lives on the screen plane. The only exterior mark
    # below the panel is the centered move bar.
    assert not rgba[:150 * s, :, 3].any()
    assert not rgba[175 * s:182 * s, :, 3].any()
    assert not rgba[175 * s:192 * s, 60 * s:330 * s, 3].any()
    assert rgba[192 * s:205 * s, 168 * s:216 * s, 3].any()


def test_keyboard_exposes_only_its_bottom_drag_handle(monkeypatch):
    presenter = OpenXrVulkanPresenter()
    screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (12.0, -6.0, 0.0))
    presenter._filament_screen = screen
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    presenter._head_forward_w = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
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
    # Both panels are probed so each keeps its own hover; this fixture has no
    # screen hit and the grab must still land on the keyboard panel.
    monkeypatch.setattr(presenter, "_screen_ray_hit", lambda *a, **kw: None)
    monkeypatch.setattr(
        presenter, "_persist_screen_state", lambda **kw: pytest.fail("keyboard must not persist screen")
    )

    inputs["trigger"] = 0.82
    assert not presenter._handle_screen_window_input(allow_hover=True)  # ordinary key presses pass through
    # The visible keyboard shows its handles without waiting for a hover.
    assert presenter._keyboard_exterior_handle_spec(pose) is not None
    assert presenter._keyboard_plane_hit(origin, direction) == pytest.approx((0.0, 0.0), abs=1e-6)
    inputs["trigger"] = 0.0
    origin += basis @ np.array((0.0, -0.63 * height, 0.0))
    assert not presenter._handle_screen_window_input(allow_hover=True)
    spec = presenter._keyboard_exterior_handle_spec(pose)
    assert spec is not None and len(spec[4]) == 4  # stays planar even on a curved screen
    # The screen keeps its handles while the keyboard is up (this presenter
    # has none configured, so the spec stays empty).
    # The screen bar stays hidden because this ray is on the keyboard.
    assert presenter._screen_exterior_handle_spec() is None
    # With the keyboard up, the hover belongs to the keyboard bar and the
    # screen bar stays unhighlighted: the two never share one flag.
    assert presenter._keyboard_handle_hover == MOVE_HANDLE
    assert presenter._window_handle_hover == ()

    presenter._frame_now += 0.30
    assert presenter._keyboard_exterior_handle_spec(pose) is None
    # Moving the ray back to the keyboard reveals its bar again.
    origin = center + 2.0 * basis[:, 2]
    assert not presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._keyboard_exterior_handle_spec(pose) is not None
    origin = center + 2.0 * basis[:, 2] + basis @ np.array((0.0, -0.63 * height, 0.0))
    assert not presenter._handle_screen_window_input(allow_hover=True)

    inputs["trigger"] = 0.82
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._window_handle_grab.keyboard
    assert resets == [{"desktop_only": True}]
    delta = basis @ np.array((0.25, 0.12, -0.30))
    origin += delta
    assert presenter._handle_screen_window_input(allow_hover=True)
    radius = np.linalg.norm(center - presenter._head_position_w)
    radius += accelerated_drag_distance(float(np.dot(delta, center - presenter._head_position_w) / radius))
    assert np.linalg.norm(presenter._keyboard_pose_mat4()[:3, 3] - presenter._head_position_w) == pytest.approx(radius)
    assert presenter._keyboard_width == width
    assert presenter._filament_screen == screen

    inputs["trigger"] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._handle_screen_window_input(allow_hover=True)  # release can't click through
    assert presenter._window_handle_grab is None
    monkeypatch.setattr(presenter, "_persist_screen_state", lambda **_kw: None)
    presenter._set_screen_crop_enabled(True)
    presenter._screen_crop_editing = True
    # Crop is the screen's own mode: it swaps the screen's handles for crop
    # grips and leaves the keyboard's handles alone.
    assert presenter._keyboard_exterior_handle_spec(pose) is None
    assert presenter._screen_exterior_handle_spec() is not None
    crop_texture = presenter._screen_exterior_handle_spec()[1]
    assert not np.array_equal(crop_texture, spec[1])


def test_keyboard_grip_stick_adjusts_size_and_radius():
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.array((0.0, 1.4, 0.0))
    presenter._head_model_matrix = np.eye(4)
    presenter._head_model_matrix[:3, 3] = presenter._head_position_w
    presenter._dispatch_controller_shortcut("toggle_keyboard")
    width = presenter._keyboard_width
    for _ in range(30):
        presenter._apply_keyboard_grip_stick({"joystick_x": 1.0, "joystick_y": 0.0})
    assert presenter._keyboard_width > width
    assert presenter._keyboard_height / presenter._keyboard_width == pytest.approx(0.3)

    width = presenter._keyboard_width
    radius = presenter._window_handle_radial_distance("keyboard")
    for _ in range(30):
        presenter._apply_keyboard_grip_stick({"joystick_x": 0.0, "joystick_y": -1.0})
    assert presenter._keyboard_width == pytest.approx(width)
    assert presenter._window_handle_radial_distance("keyboard") > radius


@pytest.mark.parametrize("button", ["trigger", "grip"])
def test_main_screen_bar_uses_the_grabbing_hands_stick_for_size_and_distance(monkeypatch, button):
    presenter = OpenXrVulkanPresenter()
    writes = {}

    def save(action, *, environment, state):
        assert action == "persist_openxr_screen_state"
        writes[environment] = state
        return True

    presenter._on_controller_shortcut = save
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
    moving_distance = presenter._filament_screen
    assert np.linalg.norm(moving_distance[0] - presenter._head_position_w) > (
        np.linalg.norm(position - presenter._head_position_w)
    )
    assert moving_distance[1:3] == (width, height)
    assert presenter._window_handle_distance_target is not None

    # Releasing the stick while the trigger/grip still holds the bar must keep
    # executing the target distance instead of stopping at the intermediate pose.
    buttons["joystick_y"] = 0.0
    for _ in range(120):
        assert presenter._handle_screen_window_input(allow_hover=True)
    after_distance = presenter._filament_screen
    assert np.linalg.norm(after_distance[0] - presenter._head_position_w) > (
        np.linalg.norm(moving_distance[0] - presenter._head_position_w)
    )
    assert presenter._window_handle_distance_target is None

    # Releasing the trigger/grip then commits the final distance.
    buttons[button] = 0.0
    assert presenter._handle_screen_window_input(allow_hover=True)
    assert presenter._filament_screen == after_distance
    saved = writes[presenter._filament_screen_state_environment]
    assert saved["position"] == pytest.approx(after_distance[0])
    assert saved["width"] == pytest.approx(after_distance[1])

    restored = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(filament_screen_states=writes)
    )
    restored._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    restored._filament_screen_state_environment = (
        presenter._filament_screen_state_environment
    )
    restored._head_position_w = presenter._head_position_w
    restored._head_forward_w = np.asarray((0.0, 0.0, -1.0))
    restored._head_model_matrix = np.eye(4)
    restored._initialize_filament_screen_from_head()
    assert restored._filament_screen == after_distance


def test_handle_distance_target_keeps_the_full_screen_linear_range():
    presenter = OpenXrVulkanPresenter()
    presenter._filament_screen = ((0.0, 1.4, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._head_position_w = np.asarray((0.0, 1.4, 0.0), dtype=np.float64)
    presenter._last_frame_dt = 0.05

    for _ in range(100):
        presenter._advance_window_handle_distance_target("screen", -1.0)
    distance = presenter._window_handle_radial_distance("screen")
    assert distance is not None
    assert distance > 10.0
    assert distance <= MAX_SCREEN_DISTANCE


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


def test_navigation_curve_slider_icon_switches_the_curve_90_degrees(monkeypatch):
    p, step, _sent = _rail_under_ray(monkeypatch, CURVED_SCREEN_BUTTON)
    step(0.9)
    step(0.9, advance=0.6)
    step(0.0)
    step(0.0)
    icon = next(u / 1000 for u in range(1000) if navigation_slider_at(u / 1000, 0.5) == "icon")
    assert not p._screen_curved
    off = p._navigation_slider_texture()

    # On a flat screen the switch also restores the curve, so it shows at once.
    step(0.9, uv=(icon, 0.5))
    step(0.0)
    assert p._screen_curve_is_vertical()
    assert p._screen_curve_half_angle == pytest.approx(p._DEFAULT_SCREEN_CURVE_HALF_ANGLE)
    assert not np.array_equal(p._navigation_slider_texture(), off)

    step(0.9, uv=(icon, 0.5))
    step(0.0)
    assert p._screen_curved
    assert not p._screen_curve_is_vertical()
    assert p._navigation_slider == CURVED_SCREEN_BUTTON


def test_navigation_feather_slider_icon_is_not_a_switch(monkeypatch):
    p, step, sent = _rail_under_ray(monkeypatch, SOFT_EDGE_BUTTON)
    step(0.9)
    step(0.9, advance=0.6)
    step(0.0)
    step(0.0)
    icon = next(u / 1000 for u in range(1000) if navigation_slider_at(u / 1000, 0.5) == "icon")

    step(0.9, uv=(icon, 0.5))
    step(0.0)

    assert p._screen_feather == 0.0
    assert not p._screen_curved
    assert sent == []


def test_navigation_rail_turns_the_curve_icon_while_the_curve_is_vertical():
    upright = navigation_bar_rgba((), (CURVED_SCREEN_BUTTON,), "")
    turned = navigation_bar_rgba((), (CURVED_SCREEN_BUTTON,), "", True)
    _key, u, v = next(c for c in navigation_bar_button_centers() if c[0] == CURVED_SCREEN_BUTTON)
    x, y = round(u * NAVIGATION_TEXTURE_SIZE[0]), round((1.0 - v) * NAVIGATION_TEXTURE_SIZE[1])
    icon = (slice(y - 36, y + 36), slice(x - 36, x + 36))

    changed = np.argwhere(np.any(upright != turned, axis=-1))
    assert changed.size
    assert np.abs(changed - (y, x)).max() <= 38  # only that icon changed
    assert np.abs(turned[icon].astype(int) - np.rot90(upright[icon]).astype(int)).mean() < 6.0
