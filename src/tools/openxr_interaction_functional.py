"""Exercise shipped interaction routing in a real OpenXR-Simulator session.

Select the local simulator with XR_RUNTIME_JSON before running this script.
Controller snapshots are scripted; OpenXR, rendering and the frame loop are
real. Use --inspect-seconds to leave the result visible for MCP inspection.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "desktop2stereo"))

from app_runtime.output_contract import VulkanStereoOutputFrame
from viewer.vulkan_resources import VulkanTransientImage
from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter
from xr_viewer.panel_placement import panel_view_rect, view_rect
from xr_viewer.screen_handles import (
    CURVED_SCREEN_BUTTON,
    DEPTH_BUTTON,
    MOVE_HANDLE,
    NAVIGATION_WORLD_SIZE,
    SETTINGS_BUTTON,
    navigation_bar_button_centers,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-seconds", type=float, default=0.0)
    args = parser.parse_args()
    runtime = os.environ.get("XR_RUNTIME_JSON", "")
    if "openxr_simulator" not in runtime.lower():
        parser.error("Select the local OpenXR-Simulator runtime with XR_RUNTIME_JSON")
    bridge = ROOT / "src/desktop2stereo/xr_viewer/native/windows/filament_bridge.dll"
    p = OpenXrVulkanPresenter(OpenXrVulkanConfig(filament_bridge_path=str(bridge)))
    results = []

    def check(name, condition, detail=""):
        results.append(bool(condition))
        print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}", flush=True)

    p.initialize()
    source = None
    try:
        for _ in range(30):
            p.run_frame()
        source = VulkanTransientImage(
            p.vulkan, 640, 360, format=p.vulkan.vk.VK_FORMAT_R8G8B8A8_SRGB, label="interaction-test-source",
        )
        ready = p.vulkan.clear_color_image(source.image, (0.08, 0.12, 0.18, 1.0))
        p.submit_output(VulkanStereoOutputFrame(
            1, time.perf_counter(), source.resource, source.resource, ready_timeline=ready,
        ))
        for _ in range(10):
            p.run_frame()
        check("real OpenXR session", p.session_running and p.frame_count >= 30)
        # Preserve real action/pose sampling for the final MCP-controlled view.
        real_sync, real_aim, real_grip = p._sync_controller_inputs, p._update_aim_poses, p._update_grip_poses
        real_ray = p._controller_interaction_ray
        real_screen_hit = p._screen_ray_hit_for_hand
        real_keyboard_hit = p._hand_keyboard_hit
        p._sync_controller_inputs = lambda *_: None
        p._update_aim_poses = lambda *_: None
        p._update_grip_poses = lambda *_: None
        # Never inject scripted mouse or keyboard events into the user's desktop.
        p._physical_input_has_priority = lambda *a, **kw: True
        p._handle_keyboard_input = lambda: None
        rays = [None, None]
        p._controller_interaction_ray = lambda hand, **_: rays[hand] or (None, None)
        head = np.asarray(p._head_position_w).copy()

        def reset():
            p._controller_inputs = ({}, {})
            p._reset_controller_interaction_state()
            p._clear_screen_window_handles()
            p._settings_menu.close()
            p._reset_tool_panel_layout_for_scene()
            p._tool_panels_recall_pending = False
            p._navigation_open = False
            p._navigation_pose_world = None
            p._screen_crop_editing = False
            p._crop_menu_page_active = False
            p._crop_wait_for_release = False
            p._window_handles_wait_for_release = False
            p._keyboard_visible = False
            p._screen_curved = False
            p._filament_screen = (tuple(head + (0., 0., -3.)), 2.4, 1.35, (0., 0., 0.))
            p._filament_screen_head_initialized = True
            p._aim_mat_l = None
            p._aim_mat_r = np.eye(4)
            p._grip_mat_l = None
            p._grip_mat_r = np.eye(4)
            p._grip_mat_r[:3, 3] = head + (0., 0., -0.5)
            rays[:] = [None, None]

        def aim(hand, target):
            grip = p._grip_mat_l if hand == 0 else p._grip_mat_r
            origin = grip[:3, 3].copy()
            direction = np.asarray(target) - origin
            rays[hand] = (origin, direction / np.linalg.norm(direction))

        def aim_navigation_button(button):
            p._navigation_open = True
            p._navigation_pose_world = None
            pose = p._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
            u, v = button_centers[button]
            local = np.asarray(
                ((u - 0.5) * NAVIGATION_WORLD_SIZE[0],
                 (v - 0.5) * NAVIGATION_WORLD_SIZE[1], 0.0)
            )
            aim(1, pose[:3, 3] + pose[:3, :3] @ local)

        def frames(count=1):
            for _ in range(count):
                p.run_frame()
            if p._last_controller_input_error:
                raise RuntimeError(p._last_controller_input_error)

        # Every open places the angularly sized tools without covering the screen.
        reset()
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._open_settings_menu()
        keyboard_pose = p._keyboard_pose_mat4()
        menu_pose = p._settings_menu_matrix()
        nav = p._screen_uv_to_world(0.5, -0.24)
        rect = panel_view_rect(p._head_model_matrix, keyboard_pose, (p._keyboard_width, p._keyboard_height))
        view = view_rect(p._head_fovs)
        check("keyboard fills 51.2 percent of view", abs((rect[2] - rect[0]) / (view[2] - view[0]) - 0.512) < 0.01)
        check("keyboard below eye level", keyboard_pose[1, 3] < head[1])
        check("keyboard at navigation distance", abs(np.linalg.norm(keyboard_pose[:3, 3] - head) - np.linalg.norm(nav - head)) < 0.001)
        screen_rect = panel_view_rect(
            p._head_model_matrix,
            p._filament_screen_pose_mat4(),
            p._filament_screen[1:3],
        )
        menu_rect = panel_view_rect(
            p._head_model_matrix,
            menu_pose,
            p._settings_menu_world_size,
        )
        menu_overlap_x = max(
            0.0,
            min(menu_rect[2], screen_rect[2]) - max(menu_rect[0], screen_rect[0]),
        )
        menu_overlap_y = max(
            0.0,
            min(menu_rect[3], screen_rect[3]) - max(menu_rect[1], screen_rect[1]),
        )
        check(
            "settings opens without covering the screen",
            menu_overlap_x * menu_overlap_y < 1e-6,
        )

        # The removed keyboard corners have no hover or press target.
        p._settings_menu.close()
        keyboard_corner = keyboard_pose[:3, 3] + keyboard_pose[:3, :3] @ np.asarray(
            (p._keyboard_width * 0.56, p._keyboard_height * 0.56, 0.0)
        )
        aim(1, keyboard_corner)
        frames(2)
        p._controller_inputs[1]["trigger"] = 0.95
        frames(2)
        check(
            "keyboard corners are not interactive",
            p._window_handle_grab is None and p._keyboard_width > 0.95,
        )
        p._controller_inputs[1]["trigger"] = 0.0
        frames(2)

        # A real hit on the screen's bottom bar, then an 80-degree hand sweep.
        reset()
        aim(1, p._screen_uv_to_world(0.5, -0.13))
        frames()
        p._controller_inputs[1]["trigger"] = 0.95
        frames()
        check(
            "screen bottom bar selected",
            p._window_handle_grab is not None and p._window_handle_grab.handle == MOVE_HANDLE,
        )
        base_radius = np.linalg.norm(np.asarray(p._filament_screen[0]) - head)
        for angle in (20, 40, 60, 80, -20, -40, -60, -80, 0):
            a = math.radians(angle)
            rotation = np.array(((math.cos(a), 0., math.sin(a)), (0., 1., 0.), (-math.sin(a), 0., math.cos(a))))
            p._grip_mat_r[:3, :3] = rotation
            p._grip_mat_r[:3, 3] = head + rotation @ np.array((0., 0., -0.5))
            aim(1, head + rotation @ np.array((0., -0.85, -3.)))
            frames(2)
            radius = np.linalg.norm(np.asarray(p._filament_screen[0]) - head)
            check(f"spherical drag at {angle} degrees", abs(radius - base_radius) < 1e-5, f"radius={radius:.6f}")
        p._grip_mat_r[2, 3] -= 0.15
        frames(2)
        pushed = np.asarray(p._filament_screen[0]).copy()
        check("physical push changes distance", np.linalg.norm(pushed - head) > base_radius + 0.2)
        p._controller_inputs[1]["trigger"] = 0.
        frames(2)
        check("release preserves position", np.allclose(pushed, p._filament_screen[0]))

        # Menu opening must survive an already held trigger on the other hand.
        reset()
        p._controller_inputs[0]["trigger"] = 0.95
        p._open_settings_menu()
        frames(3)
        check("menu survives pre-existing trigger hold", p._settings_menu.visible)
        p._controller_inputs[0]["trigger"] = 0.
        frames(2)
        # Keep the menu at the side while gripping the screen with the right hand.
        menu = np.eye(4)
        menu[:3, 3] = head + (-1.2, 0., -1.)
        p._set_settings_menu_matrix(menu)
        aim(1, p._filament_screen[0])
        p._controller_inputs[1].update(grip=0.95, joystick_y=-1.)
        before = np.asarray(p._filament_screen[0]).copy()
        frames(40)
        check(
            "grip and stick work with visible menu",
            p._grip_target_r == "screen" and np.linalg.norm(np.asarray(p._filament_screen[0]) - before) > 0.01,
        )
        p._controller_inputs[1].clear()
        frames(2)

        # Short outside click reveals the navigation rail through the frame loop.
        reset()
        aim(1, head + (3., 0., -1.))
        frames(2)
        p._controller_inputs[1]["trigger"] = 0.95
        frames(3)
        p._controller_inputs[1]["trigger"] = 0.
        frames(3)
        check("blank trigger click opens navigation", p._navigation_open)
        p._navigation_open = False
        check("tool layers remain healthy", not p._tool_quads_dead)

        # Drive the production pointer router against the running OpenXR
        # presenter while replacing OS mouse injection with an event recorder.
        mouse_events = []
        saved_mouse_methods = {
            name: getattr(p, name)
            for name in (
                "_physical_input_has_priority", "_media_player_mode_active", "_sync_media_controller_mode",
                "_screen_ray_hit_for_hand", "_hand_keyboard_hit", "_navigation_claims_hand",
                "_menu_claims_hand", "_update_touch_contacts", "_cancel_touch_contacts",
                "_cursor_pixel_for_screen_uv", "_send_controller_mouse_button",
                "_physical_mouse_button_down", "_dispatch_controller_shortcut",
            )
        }
        try:
            p._physical_input_has_priority = lambda *a, **kw: False
            p._media_player_mode_active = lambda: False
            p._sync_media_controller_mode = lambda: None
            p._screen_ray_hit_for_hand = lambda hand: (0.5, 0.5) if hand == 1 else None
            p._hand_keyboard_hit = lambda _hand: False
            p._navigation_claims_hand = lambda _hand: False
            p._menu_claims_hand = lambda _hand: False
            p._update_touch_contacts = lambda *_args: False
            p._cancel_touch_contacts = lambda: None
            p._cursor_pixel_for_screen_uv = lambda *_args: (100, 100)
            p._send_controller_mouse_button = lambda button, down: mouse_events.append((button, down))
            p._physical_mouse_button_down = lambda _button: False
            dispatched = []
            p._dispatch_controller_shortcut = lambda action, **kw: dispatched.append((action, kw))
            p._reset_controller_interaction_state(desktop_only=True)

            p._controller_inputs = ({}, {"a_button": 1.0})
            p._handle_vulkan_pointer_input()
            p._handle_controller_shortcuts(controller_toggle_checked=True)
            check("A on desktop emits left click", mouse_events == [("left", True), ("left", False)])
            check("desktop A suppresses screen shortcut", not dispatched)
            time.sleep(0.36)
            p._screen_ray_hit_for_hand = lambda _hand: None
            p._handle_vulkan_pointer_input()
            check("A drag keeps press-time target", mouse_events[-1] == ("left", True))
            p._controller_inputs = ({}, {})
            p._handle_vulkan_pointer_input()
            p._handle_controller_shortcuts(controller_toggle_checked=True)
            check("A drag releases left mouse", mouse_events[-1] == ("left", False) and len(mouse_events) == 4)

            p._reset_controller_interaction_state(desktop_only=True)
            mouse_events.clear()
            p._screen_ray_hit_for_hand = lambda hand: (0.5, 0.5) if hand == 1 else None
            p._controller_inputs = ({}, {"a_button": 1.0})
            p._handle_vulkan_pointer_input()
            time.sleep(0.36)
            p._handle_vulkan_pointer_input()
            p._hand_keyboard_hit = lambda hand: hand == 1
            p._handle_vulkan_pointer_input()
            p._hand_keyboard_hit = lambda _hand: False
            p._handle_vulkan_pointer_input()
            p._controller_inputs = ({}, {})
            p._handle_vulkan_pointer_input()
            check(
                "keyboard UI takeover cancels and latches A until release",
                mouse_events == [
                    ("left", True), ("left", False), ("left", True), ("left", False),
                ],
            )

            p._reset_controller_interaction_state(desktop_only=True)
            mouse_events.clear()
            p._screen_ray_hit_for_hand = lambda hand: (0.5, 0.5) if hand == 1 else None
            p._controller_inputs = ({}, {"a_button": 1.0, "b_button": 1.0})
            p._handle_vulkan_pointer_input()
            check("A+B chord takes priority over mouse", mouse_events == [])

            p._reset_controller_interaction_state(desktop_only=True)
            p._controller_inputs = ({}, {"a_button": 1.0})
            p._screen_ray_hit_for_hand = lambda _hand: None
            p._frame_now += 0.1
            p._handle_vulkan_pointer_input()
            p._handle_controller_shortcuts(controller_toggle_checked=True)
            p._controller_inputs = ({}, {})
            p._frame_now += 0.1
            p._handle_vulkan_pointer_input()
            p._handle_controller_shortcuts(controller_toggle_checked=True)
            check(
                "off-screen A keeps short screen-shape shortcut",
                mouse_events == [] and any(action == "toggle_screen_shape" for action, _kw in dispatched),
            )
        finally:
            for name, method in saved_mouse_methods.items():
                setattr(p, name, method)
            p._controller_inputs = ({}, {})
            p._reset_controller_interaction_state(desktop_only=True)

        # Aim at each crop action through the real frame loop and require the
        # matching hover, cursor and rendered toolbar layer.
        reset()
        p._begin_crop_editing()
        p._crop_wait_for_release = False
        margins = p._screen_crop_handle_margins(p._effective_filament_screen())
        for index, action in enumerate(("Reset", "Auto", "Confirm", "Cancel")):
            aim(1, p._screen_uv_to_world(0.23 + index * 0.18, -1.5 * margins[1] / 64.0))
            frames(3)
            spec = p._screen_exterior_handle_spec()
            check(
                f"crop {action} hover and cursor",
                p._crop_action_hover == action and p._window_cursor_hits[1] is not None and spec is not None,
            )

        reset()
        p._screen_curved = False
        p._screen_curved = True
        p._screen_curve_half_angle = 0.72

        p._begin_crop_editing()
        p._crop_wait_for_release = False
        handle_layer_types = []
        make_tool_layer = p._make_tool_quad_layer

        def capture_crop_layer_type(entry, width, height, position, size, rotation, *, key=None, sub_image_rect=None):
            layer = make_tool_layer(entry, width, height, position, size, rotation, key=key, sub_image_rect=sub_image_rect)
            if key == "screen_crop_handles":
                handle_layer_types.append(type(layer).__name__)
            return layer

        p._make_tool_quad_layer = capture_crop_layer_type
        margins = p._screen_crop_handle_margins(p._effective_filament_screen())
        aim(1, p._screen_uv_to_world(0.23, -1.5 * margins[1] / 64.0))
        frames(3)
        check(
            "curved crop toolbar follows Cylinder surface",
            p._crop_action_hover == "Reset"
            and any("CylinderKHR" in layer_type for layer_type in handle_layer_types),
        )
        p._make_tool_quad_layer = make_tool_layer

        # Leave both tools visible together for the final composed-frame check.
        reset()
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._open_settings_menu()
        keyboard_position = p._keyboard_pose_mat4()[:3, 3]
        menu_position = p._settings_menu_matrix()[:3, 3]
        check(
            "keyboard and menu can be visible together",
            p._keyboard_visible and p._settings_menu.visible,
        )
        check(
            "default panels occupy separate regions",
            keyboard_position[1] < menu_position[1],
        )

        # Oversized virtual displays move tools to stable, visible head-view
        # anchors, where keyboard width remains tied to angular FOV.
        reset()
        p._filament_screen = (tuple(head + (0., 0., -20.)), 90.0, 50.625, (0., 0., 0.))
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._open_settings_menu()
        keyboard_pose = p._keyboard_pose_mat4()
        menu_pose = p._settings_menu_matrix()
        fov = view_rect(p._head_fovs)
        keyboard_rect = panel_view_rect(p._head_model_matrix, keyboard_pose, (p._keyboard_width, p._keyboard_height))
        menu_rect = panel_view_rect(p._head_model_matrix, menu_pose, p._settings_menu_world_size)
        check("oversized screen selects view-relative tools", p._screen_needs_view_panel_layout())
        check("keyboard remains within view below centre", fov[0] < keyboard_rect[0] < keyboard_rect[2] < fov[2] and fov[1] < keyboard_rect[1] < keyboard_rect[3] < fov[3])
        check("settings remains within view on right", fov[0] < menu_rect[0] < menu_rect[2] < fov[2] and fov[1] < menu_rect[1] < menu_rect[3] < fov[3])
        check("keyboard fills 51.2 percent of view width", abs((keyboard_rect[2] - keyboard_rect[0]) / (fov[2] - fov[0]) - 0.512) < 0.01)

        keyboard_width = p._keyboard_width
        p._set_window_handle_radial_distance("keyboard", 20.0)
        p._panel_custom_widths["keyboard"] = 2.0
        p._keyboard_width = 2.0
        p._keyboard_height = 2.0 * 384 / 1280
        keyboard_width = p._keyboard_width
        p._persist_panel_layout("keyboard")
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._dispatch_controller_shortcut("toggle_keyboard")
        frames(3)
        check(
            "keyboard distance adjustment persists after reopening",
            abs(p._window_handle_radial_distance("keyboard") - 20.0) < 0.001
            and abs(p._keyboard_width - keyboard_width) < 0.001,
        )
        p._saved_panel_layout["keyboard"]["position"] = (
            np.asarray(p._saved_panel_layout["keyboard"]["position"]) * 1.1
        ).tolist()
        saved_keyboard_world = (
            p._head_panel_view_matrix()
            @ np.append(p._saved_panel_layout["keyboard"]["position"], 1.0)
        )[:3]
        distant_saved_radius = float(
            np.linalg.norm(saved_keyboard_world - p._head_panel_view_matrix()[:3, 3])
        )
        p._panel_user_placed.discard("keyboard")
        p._panel_restored.discard("keyboard")
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._dispatch_controller_shortcut("toggle_keyboard")
        frames(3)
        restored_keyboard_radius = p._window_handle_radial_distance("keyboard")
        check(
            "distant saved keyboard pose restores without distance clamping",
            abs(restored_keyboard_radius - distant_saved_radius) < 0.001,
            f"radius={restored_keyboard_radius:.3f} expected={distant_saved_radius:.3f}",
        )

        # Grip the keyboard body; the same stick axes as the screen adjust
        # its physical width and head distance while preserving aspect ratio.
        reset()
        p._dispatch_controller_shortcut("toggle_keyboard")
        p._hand_keyboard_hit = lambda hand: hand == 1
        p._screen_ray_hit_for_hand = lambda _hand: None
        p._screen_control_axis = None
        aim(1, p._keyboard_pose_mat4()[:3, 3])
        p._controller_inputs = ({}, {"grip": 0.95, "joystick_x": 1.0})
        keyboard_width = p._keyboard_width
        p._handle_vulkan_pointer_input()
        check(
            "grip and stick resize keyboard body",
            p._grip_target_r == "keyboard" and p._keyboard_width > keyboard_width
            and abs(p._keyboard_height / p._keyboard_width - 0.3) < 1e-6,
        )
        keyboard_radius = p._window_handle_radial_distance("keyboard")
        p._controller_inputs = ({}, {"grip": 0.95, "joystick_x": 0.0, "joystick_y": -1.0})
        for _ in range(45):
            p._handle_vulkan_pointer_input()
        check(
            "grip and stick adjust keyboard distance",
            p._window_handle_radial_distance("keyboard") > keyboard_radius,
        )
        p._screen_ray_hit_for_hand = real_screen_hit
        p._hand_keyboard_hit = real_keyboard_hit
        p._controller_inputs = ({}, {})
        p._reset_controller_interaction_state()

        # Grip on the settings body or its bottom bar moves the panel. The
        # stick adjusts size and distance while either grip remains held.
        reset()
        p._open_settings_menu()
        p._grip_mat_r = np.eye(4, dtype=np.float64)
        p._settings_menu_grip_down = [False, False]
        menu_body_position = p._settings_menu_matrix()[:3, 3].copy()
        body_move_inputs = ({}, {"grip": 0.95, "joystick_x": 0.0, "joystick_y": 0.0})
        p._handle_settings_menu_grip_drag(body_move_inputs, (None, (0.5, 0.5)))
        p._grip_mat_r[:3, 3] += (0.12, 0.0, 0.0)
        p._handle_settings_menu_grip_drag(body_move_inputs, (None, (0.5, 0.5)))
        check(
            "grip moves settings body without stick input",
            np.linalg.norm(p._settings_menu_matrix()[:3, 3] - menu_body_position) > 0.05,
        )
        p._handle_settings_menu_grip_drag(({}, {}), (None, None))
        p._settings_menu_grip_down = [False, False]
        p._grip_mat_r = np.eye(4, dtype=np.float64)
        menu_size = p._settings_menu_world_size[0]
        body_inputs = ({}, {"grip": 0.95, "joystick_x": 1.0})
        p._handle_settings_menu_grip_drag(body_inputs, (None, (0.5, 0.5)))
        check(
            "grip and stick resize settings body",
            not p._settings_menu_grab_on_bar and p._settings_menu_world_size[0] > menu_size,
        )
        menu_radius = p._window_handle_radial_distance("menu")
        body_inputs = ({}, {"grip": 0.95, "joystick_x": 0.0, "joystick_y": -1.0})
        for _ in range(45):
            p._handle_settings_menu_grip_drag(body_inputs, (None, (0.5, 0.5)))
        check(
            "grip and stick adjust settings distance",
            p._window_handle_radial_distance("menu") > menu_radius,
        )
        p._handle_settings_menu_grip_drag(({}, {}), (None, None))
        p._settings_menu_grip_down = [False, False]
        p._panel_custom_widths["menu"] = None
        p._settings_menu_world_size = (0.95, 0.77)
        p._grip_mat_r = np.eye(4, dtype=np.float64)
        menu_pose_before = p._settings_menu_matrix()
        menu_size_before = p._settings_menu_world_size
        bar_inputs = ({}, {"grip": 0.95, "joystick_x": 0.0, "joystick_y": 0.0})
        p._handle_settings_menu_grip_drag(bar_inputs, (None, (0.5, 1.13)))
        p._grip_mat_r[:3, 3] += (0.2, 0.0, 0.0)
        p._handle_settings_menu_grip_drag(bar_inputs, (None, (0.5, 1.13)))
        check(
            "settings bottom grip bar moves without implicit resizing",
            p._settings_menu_grab_on_bar
            and p._settings_menu_matrix()[:3, 3][0] > menu_pose_before[:3, 3][0]
            and np.allclose(p._settings_menu_world_size, menu_size_before),
        )
        menu_bar_position = p._settings_menu_matrix()[:3, 3].copy()
        menu_bar_width_before_stick = p._settings_menu_world_size[0]
        p._reset_window_handle_distance_target()
        bar_inputs = ({}, {"grip": 0.95, "joystick_x": 1.0, "joystick_y": 0.0})
        p._handle_settings_menu_grip_drag(bar_inputs, (None, (0.5, 1.13)))
        check(
            "settings bottom grip bar stick changes size",
            p._settings_menu_world_size[0] > menu_bar_width_before_stick
            and np.allclose(p._settings_menu_matrix()[:3, 3], menu_bar_position),
            f"width={p._settings_menu_world_size[0]:.4f} before={menu_bar_width_before_stick:.4f} axis={p._screen_control_axis}",
        )
        menu_bar_width = p._settings_menu_world_size[0]
        menu_bar_distance = p._window_handle_radial_distance("menu")
        bar_inputs = ({}, {"grip": 0.95, "joystick_x": 0.0, "joystick_y": -1.0})
        for _ in range(45):
            p._handle_settings_menu_grip_drag(bar_inputs, (None, (0.5, 1.13)))
        check(
            "settings bottom grip bar stick changes distance",
            p._window_handle_radial_distance("menu") > menu_bar_distance
            and p._settings_menu_world_size[0] == menu_bar_width,
        )
        p._handle_settings_menu_grip_drag(({}, {}), (None, None))

        # A recalled nearby menu must not inherit the far screen's world size.
        saved_size = p._settings_menu_world_size
        saved_pose = p._settings_menu_matrix().copy()
        p._persist_panel_layout("menu")
        p._close_settings_menu()
        p._filament_screen = (tuple(head + (0., 0., -20.)), 23.09, 12.99, (0., 0., 0.))
        p._open_settings_menu()
        frames(3)
        menu_size_error = float(np.linalg.norm(np.asarray(p._settings_menu_world_size) - np.asarray(saved_size)))
        menu_pose_error = float(np.linalg.norm(p._settings_menu_matrix() - saved_pose))
        check(
            "nearby menu keeps size beside distant screen",
            menu_size_error < 1e-6 and menu_pose_error < 1e-5,
            f"size_error={menu_size_error:.6f} pose_error={menu_pose_error:.6f}",
        )
        p._panel_user_placed.clear()
        p._panel_restored.clear()
        p._saved_panel_layout.clear()

        # Screen actions share one navigation bar and remain ray-interactive.
        reset()
        button_centers = {
            key: (u, v) for key, u, v in navigation_bar_button_centers()
        }
        aim_navigation_button(SETTINGS_BUTTON)
        frames(2)
        check(
            "navigation button hover remains visible",
            p._navigation_hover == SETTINGS_BUTTON,
        )
        p._controller_inputs[1]["trigger"] = 0.95
        frames(2)
        check("settings navigation button opens menu", p._settings_menu.visible)
        p._controller_inputs[1]["trigger"] = 0.0
        frames(2)

        reset()
        aim_navigation_button(CURVED_SCREEN_BUTTON)
        frames(2)
        p._controller_inputs[1]["trigger"] = 0.95
        frames(2)
        check("curved screen navigation button toggles", p._screen_curved)

        reset()
        submitted = []
        p._on_controller_shortcut = lambda action, **kw: submitted.append((action, kw)) or True
        p._settings_menu_values["depth_strength"] = 0.5
        aim_navigation_button(DEPTH_BUTTON)
        frames(2)
        p._controller_inputs[1]["trigger"] = 0.95
        frames(2)
        check(
            "depth navigation sets runtime strength",
            p._settings_menu_values["depth_strength"] == 0.75
            and any(action == "set_runtime_setting" and data.get("value") == 0.75 for action, data in submitted),
        )

        # Y's first tap recentres the screen; a second short tap within three
        # seconds invokes the same seat/preset action as the sofa button.
        reset()
        p._filament_screen_initial = p._filament_screen
        p._filament_screen = (tuple(head + (0.7, 0.1, -3.0)), 2.4, 1.35, (0.0, 0.0, 0.0))
        p._shortcut_screen_preset_index = 0
        p._shortcut_y_last_short_at = 0.0
        p._shortcut_y_double_pending = False
        p._shortcut_last["y"] = False
        y_actions = []
        dispatch_shortcut = p._dispatch_controller_shortcut
        p._dispatch_controller_shortcut = lambda action, **kw: (
            y_actions.append(action), dispatch_shortcut(action, **kw)
        )[-1]
        p._frame_now += 0.1
        p._controller_inputs = ({"y_button": 1.0}, {})
        p._handle_controller_shortcuts(controller_toggle_checked=True)
        p._frame_now += 0.1
        p._controller_inputs = ({}, {})
        p._handle_controller_shortcuts(controller_toggle_checked=True)
        screen_reset = np.asarray(p._filament_screen[0]).copy()
        preset_before = p._shortcut_screen_preset_index
        p._frame_now += 2.9
        p._controller_inputs = ({"y_button": 1.0}, {})
        p._handle_controller_shortcuts(controller_toggle_checked=True)
        p._frame_now += 0.1
        p._controller_inputs = ({}, {})
        p._handle_controller_shortcuts(controller_toggle_checked=True)
        for _ in range(2):
            p._frame_now += 2.9
            p._controller_inputs = ({"y_button": 1.0}, {})
            p._handle_controller_shortcuts(controller_toggle_checked=True)
            p._frame_now += 0.1
            p._controller_inputs = ({}, {})
            p._handle_controller_shortcuts(controller_toggle_checked=True)
        p._dispatch_controller_shortcut = dispatch_shortcut
        check(
            "Y first tap recentres and repeated taps cycle sofa seat/screen presets",
            np.linalg.norm(screen_reset - p._filament_screen_initial[0]) < 1e-5
            and y_actions == ["reset_screen"] + ["activate_seat_or_screen_preset"] * 3
            and p._shortcut_screen_preset_index == (
                preset_before + 3
            ) % len(p._shortcut_screen_presets),
        )

        # The bottom navigation panel must stop both beam geometry and screen input.
        reset()
        p._navigation_open = True
        panel_pose = p._navigation_panel_pose(NAVIGATION_WORLD_SIZE)
        target = panel_pose[:3, 3].copy()
        p._aim_mat_r[:3, :3] = panel_pose[:3, :3]
        p._grip_mat_r[:3, :3] = panel_pose[:3, :3]
        p._grip_mat_r[:3, 3] = target + panel_pose[:3, 2] * 0.3
        aim(1, target)
        frames(4)
        beam = p._projection_laser_model(1)
        distance = p._foreground_panel_ray_distance(*rays[1])
        check("navigation surface stops beam", beam is not None and distance is not None and
              np.dot(beam[:3, 3] + beam[:3, 1] - rays[1][0], rays[1][1]) < distance)
        check("navigation surface blocks screen input", p._screen_ray_hit_for_hand(1) is None)
        if args.inspect_seconds > 0 and args.inspect_ray:
            p._open_settings_menu()
            deadline = time.monotonic() + args.inspect_seconds
            while time.monotonic() < deadline:
                p._laser_last_move_r = time.perf_counter()
                frames()
            args.inspect_seconds = 0.0

        # Restore runtime input so MCP can independently select menu controls.
        p._sync_controller_inputs, p._update_aim_poses, p._update_grip_poses = real_sync, real_aim, real_grip
        p._controller_interaction_ray = real_ray
        if args.inspect_seconds > 0:
            reset()
            p._filament_screen = (tuple(head + (0., 0., -20.)), 23.09, 12.99, (0., 0., 0.))
            p._dispatch_controller_shortcut("toggle_keyboard")
            p._set_window_handle_radial_distance("keyboard", 1.1)
            p._persist_panel_layout("keyboard")
            p._dispatch_controller_shortcut("toggle_keyboard")
            p._dispatch_controller_shortcut("toggle_keyboard")
            p._update_tool_size_at_distance(False, 1.1)
            p._set_settings_menu_matrix(p._head_view_tool_pose(keyboard=False))
            p._persist_panel_layout("menu")
            p._open_settings_menu()
        deadline = time.monotonic() + args.inspect_seconds
        while time.monotonic() < deadline:
            frames()
        print(f"{sum(results)}/{len(results)} checks passed; frames={p.frame_count}", flush=True)
        return 0 if all(results) else 1
    finally:
        if source is not None:
            p.vulkan.vk.vkDeviceWaitIdle(p.vulkan.device)
            source.close()
        p.close()


if __name__ == "__main__":
    try:
        exit_code = main()
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    from utils.process_exit import finish_process

    finish_process(exit_code)
