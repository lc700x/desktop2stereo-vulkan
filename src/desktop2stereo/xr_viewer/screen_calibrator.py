#!/usr/bin/env python3
"""Flet desktop mini-tool for calibrating 3D environment screen alignment, size, and curve."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import flet as ft
import yaml

APP_DIR = Path(__file__).resolve().parents[1]
ENVIRONMENTS_DIR = APP_DIR / "xr_viewer" / "environments"
PREVIEW_SCRIPT = APP_DIR / "xr_viewer" / "preview_room_layout.py"
SETTINGS_PATH = APP_DIR / "settings.yaml"
SEAT_NAMES = ("Front", "Middle", "Back")


def list_rooms(environments_dir: Path = ENVIRONMENTS_DIR) -> list[str]:
    """Return sorted environment directory names that contain a profile.json."""
    if not environments_dir.is_dir():
        return []
    rooms: list[str] = []
    for entry in sorted(environments_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir() and (entry / "profile.json").is_file():
            rooms.append(entry.name)
    return rooms


def load_room_profile(room: str, environments_dir: Path = ENVIRONMENTS_DIR) -> tuple[Path, dict[str, Any]]:
    """Load profile.json for the given room."""
    profile_path = environments_dir / room / "profile.json"
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid profile JSON in {profile_path}")
    return profile_path, data


def save_room_profile(profile_path: Path, profile: dict[str, Any]) -> None:
    """Persist profile.json with 2-space indentation."""
    profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def clear_openxr_screen_override(room: str, settings_path: Path = SETTINGS_PATH) -> bool:
    """Remove saved OpenXR Screen States entry for the given room in settings.yaml."""
    if not settings_path.is_file():
        return False
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False
    states = data.get("OpenXR Screen States")
    if not isinstance(states, dict) or room not in states:
        return False
    del states[room]
    settings_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return True


def build_set_screen_payload(screen: dict[str, Any]) -> dict[str, Any]:
    """Build the UDP IPC payload for preview_room_layout.py."""
    pos = screen.get("position", [0.0, 1.2, -2.0])
    rot = screen.get("rotation_deg", [0.0, 0.0, 0.0])
    width = float(screen.get("width", 2.4))
    payload: dict[str, Any] = {
        "cmd": "set_screen",
        "position": [float(pos[0]), float(pos[1]), float(pos[2])],
        "rotation_deg": [float(rot[0]), float(rot[1]), float(rot[2])],
        "width": width,
    }
    if "height" in screen and screen["height"] is not None:
        payload["height"] = float(screen["height"])
    return payload


def _pick_free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _normalize_deg(val: float) -> float:
    return ((val + 180.0) % 360.0) - 180.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Desktop mini-tool to calibrate 3D room screen layout.")
    parser.add_argument("room", nargs="?", default="3d_cinema", help="Initial room name")
    args = parser.parse_args()

    rooms = list_rooms()
    if not rooms:
        raise RuntimeError(f"No room profiles found in {ENVIRONMENTS_DIR}")
    initial_room = args.room if args.room in rooms else rooms[0]

    ipc_port = _pick_free_udp_port()
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    preview_proc = subprocess.Popen(
        [sys.executable, str(PREVIEW_SCRIPT), initial_room, "--ipc-port", str(ipc_port)],
        cwd=str(APP_DIR),
    )

    def send_ipc(payload: dict[str, Any]) -> None:
        try:
            udp_sock.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", ipc_port))
        except OSError:
            pass

    def app_main(page: ft.Page) -> None:
        page.title = "Screen Calibrator"
        page.theme_mode = ft.ThemeMode.DARK
        page.window.width = 400
        page.window.height = 760
        page.window.resizable = True
        page.padding = 14
        page.scroll = ft.ScrollMode.AUTO

        state: dict[str, Any] = {
            "room": initial_room,
            "profile_path": None,
            "profile": {},
            "screen": {},
        }

        status_text = ft.Text(f"Loaded {initial_room}", size=12, color=ft.Colors.GREEN_300)

        def on_window_event(e: ft.WindowEvent) -> None:
            if e.data == "close":
                send_ipc({"cmd": "quit"})
                try:
                    preview_proc.terminate()
                except OSError:
                    pass
                udp_sock.close()

        page.window.on_event = on_window_event

        def _load_into_state(room_name: str) -> None:
            p_path, prof = load_room_profile(room_name)
            scr = prof.setdefault("screen", {})
            scr.setdefault("position", [0.0, 1.2, -2.0])
            scr.setdefault("rotation_deg", [0.0, 0.0, 0.0])
            scr.setdefault("width", 2.4)
            scr.setdefault("curved", False)
            scr.setdefault("allow_curve", True)
            state["room"] = room_name
            state["profile_path"] = p_path
            state["profile"] = prof
            state["screen"] = scr

        _load_into_state(initial_room)

        def _make_axis_row(
            label: str,
            min_v: float,
            max_v: float,
            step: float,
            getter,
            setter,
            unit: str = "",
        ):
            val_field = ft.TextField(
                value=f"{getter():.3f}",
                width=78,
                height=34,
                text_size=12,
                content_padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                dense=True,
            )
            slider = ft.Slider(
                min=min_v,
                max=max_v,
                value=max(min_v, min(max_v, getter())),
                expand=True,
            )

            def apply_val(new_val: float) -> None:
                setter(new_val)
                slider.value = max(min_v, min(max_v, new_val))
                val_field.value = f"{new_val:.3f}"
                send_ipc(build_set_screen_payload(state["screen"]))
                page.update()

            slider.on_change = lambda e: apply_val(float(e.control.value))
            val_field.on_submit = lambda e: apply_val(float(e.control.value or 0.0))

            minus_btn = ft.IconButton(
                ft.Icons.REMOVE,
                icon_size=16,
                tooltip=f"-{step}{unit}",
                on_click=lambda _e: apply_val(getter() - step),
            )
            plus_btn = ft.IconButton(
                ft.Icons.ADD,
                icon_size=16,
                tooltip=f"+{step}{unit}",
                on_click=lambda _e: apply_val(getter() + step),
            )

            def sync_from_state() -> None:
                cur = getter()
                slider.value = max(min_v, min(max_v, cur))
                val_field.value = f"{cur:.3f}"

            row = ft.Row(
                [
                    ft.Text(label, width=48, size=12, weight=ft.FontWeight.W_600),
                    minus_btn,
                    slider,
                    plus_btn,
                    val_field,
                ],
                spacing=2,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
            return row, sync_from_state

        def _pos_get(idx: int) -> float:
            return float(state["screen"]["position"][idx])

        def _pos_set(idx: int, val: float) -> None:
            state["screen"]["position"][idx] = round(float(val), 4)

        def _rot_get(idx: int) -> float:
            return float(state["screen"]["rotation_deg"][idx])

        def _rot_set(idx: int, val: float) -> None:
            state["screen"]["rotation_deg"][idx] = round(_normalize_deg(float(val)), 3)

        def _width_get() -> float:
            return float(state["screen"].get("width", 2.4))

        def _width_set(val: float) -> None:
            state["screen"]["width"] = round(max(0.05, float(val)), 4)

        pos_x_row, sync_px = _make_axis_row("Pos X", -30.0, 30.0, 0.05, lambda: _pos_get(0), lambda v: _pos_set(0, v), "m")
        pos_y_row, sync_py = _make_axis_row("Pos Y", -10.0, 30.0, 0.05, lambda: _pos_get(1), lambda v: _pos_set(1, v), "m")
        pos_z_row, sync_pz = _make_axis_row("Pos Z", -40.0, 40.0, 0.05, lambda: _pos_get(2), lambda v: _pos_set(2, v), "m")

        rot_y_row, sync_ry = _make_axis_row("Yaw", -180.0, 180.0, 0.5, lambda: _rot_get(0), lambda v: _rot_set(0, v), "°")
        rot_p_row, sync_rp = _make_axis_row("Pitch", -90.0, 90.0, 0.5, lambda: _rot_get(1), lambda v: _rot_set(1, v), "°")
        rot_r_row, sync_rr = _make_axis_row("Roll", -180.0, 180.0, 0.5, lambda: _rot_get(2), lambda v: _rot_set(2, v), "°")

        width_row, sync_w = _make_axis_row("Width", 0.2, 50.0, 0.1, _width_get, _width_set, "m")

        curved_switch = ft.Switch(
            label="Curved Screen",
            value=bool(state["screen"].get("curved", False)),
            on_change=lambda e: state["screen"].__setitem__("curved", bool(e.control.value)),
        )
        allow_curve_switch = ft.Switch(
            label="Allow Curve",
            value=bool(state["screen"].get("allow_curve", True)),
            on_change=lambda e: state["screen"].__setitem__("allow_curve", bool(e.control.value)),
        )

        seat_group = ft.SegmentedButton(
            selected=[str(int(state["profile"].get("view_pose_index", 0)) % 3)],
            segments=[
                ft.Segment(value="0", label=ft.Text(SEAT_NAMES[0])),
                ft.Segment(value="1", label=ft.Text(SEAT_NAMES[1])),
                ft.Segment(value="2", label=ft.Text(SEAT_NAMES[2])),
            ],
            on_change=lambda e: send_ipc({"cmd": "set_seat", "view_pose_index": int(e.control.selected[0])}),
        )

        def sync_all_controls() -> None:
            for fn in (sync_px, sync_py, sync_pz, sync_ry, sync_rp, sync_rr, sync_w):
                fn()
            curved_switch.value = bool(state["screen"].get("curved", False))
            allow_curve_switch.value = bool(state["screen"].get("allow_curve", True))
            seat_group.selected = [str(int(state["profile"].get("view_pose_index", 0)) % 3)]
            page.update()

        def on_room_change(e: ft.ControlEvent) -> None:
            new_room = str(e.control.value)
            _load_into_state(new_room)
            send_ipc({"cmd": "reload_room", "room": new_room})
            sync_all_controls()
            status_text.value = f"Switched to {new_room}"
            status_text.color = ft.Colors.BLUE_300
            page.update()

        room_dropdown = ft.Dropdown(
            label="3D Environment",
            value=initial_room,
            options=[ft.dropdown.Option(r) for r in rooms],
            on_select=on_room_change,
            expand=True,
        )

        def apply_preset(width_val: float, name: str) -> None:
            state["screen"]["width"] = width_val
            state["screen"]["name"] = name
            sync_w()
            send_ipc(build_set_screen_payload(state["screen"]))
            page.update()

        def on_save(_e: ft.ControlEvent) -> None:
            save_room_profile(state["profile_path"], state["profile"])
            status_text.value = f"Saved {state['room']}/profile.json"
            status_text.color = ft.Colors.GREEN_300
            page.update()

        def on_reload(_e: ft.ControlEvent) -> None:
            _load_into_state(state["room"])
            send_ipc(build_set_screen_payload(state["screen"]))
            sync_all_controls()
            status_text.value = f"Reloaded {state['room']}/profile.json"
            status_text.color = ft.Colors.AMBER_300
            page.update()

        def on_clear_override(_e: ft.ControlEvent) -> None:
            removed = clear_openxr_screen_override(state["room"])
            if removed:
                status_text.value = f"Cleared OpenXR override for {state['room']} in settings.yaml"
                status_text.color = ft.Colors.GREEN_300
            else:
                status_text.value = f"No OpenXR override found for {state['room']}"
                status_text.color = ft.Colors.BLUE_300
            page.update()

        page.add(
            ft.Row([room_dropdown]),
            ft.Row([ft.Text("Seat:", size=12, weight=ft.FontWeight.W_600), seat_group], spacing=8),
            ft.Divider(height=8),
            ft.Text("Position (m)", size=13, weight=ft.FontWeight.BOLD),
            pos_x_row,
            pos_y_row,
            pos_z_row,
            ft.Divider(height=8),
            ft.Text("Rotation (deg)", size=13, weight=ft.FontWeight.BOLD),
            rot_y_row,
            rot_p_row,
            rot_r_row,
            ft.Divider(height=8),
            ft.Text("Size & Curve", size=13, weight=ft.FontWeight.BOLD),
            width_row,
            ft.Row(
                [
                    ft.OutlinedButton("Desk 0.62m", on_click=lambda _e: apply_preset(0.62, "Desk Monitor")),
                    ft.OutlinedButton("65\" TV 1.44m", on_click=lambda _e: apply_preset(1.44, "65in TV")),
                    ft.OutlinedButton("2.4m", on_click=lambda _e: apply_preset(2.4, "Default Projector")),
                    ft.OutlinedButton("8.0m", on_click=lambda _e: apply_preset(8.0, "Cinema Screen")),
                ],
                wrap=True,
                spacing=6,
            ),
            ft.Row([curved_switch, allow_curve_switch], spacing=16),
            ft.Divider(height=8),
            ft.Row(
                [
                    ft.FilledButton("Save profile.json", icon=ft.Icons.SAVE, on_click=on_save, expand=True),
                    ft.OutlinedButton("Reload", icon=ft.Icons.REFRESH, on_click=on_reload),
                ],
                spacing=8,
            ),
            ft.Row(
                [
                    ft.OutlinedButton(
                        "Clear OpenXR Override",
                        icon=ft.Icons.LAYERS_CLEAR,
                        on_click=on_clear_override,
                        expand=True,
                    ),
                ],
            ),
            status_text,
        )

    ft.run(app_main)


if __name__ == "__main__":
    main()
