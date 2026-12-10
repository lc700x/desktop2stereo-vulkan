from __future__ import annotations

import json
from pathlib import Path

from desktop2stereo.xr_viewer.screen_calibrator import (
    build_set_screen_payload,
    list_rooms,
    load_room_profile,
    save_room_profile,
)


def test_list_rooms_and_roundtrip(tmp_path: Path) -> None:
    room_dir = tmp_path / "3d_cinema"
    room_dir.mkdir(parents=True)
    profile_data = {
        "display_name": {"EN": "3D_Cinema"},
        "env_exposure": 0.5,
        "screen": {
            "position": [0.0, 14.5, 23.7],
            "rotation_deg": [-180.0, 0.0, 0.0],
            "width": 39.5,
            "curved": False,
            "allow_curve": True,
        },
    }
    (room_dir / "profile.json").write_text(json.dumps(profile_data), encoding="utf-8")

    assert list_rooms(tmp_path) == ["3d_cinema"]

    path, loaded = load_room_profile("3d_cinema", tmp_path)
    loaded["screen"]["position"] = [1.0, 15.0, 24.0]
    loaded["screen"]["curved"] = True
    save_room_profile(path, loaded)

    _, reloaded = load_room_profile("3d_cinema", tmp_path)
    assert reloaded["env_exposure"] == 0.5
    assert reloaded["screen"]["position"] == [1.0, 15.0, 24.0]
    assert reloaded["screen"]["curved"] is True
    assert reloaded["screen"]["allow_curve"] is True


def test_build_set_screen_payload() -> None:
    payload = build_set_screen_payload(
        {
            "position": [1, 2, 3],
            "rotation_deg": [10, 20, 30],
            "width": 12.5,
            "height": 7.0,
        }
    )
    assert payload == {
        "cmd": "set_screen",
        "position": [1.0, 2.0, 3.0],
        "rotation_deg": [10.0, 20.0, 30.0],
        "width": 12.5,
        "height": 7.0,
    }
