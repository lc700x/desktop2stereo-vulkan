import os

import pytest
import yaml
from gui.config import save_gui_yaml, save_yaml
from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter


def test_desktop_switch_events_set_state_even_after_tab_change() -> None:
    calls = []

    def shortcut(action, **kwargs):
        calls.append((action, kwargs))
        return True

    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(), on_controller_shortcut=shortcut)
    presenter._apply_desktop_settings_action("screen:feather", 6.5)
    presenter._apply_desktop_settings_action("screen:feather", 6.5)
    assert presenter._screen_feather == pytest.approx(0.065)
    assert presenter._settings_menu_values["screen:feather"] == pytest.approx(6.5)
    assert calls == [("persist_openxr_screen_feather", {"percent": 6.5})]


@pytest.mark.parametrize(
    ("settings", "percent"),
    (
        ({}, 0.0),
        ({"OpenXR Soft Screen Edges": True}, 8.0),
        ({"OpenXR Soft Screen Edges": False}, 0.0),
        ({"OpenXR Soft Screen Edges": True, "OpenXR Screen Feather": 3.4}, 3.4),
    ),
)
def test_saved_feather_migrates_from_the_old_soft_edges_switch(settings, percent) -> None:
    from app_runtime.runtime_entry import _openxr_screen_feather_percent

    assert _openxr_screen_feather_percent(settings) == pytest.approx(percent)


@pytest.mark.parametrize(
    ("key", "action"),
    (
        ("screen:feather", "persist_openxr_screen_feather"),
        ("screen:curve_half_angle_deg", "persist_openxr_screen_state"),
    ),
)
def test_headset_menu_slider_release_saves_and_remembers_the_value(monkeypatch, key, action) -> None:
    calls = []
    presenter = OpenXrVulkanPresenter(
        on_controller_shortcut=lambda name, **kwargs: calls.append((name, kwargs)) or True
    )
    presenter._filament_screen = ((0.0, 0.0, -2.0), 2.4, 1.35, (0.0, 0.0, 0.0))
    presenter._filament_screen_initial = presenter._filament_screen
    presenter._settings_menu.visible = True
    presenter._settings_menu.set_tab("screen")
    control = next(item for item in presenter._settings_menu.controls() if item.key == key)
    hit = ((control.rect[0] + control.rect[2]) / 2, (control.rect[1] + control.rect[3]) / 2)
    state = {"trigger": 1.0}
    monkeypatch.setattr(presenter, "_controller_input", lambda hand: state if hand == 0 else {})
    monkeypatch.setattr(presenter, "_settings_menu_ray_hit", lambda hand: hit if hand == 0 else None)
    monkeypatch.setattr(presenter, "_handle_settings_menu_grip_drag", lambda *_args: None)
    monkeypatch.setattr(presenter, "_refresh_openxr_media_state", lambda: None)

    presenter._handle_settings_menu_input()
    state["trigger"] = 0.0
    presenter._handle_settings_menu_input()

    assert action in [name for name, _kwargs in calls]
    if key == "screen:feather":
        assert calls[-1] == (action, {"percent": 7.5})
        assert presenter._screen_feather_last == pytest.approx(0.075)
    else:
        assert presenter._screen_curve_custom_angle == pytest.approx(presenter._screen_curve_half_angle)
        assert presenter._screen_curve_half_angle > 0.0


def test_settings_write_override_leaves_saved_settings_untouched(tmp_path, monkeypatch) -> None:
    saved = tmp_path / "settings.yaml"
    isolated = tmp_path / "benchmark.settings.yaml"
    untouched = tmp_path / "other.yaml"
    saved.write_text("Saved: original\n", encoding="utf-8")
    monkeypatch.setenv("D2S_SETTINGS_WRITE_PATH", str(isolated))

    assert save_yaml(str(saved), {"Saved": "changed"})[0]
    assert save_yaml(str(untouched), {"Other": "changed"})[0]

    assert saved.read_text(encoding="utf-8") == "Saved: original\n"
    assert yaml.safe_load(isolated.read_text(encoding="utf-8")) == {"Saved": "changed"}
    assert yaml.safe_load(untouched.read_text(encoding="utf-8")) == {"Other": "changed"}


def test_save_yaml_does_not_rewrite_identical_content(tmp_path) -> None:
    path = tmp_path / "settings.yaml"
    payload = {"Language": "EN", "OpenXR Soft Screen Edges": False}
    assert save_yaml(str(path), payload)[0]
    fixed_mtime_ns = 1_000_000_000_000_000_000
    os.utime(path, ns=(fixed_mtime_ns, fixed_mtime_ns))
    before = path.stat()

    assert save_yaml(str(path), payload)[0]

    after = path.stat()
    assert after.st_mtime_ns == before.st_mtime_ns
    assert not (tmp_path / "settings.yaml.tmp").exists()


def test_gui_save_preserves_newer_headset_settings_for_next_launch(tmp_path) -> None:
    path = str(tmp_path / "settings.yaml")
    latest = {
        "OpenXR Screen States": {
            "Default": {
                "width": 2.8,
                "position": [0, 1.4, -3],
                "curved": True,
                "curve_axis": "vertical",
            }
        },
        "OpenXR Room Settings": {"Default": {"seat_index": 2}},
        "OpenXR Glow Modes": {"Default": "veil"},
        "OpenXR Glow Transparency": {"Default": 0.45},
        "OpenXR Soft Screen Edges": True,
        "OpenXR Screen Feather": 6.5,
    }
    assert save_yaml(path, latest)[0]
    assert save_gui_yaml(path, {"Language": "CN", "OpenXR Soft Screen Edges": False})[0]
    with open(path, encoding="utf-8") as stream:
        restored = yaml.safe_load(stream)
    assert restored == {"Language": "CN", **latest}
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(screen_feather_percent=restored["OpenXR Screen Feather"])
    )
    assert presenter._screen_feather == pytest.approx(0.065)
