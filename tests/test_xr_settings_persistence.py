import os

import yaml

from gui.config import save_gui_yaml, save_yaml
from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter


def test_desktop_switch_events_set_state_even_after_tab_change() -> None:
    calls = []

    def shortcut(action, **kwargs):
        calls.append((action, kwargs))
        return True

    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(screen_edge_softening=False), on_controller_shortcut=shortcut)
    key = "glow:edge_softening"
    presenter._apply_desktop_settings_action(key, True)
    presenter._apply_desktop_settings_action(key, True)
    assert presenter._screen_edge_softening is True
    assert presenter._settings_menu_values[key] is True
    assert calls == [("persist_openxr_edge_softening", {"enabled": True})]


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
    }
    assert save_yaml(path, latest)[0]
    assert save_gui_yaml(path, {"Language": "CN", "OpenXR Soft Screen Edges": False})[0]
    with open(path, encoding="utf-8") as stream:
        restored = yaml.safe_load(stream)
    assert restored == {"Language": "CN", **latest}
    presenter = OpenXrVulkanPresenter(
        OpenXrVulkanConfig(screen_edge_softening=restored["OpenXR Soft Screen Edges"])
    )
    assert presenter._screen_edge_softening is True
