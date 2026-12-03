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


def test_gui_save_preserves_newer_headset_settings_for_next_launch(tmp_path) -> None:
    path = str(tmp_path / "settings.yaml")
    latest = {
        "OpenXR Screen States": {"Default": {"width": 2.8, "position": [0, 1.4, -3]}},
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
