from types import SimpleNamespace

from utils.xr_headset_presets import (
    display_to_xr_headset,
    resolve_xr_headset_preset,
    xr_headset_options,
    xr_headset_to_display,
)
from xr_viewer.core_openxr_vulkan import OpenXrVulkanConfig, OpenXrVulkanPresenter


def test_pico_space_pro_is_selectable_as_its_own_8k_preset() -> None:
    label = "PICO Space Pro"
    assert label in xr_headset_options("CN")
    assert label in xr_headset_options("EN")
    preset = resolve_xr_headset_preset(label)
    assert preset.key == display_to_xr_headset(label) == "Pico Space Pro"
    assert xr_headset_to_display(preset.key) == label
    assert preset.resolution_tier_k == 8
    assert preset.recommended_render_scale == 1.0


def test_pico_space_pro_runtime_identity_preserves_screen_geometry() -> None:
    presenter = OpenXrVulkanPresenter(OpenXrVulkanConfig(
        headset_model="Pico 4 / 4 Ultra",
        render_scale=1.44,
        render_scale_auto=True,
        filament_screen_width=3.0,
        filament_screen_distance=2.0,
    ))
    presenter._apply_runtime_headset_identity(SimpleNamespace(system_name=b"PICO Space Pro"))

    assert presenter.config.headset_model == "Pico Space Pro"
    assert presenter.config.controller_model == "PICO"
    assert presenter.config.render_scale == 1.0
    assert presenter.config.filament_screen_width == 3.0
    assert presenter.config.filament_screen_distance == 2.0
