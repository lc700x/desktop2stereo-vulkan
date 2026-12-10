from __future__ import annotations

from types import SimpleNamespace

from xr_viewer.core_openxr_vulkan import OpenXrVulkanPresenter


class _LayerSettingsFlags:
    NORMAL_SUPER_SAMPLING_BIT = 0x01
    NORMAL_SHARPENING_BIT = 0x04
    AUTO_LAYER_FILTER_BIT = 0x20
    QUALITY_SUPER_SAMPLING_BIT = 0x02
    QUALITY_SHARPENING_BIT = 0x08


class _LayerSettings:
    def __init__(self, *, layer_flags: int):
        self.layer_flags = layer_flags


def _presenter(*, automatic_filter_supported: bool) -> OpenXrVulkanPresenter:
    presenter = OpenXrVulkanPresenter.__new__(OpenXrVulkanPresenter)
    presenter.xr = SimpleNamespace(
        CompositionLayerSettingsFlagsFB=_LayerSettingsFlags,
        CompositionLayerSettingsFB=_LayerSettings,
    )
    presenter._composition_layer_settings_supported = True
    presenter._automatic_layer_filter_supported = automatic_filter_supported
    return presenter


def test_screen_layers_use_automatic_filtering_when_runtime_supports_it(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_LAYER_SETTINGS", raising=False)
    monkeypatch.delenv("D2S_OPENXR_AUTO_LAYER_FILTER", raising=False)

    settings = _presenter(automatic_filter_supported=True)._screen_layer_settings_struct()

    assert settings.layer_flags == (
        _LayerSettingsFlags.NORMAL_SUPER_SAMPLING_BIT
        | _LayerSettingsFlags.NORMAL_SHARPENING_BIT
        | _LayerSettingsFlags.AUTO_LAYER_FILTER_BIT
    )


def test_screen_layers_use_normal_filters_without_auto_extension(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_LAYER_SETTINGS", raising=False)
    monkeypatch.delenv("D2S_OPENXR_AUTO_LAYER_FILTER", raising=False)

    settings = _presenter(automatic_filter_supported=False)._screen_layer_settings_struct()

    assert settings.layer_flags == (
        _LayerSettingsFlags.NORMAL_SUPER_SAMPLING_BIT
        | _LayerSettingsFlags.NORMAL_SHARPENING_BIT
    )


def test_automatic_layer_filter_can_be_disabled_for_runtime_ab(monkeypatch) -> None:
    monkeypatch.delenv("D2S_OPENXR_LAYER_SETTINGS", raising=False)
    monkeypatch.setenv("D2S_OPENXR_AUTO_LAYER_FILTER", "0")

    settings = _presenter(automatic_filter_supported=True)._screen_layer_settings_struct()

    assert settings.layer_flags == (
        _LayerSettingsFlags.NORMAL_SUPER_SAMPLING_BIT
        | _LayerSettingsFlags.NORMAL_SHARPENING_BIT
    )
