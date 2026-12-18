from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from gui.config_mgr import GUIConfigMixin
from gui.paths import BASE_DIR


class _Host(GUIConfigMixin):
    def __init__(self, *, model: str, precision: str, resolution: str):
        self.locale = "EN"
        self._current_model_name = model
        self._config = {
            "Depth Model": "Distill-Any-Depth-Base",
            "Depth Resolution": 518,
            "Precision": "FP16",
            "FP16": True,
            "Computing Device": 0,
            "Show FPS": True,
            "Language": "EN",
        }
        self.precision_dd = SimpleNamespace(value=precision)
        self.depth_res_dd = SimpleNamespace(value=resolution)
        self.device_dd = SimpleNamespace(value="ROCm 0: AMD Radeon RX 9060 XT")
        self.device_label_to_index = {"ROCm 0: AMD Radeon RX 9060 XT": 0}
        self.hole_fill_mode_dd = SimpleNamespace(value="Off / No Fill")
        self.temporal_strength_dd = SimpleNamespace(value="0.00")
        self.scene_reset_dd = SimpleNamespace(value="0.22")
        self.antialiasing_dd = SimpleNamespace(value="0")
        self.depth_pop_dd = SimpleNamespace(value="0.0")
        self.dynamic_convergence_strength_dd = SimpleNamespace(value="0.00")
        self.stereo_preset_dd = SimpleNamespace(value="Cinema")
        self.parallax_budget_dd = SimpleNamespace(value="Standard")
        self.display_fit_dd = SimpleNamespace(value="Contain")
        self.showfps_cb = SimpleNamespace(value=True)
        self.audio_delay_tf = SimpleNamespace(value="0.0")
        self.cross_eyed_cb = SimpleNamespace(value=False)
        self.status = []
        self._display_to_hole_fill_mode = lambda _value: "none"
        self._display_to_preset = lambda _value: "cinema"
        self._stereo_quality_for_preset = lambda _preset: "quality_4k"
        self._display_to_parallax_budget = lambda _value: "standard"
        self._display_to_display_fit = lambda _value: "contain"
        self._display_to_depth_quick = lambda _value: "Standard"
        self._display_to_depth_separation = lambda _value: "default"
        self._display_to_openxr_render_resolution = lambda _value: "auto"
        self._openxr_render_resolution_is_auto = lambda _value: True

    @property
    def current_model_name(self):
        return self._current_model_name

    def __getattr__(self, name):
        if name.endswith(("_dd", "_cb", "_tf", "_slider")):
            value = {
                "projection_screen_oversample_dd": "1.00",
                "projection_min_lod_dd": "0.00",
                "projection_max_lod_dd": "0.00",
                "projection_mip_lod_bias_dd": "0.00",
                "projection_rcas_sharpness_dd": "0.00",
                "openxr_render_resolution_dd": "Auto (Headset)",
                "xr_refresh_dd": "Auto",
                "edge_threshold_dd": "0.04",
                "edge_dilation_dd": "0",
                "mask_feather_dd": "0",
                "color_brightness_dd": "0.0",
                "color_contrast_dd": "1.0",
                "color_saturation_dd": "1.0",
                "color_gamma_dd": "1.0",
                "color_temperature_dd": "0",
                "color_tint_dd": "0",
                "foreground_pop_dd": "1.0",
                "midground_pop_dd": "1.0",
                "background_pop_dd": "1.0",
                "depth_strength_dd": "0.50",
                "depth_quick_dd": "Standard",
                "anaglyph_dd": "Red/Cyan",
            }.get(name, "0")
            return SimpleNamespace(value=value)
        raise AttributeError(name)

    def set_status(self, message, **_kwargs):
        self.status.append(message)


def test_hot_save_keeps_live_model_precision_and_resolution(tmp_path, monkeypatch):
    isolated = tmp_path / "isolated.settings.yaml"
    monkeypatch.setenv("D2S_SETTINGS_WRITE_PATH", str(isolated))
    original = Path(BASE_DIR) / "settings.yaml"
    original_bytes = original.read_bytes() if original.is_file() else None

    host = _Host(model="DepthPro2-L", precision="FP32", resolution="512")
    host._save_stereo_hot_params()

    saved = yaml.safe_load(isolated.read_text(encoding="utf-8"))
    assert saved["Depth Model"] == "DepthPro2-L"
    assert saved["Depth Resolution"] == 512
    assert saved["Precision"] == "FP32"
    assert saved["FP16"] is False
    assert saved["Computing Device"] == 0
    assert saved["Show FPS"] is True
    if original_bytes is not None:
        assert original.read_bytes() == original_bytes


def test_hot_save_persists_auto_precision(tmp_path, monkeypatch):
    isolated = tmp_path / "isolated.settings.yaml"
    monkeypatch.setenv("D2S_SETTINGS_WRITE_PATH", str(isolated))
    original = Path(BASE_DIR) / "settings.yaml"
    original_bytes = original.read_bytes() if original.is_file() else None

    host = _Host(model="Depth-Anything-V2-Small", precision="Auto", resolution="518")
    host._save_stereo_hot_params()

    saved = yaml.safe_load(isolated.read_text(encoding="utf-8"))
    assert saved["Precision"] == "Auto"
    assert saved["FP16"] is True
    if original_bytes is not None:
        assert original.read_bytes() == original_bytes


def test_precision_change_updates_live_config_before_hot_save():
    class PrecisionHost:
        _update_precision_status_indicator = lambda self, _precision: None

        def __init__(self):
            self.precision_dd = SimpleNamespace(value="fp32")
            self.device_dd = SimpleNamespace(value="ROCm 0: AMD Radeon RX 9060 XT")
            self.precision_status_dot = SimpleNamespace()
            self._config = {"Precision": "FP16", "FP16": True}
            self.saved = 0

        def _safe_update(self, *_controls):
            return None

        def on_stereo_hot_param_change(self, _event):
            self.saved += 1

    from gui.handlers import GUIHandlerMixin

    host = PrecisionHost()
    GUIHandlerMixin.on_precision_change(host, None)

    assert host._config["Precision"] == "FP32"
    assert host._config["FP16"] is False
    assert host.saved == 1
