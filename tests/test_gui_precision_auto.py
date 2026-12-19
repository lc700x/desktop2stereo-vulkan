"""GPU Precision Auto option for NVIDIA TensorRT and AMD MIGraphX.

Mirrors the Core ML Precision selector (Auto first + status dot) and resolves
Auto to the recommended measured production precision from the same capability
matrix used by the GUI and runtime.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch
from gui.builders import GUIBuilderMixin
from gui.config import DEFAULTS
from gui.config_mgr import GUIConfigMixin
from gui.handlers import GUIHandlerMixin
from stereo_runtime.adapter import runtime_config_from_d2s_settings
from stereo_runtime.gpu_capabilities import (
    GpuComputeProfile,
    PrecisionCapability,
    recommended_precision_capability,
)


def _profile(vendor: str) -> GpuComputeProfile:
    if vendor == "nvidia":
        return GpuComputeProfile(
            vendor="nvidia",
            architecture="blackwell",
            arch_token="sm_120",
            device_name="NVIDIA GeForce RTX 5070 Ti",
            device_index=0,
            runtime="cuda",
            hardware_precisions=("fp32", "fp16", "int8", "fp8", "nvfp4", "int4"),
        )
    return GpuComputeProfile(
        vendor="amd",
        architecture="rdna4",
        arch_token="gfx1200",
        device_name="AMD Radeon RX 9060 XT",
        device_index=0,
        runtime="rocm",
        hardware_precisions=("fp32", "fp16", "int8", "fp8", "int4"),
    )


def _capability(mode, classification, *, available=True, reason="", accuracy=None):
    return PrecisionCapability(
        mode,
        available,
        reason or f"{mode} {classification.lower()}",
        "runtime",
        classification,
        accuracy,
    )


def _nvidia_capabilities():
    return (
        _capability("int4", "Experimental"),
        _capability("int8", "Model-specific"),
        _capability(
            "fp8",
            "Recommended",
            reason="FP8 recommended pass: 1.21x FP16 FPS, P95 1.02x, NMAE 0.0020",
            accuracy=99.80,
        ),
        _capability("fp16", "Recommended", reason="FP16 is the default production precision."),
        _capability("fp32", "Compatibility"),
    )


def _amd_capabilities():
    return (
        _capability("int8", "Model-specific"),
        _capability(
            "fp8",
            "Recommended",
            reason="FP8 recommended pass: 1.15x FP16 FPS, P95 1.03x, NMAE 0.0025",
            accuracy=99.75,
        ),
        _capability("fp16", "Recommended", reason="FP16 is the default production precision."),
        _capability("fp32", "Compatibility"),
    )


def test_precision_auto_is_default_and_builder_prepends_auto():
    assert DEFAULTS["Precision"] == "Auto"
    source = inspect.getsource(GUIBuilderMixin.build_ui)
    assert 'options=[PRECISION_AUTO_OPTION, "FP16", "FP32"]' in source
    assert "value=PRECISION_AUTO_OPTION" in source
    assert "self.precision_row = precision_row" in source


def test_recommended_precision_prefers_recommended_then_fp16():
    assert recommended_precision_capability(_nvidia_capabilities()).setting == "FP8"
    assert recommended_precision_capability(_amd_capabilities()).setting == "FP8"
    fp16_only = (
        _capability("int8", "Model-specific"),
        _capability("fp16", "Recommended"),
        _capability("fp32", "Compatibility"),
    )
    assert recommended_precision_capability(fp16_only).setting == "FP16"
    assert recommended_precision_capability(()) is None


def test_nvidia_auto_precision_resolves_recommended_fp8(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)
    from stereo_runtime import gpu_capabilities

    profile = _profile("nvidia")
    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", lambda *a, **k: profile)
    monkeypatch.setattr(
        gpu_capabilities,
        "precision_capabilities",
        lambda *a, **k: _nvidia_capabilities(),
    )

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Depth-Anything-V2-Small",
            "Depth Resolution": 518,
            "TensorRT": True,
            "Precision": "Auto",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "tensorrt_native"
    assert config.precision == "fp8"
    assert config.onnx_dtype == "fp32"
    assert config.build_trt_engine is True


def test_amd_migraphx_auto_precision_resolves_recommended_fp8(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    from stereo_runtime import gpu_capabilities

    profile = _profile("amd")
    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", lambda *a, **k: profile)
    monkeypatch.setattr(
        gpu_capabilities,
        "precision_capabilities",
        lambda *a, **k: _amd_capabilities(),
    )

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Depth-Anything-V2-Small",
            "Depth Resolution": 518,
            "MIGraphX": True,
            "Precision": "Auto",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "migraphx_rocm"
    assert config.precision == "fp8"
    assert config.onnx_dtype == "fp32"
    assert config.build_migraphx_graph is True


def test_auto_precision_falls_back_to_fp16_without_accelerator_or_measurement(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)
    from stereo_runtime import gpu_capabilities

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("Auto without TensorRT/MIGraphX must not probe quantized modes")

    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", _unexpected)
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Depth-Anything-V2-Small",
            "Depth Resolution": 518,
            "TensorRT": False,
            "Precision": "Auto",
        },
        cache_dir=tmp_path,
        device="cuda",
    )
    assert config.precision == "fp16"
    assert config.onnx_dtype == "fp16"

    profile = _profile("nvidia")
    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", lambda *a, **k: profile)
    monkeypatch.setattr(
        gpu_capabilities,
        "precision_capabilities",
        lambda *a, **k: (
            _capability("fp16", "Recommended"),
            _capability("fp32", "Compatibility"),
        ),
    )
    measured_fallback = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Depth-Anything-V2-Small",
            "Depth Resolution": 518,
            "TensorRT": True,
            "Precision": "Auto",
        },
        cache_dir=tmp_path,
        device="cuda",
    )
    assert measured_fallback.precision == "fp16"
    assert measured_fallback.onnx_dtype == "fp16"


def test_auto_precision_probe_failure_is_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)
    from stereo_runtime import gpu_capabilities

    def _broken(*_args, **_kwargs):
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", _broken)
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Depth-Anything-V2-Small",
            "Depth Resolution": 518,
            "TensorRT": True,
            "Precision": "Auto",
        },
        cache_dir=tmp_path,
        device="cuda",
    )
    assert config.precision == "fp16"


class _FakePrecisionGui:
    _apply_precision_options = GUIHandlerMixin._apply_precision_options
    _update_precision_status_indicator = GUIHandlerMixin._update_precision_status_indicator
    _precision_backend_for_device = GUIHandlerMixin._precision_backend_for_device
    _precision_speed_hint = staticmethod(GUIHandlerMixin._precision_speed_hint)
    _precision_accuracy_hint = staticmethod(GUIHandlerMixin._precision_accuracy_hint)

    def __init__(self, value="Auto"):
        self._closed = False
        self.locale = "EN"
        self.precision_dd = SimpleNamespace(options=[], value=value, tooltip="")
        self.precision_label = SimpleNamespace(tooltip="")
        self.precision_status_dot = SimpleNamespace(value="", tooltip="")
        self.device_dd = SimpleNamespace(value="CUDA 0: NVIDIA GeForce RTX 5070 Ti")
        self.updates = 0

    def _safe_update(self, *_controls):
        self.updates += 1


def test_apply_precision_options_prepends_auto_and_shows_recommendation():
    gui = _FakePrecisionGui()
    GUIHandlerMixin._apply_precision_options(
        gui,
        (_profile("nvidia"), _nvidia_capabilities(), None),
    )

    assert gui.precision_dd.options == ["Auto", "INT4", "INT8", "FP8", "FP16", "FP32"]
    assert gui.precision_dd.value == "Auto"
    assert gui.precision_status_dot.value == "🟢 Recommended · Auto → FP8 · 1.21x · 99.80%"
    assert "FP8" in gui.precision_status_dot.tooltip
    # The capability tooltip is not attached to the dropdown trigger itself
    # (its hover overlay would cover the open menu options); it lives on the
    # label and status dot instead.
    assert "Auto" in gui.precision_label.tooltip
    assert gui.updates == 1


def test_apply_precision_options_probe_failure_keeps_auto_fp16_fallback():
    gui = _FakePrecisionGui()
    GUIHandlerMixin._apply_precision_options(gui, (None, None, "probe failed"))

    assert gui.precision_dd.options == ["Auto", "FP16", "FP32"]
    assert gui.precision_dd.value == "Auto"
    assert gui.precision_status_dot.value == "🟢 Recommended · Auto → FP16"


def test_precision_change_persists_auto_and_enables_recommended_accelerator():
    class _ChangeGui:
        on_precision_change = GUIHandlerMixin.on_precision_change
        _on_trt_toggle = GUIHandlerMixin._on_trt_toggle
        _on_migraphx_toggle = GUIHandlerMixin._on_migraphx_toggle
        _sync_advanced_stereo_visibility = GUIHandlerMixin._sync_advanced_stereo_visibility

        def __init__(self, recommended, *, device_label="CUDA 0: NVIDIA GeForce RTX 5070 Ti"):
            self.precision_dd = SimpleNamespace(value="Auto")
            self.device_dd = SimpleNamespace(value=device_label)
            self._config = {"Precision": "FP16", "FP16": True}
            self._precision_recommended_setting = recommended
            self.tensorrt_cb = SimpleNamespace(visible=True, disabled=False, value=False)
            self.migraphx_cb = SimpleNamespace(visible=True, disabled=False, value=False)
            self.recompile_trt_cb = SimpleNamespace(visible=False)
            self.recompile_migraphx_cb = SimpleNamespace(visible=False)
            self.precision_status_dot = SimpleNamespace(value="", tooltip="")
            self.indicator_calls = []
            self.hot_updates = 0

        def _update_precision_status_indicator(self, current):
            self.indicator_calls.append(current)

        def _safe_update(self, *_controls):
            return None

        def on_stereo_hot_param_change(self, _event):
            self.hot_updates += 1

        def _fit_window_to_content(self, *_args, **_kwargs):
            return None

    nvidia = _ChangeGui("FP8")
    GUIHandlerMixin.on_precision_change(nvidia, None)
    assert nvidia._config["Precision"] == "Auto"
    assert nvidia._config["FP16"] is True
    assert nvidia.tensorrt_cb.value is True
    assert nvidia.indicator_calls == ["Auto"]
    assert nvidia.hot_updates == 1

    amd = _ChangeGui("FP8", device_label="ROCm 0: AMD Radeon RX 9060 XT")
    GUIHandlerMixin.on_precision_change(amd, None)
    assert amd.migraphx_cb.value is True
    assert amd.tensorrt_cb.value is False

    fp16 = _ChangeGui("FP16")
    GUIHandlerMixin.on_precision_change(fp16, None)
    assert fp16.tensorrt_cb.value is False


def test_precision_row_is_hidden_until_advanced_stereo_is_enabled():
    row = SimpleNamespace(visible=False)
    gui = SimpleNamespace(
        advanced_stereo_cb=SimpleNamespace(value=False),
        _advanced_stereo_rows=[row],
        precision_row=row,
        precision_label=SimpleNamespace(visible=True),
    )

    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert row.visible is False

    gui.precision_label.visible = False
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert row.visible is False

    gui.advanced_stereo_cb.value = True
    gui.precision_label.visible = True
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert row.visible is True


def test_config_restore_and_collect_use_auto_vocabulary():
    restore_source = inspect.getsource(GUIConfigMixin.apply_config)
    collect_source = inspect.getsource(GUIConfigMixin._collect_config)
    hot_save_source = inspect.getsource(GUIConfigMixin._save_stereo_hot_params)

    assert "precision_selection_from_settings(cfg)" in restore_source
    assert "precision_selection_setting(" in collect_source
    assert 'PRECISION_AUTO_OPTION' in collect_source
    assert "precision_selection_setting(" in hot_save_source
