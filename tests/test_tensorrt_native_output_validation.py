from __future__ import annotations

from pathlib import Path

import torch
from stereo_runtime.depth_provider import DepthProfileResult, DepthProviderInfo
from stereo_runtime.providers.nvidia.tensorrt_native import (
    NativeTensorRtDepthProvider,
    _parse_tensorrt_onnx,
    _tensorrt_needs_attention_stabilization,
    _tensorrt_needs_fp16_residual_stabilization,
    _tensorrt_output_stats,
)


def test_parse_tensorrt_onnx_supplies_external_data_path(tmp_path):
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx-bytes")
    calls = []

    class Parser:
        def parse(self, data, path=None):
            calls.append((data, path))
            return True

    assert _parse_tensorrt_onnx(Parser(), onnx_path) is True
    assert calls == [(b"onnx-bytes", str(onnx_path))]


def test_parse_tensorrt_onnx_supports_legacy_single_argument_parser(tmp_path):
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx-bytes")
    calls = []

    class LegacyParser:
        def parse(self, data):
            calls.append(data)
            return True

    assert _parse_tensorrt_onnx(LegacyParser(), onnx_path) is True
    assert calls == [b"onnx-bytes"]


def test_tensorrt_output_stats_flags_nonfinite_values():
    stats = _tensorrt_output_stats(torch.tensor([[[1.0, float("nan"), float("inf")]]]))

    assert stats.finite is False
    assert stats.valid is False
    assert stats.nonfinite_count == 2
    assert "non-finite" in stats.reason


def test_tensorrt_output_stats_flags_all_zero_output():
    stats = _tensorrt_output_stats(torch.zeros(1, 1, 8, 8))

    assert stats.finite is True
    assert stats.valid is False
    assert stats.zero_count == 64
    assert "all-zero" in stats.reason


def test_tensorrt_output_stats_accepts_sparse_far_plane_zero():
    depth = torch.linspace(0.0, 1.0, 1000).reshape(1, 1, 25, 40)
    stats = _tensorrt_output_stats(depth)

    assert stats.finite is True
    assert stats.valid is True
    assert stats.reason is None


def test_tensorrt_stabilizes_fp16_residual_for_large_depthpro2_models():
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-L") is True
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-H") is True
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-S") is False
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-B") is False


def test_tensorrt_stabilizes_attention_for_moge_family():
    assert _tensorrt_needs_attention_stabilization("Ruicheng/moge-3-vitg", "MoGe3-G") is True
    assert _tensorrt_needs_attention_stabilization("Ruicheng/moge-3-vitl", "MoGe3-L") is True
    assert _tensorrt_needs_attention_stabilization("lc700x/Infinidepth-Large", "InfiniDepth-Large") is True
    assert _tensorrt_needs_attention_stabilization("lc700x/DepthPro2", "DepthPro2-H") is False


def test_native_tensorrt_safe_fallback_switches_to_fp32(monkeypatch, tmp_path):
    import stereo_runtime.providers.nvidia.tensorrt_native as tensorrt_module

    onnx_path = tmp_path / "model_fp16.onnx"
    engine_path = tmp_path / "model_fp16.trt"
    onnx_path.write_bytes(b"onnx")
    engine_path.write_bytes(b"fp16")
    provider = object.__new__(NativeTensorRtDepthProvider)
    provider.onnx_path = onnx_path
    provider.engine_path = engine_path
    provider.precision = "fp16"
    provider._safe_fp32_engine_attempted = False
    provider._engine = object()
    provider._cuda_graph_prepared = True
    provider.info = DepthProviderInfo(
        provider="tensorrt.Runtime",
        model_name="Distill-Any-Depth-Base",
        model_id="lc700x/Distill-Any-Depth-Base-hf",
        depth_resolution=518,
        cache_dir=str(tmp_path),
        runtime="tensorrt-native-fp16",
    )
    builds = []

    def fake_build(source, target, *, precision, force, workspace_gb):
        builds.append((source, target, precision, force, workspace_gb))
        Path(target).write_bytes(b"fp32")
        return Path(target)

    monkeypatch.setattr(tensorrt_module, "build_native_tensorrt_engine", fake_build)

    assert provider._activate_safe_fp32_engine("no finite values") is True
    assert provider.precision == "fp32"
    assert provider.engine_path.name == "model_fp16_fp32safe.trt"
    assert provider.info.runtime == "tensorrt-native-fp32-safe"
    assert provider.info.executed_precision == "fp32"
    assert "GPU FP32/TF32 engine" in provider.info.fallback_reason
    assert builds[0][2] == "fp32"


def test_native_tensorrt_refuses_driver_risking_moge_fp32_fallback(monkeypatch, tmp_path):
    import stereo_runtime.providers.nvidia.tensorrt_native as tensorrt_module

    onnx_path = tmp_path / "model_fp16.onnx"
    engine_path = tmp_path / "model_fp16.trt"
    onnx_path.write_bytes(b"onnx")
    engine_path.write_bytes(b"fp16")
    provider = object.__new__(NativeTensorRtDepthProvider)
    provider.onnx_path = onnx_path
    provider.engine_path = engine_path
    provider.precision = "fp16"
    provider._safe_fp32_engine_attempted = False
    provider.info = DepthProviderInfo(
        provider="tensorrt.Runtime",
        model_name="MoGe3-L",
        model_id="microsoft/moge-3-vitl",
        depth_resolution=518,
        cache_dir=str(tmp_path),
        runtime="tensorrt-native-fp16",
    )

    def fail_build(*args, **kwargs):
        raise AssertionError("MoGe FP32/TF32 fallback must not rebuild TensorRT")

    monkeypatch.setattr(tensorrt_module, "build_native_tensorrt_engine", fail_build)

    assert provider._activate_safe_fp32_engine("no finite values") is False
    assert provider.precision == "fp16"
    assert provider._safe_fp32_engine_attempted is False


def test_native_tensorrt_validates_only_sampled_frames(monkeypatch):
    import stereo_runtime.providers.nvidia.tensorrt_native as tensorrt_module

    provider = object.__new__(NativeTensorRtDepthProvider)
    provider.model_id = "lc700x/Distill-Any-Depth-Base-hf"
    provider.model_name = "Distill-Any-Depth-Base"
    provider.device = torch.device("cpu")
    provider.profile_sync = False
    provider.use_cuda_graph = False
    provider._cuda_graph_disabled_reason = None
    provider._frame_count = 0
    provider._raw_output_validation_interval = 3
    provider.depth_upsample = "bilinear"
    provider.depth_upsample_edge_strength = 0.0
    provider._ensure_artifacts_for_input = lambda height, width: None
    provider._preprocessor = lambda rgb: rgb
    provider.load = lambda: lambda tensor, **_: torch.linspace(0.1, 1.0, 16).reshape(1, 1, 4, 4)
    requested = []

    def fake_postprocess(depth, model_id, *, validate=True):
        requested.append(validate)
        return depth

    monkeypatch.setattr(tensorrt_module, "_postprocess_model_depth", fake_postprocess)

    for _ in range(5):
        provider._predict_profile_once(torch.zeros(1, 3, 4, 4))

    assert requested == [True, True, False, True, False]


def test_native_tensorrt_rejects_invalid_fp16_output(monkeypatch):
    provider = object.__new__(NativeTensorRtDepthProvider)
    provider.model_name = "DepthPro2-L"
    invalid = _tensorrt_output_stats(torch.zeros(1, 1, 2, 2))

    def predict_once(_rgb):
        provider._last_raw_output_stats = invalid
        return DepthProfileResult(
            depth=torch.zeros(1, 1, 2, 2),
            preprocess_ms=0.0,
            model_ms=1.0,
            postprocess_ms=0.0,
        )

    monkeypatch.setattr(provider, "_predict_profile_once", predict_once)

    try:
        NativeTensorRtDepthProvider.predict_profile(
            provider,
            torch.zeros(1, 3, 2, 2),
        )
    except RuntimeError as exc:
        assert "invalid depth output" in str(exc)
        assert "all-zero" in str(exc)
    else:
        raise AssertionError("invalid TensorRT output must not be returned")
