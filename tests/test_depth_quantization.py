from __future__ import annotations

import torch
from stereo_runtime.depth_provider import (
    MIN_DEPTH_RESPONSE,
    DepthProfileResult,
    PrecisionFallbackProvider,
    _normalize_depth_canonical,
)
from stereo_runtime.depth_quantization import (
    DepthImageStats,
    compare_depth_maps,
    depth_image_stats,
    validation_report,
)
from stereo_runtime.migraphx_quantization import (
    onnx_source_is_float32,
    quantize_onnx_int8_for_migraphx,
)
from stereo_runtime.model_artifacts import artifact_paths_for_model
from stereo_runtime.providers.nvidia.tensorrt_native import _resolve_build_precision


def test_depth_stats_reports_nonfinite_and_zero_values():
    stats = depth_image_stats(torch.tensor([[[[0.0, float("nan"), float("inf"), 0.25]]]]))

    assert stats.finite is False
    assert stats.nonfinite_count == 2
    assert stats.zero_count == 1


def test_normalized_depth_is_finite_and_strictly_positive():
    depth = torch.tensor([[[[0.0, 0.25, 1.0, float("nan")]]]])

    normalized = _normalize_depth_canonical(depth)

    assert torch.isfinite(normalized).all()
    assert int((normalized == 0).sum().item()) == 0
    assert float(normalized.min().item()) >= MIN_DEPTH_RESPONSE - 1e-9


def test_quality_gate_accepts_close_ranking_and_rejects_large_error():
    reference = torch.linspace(0.01, 1.0, 128).reshape(1, 1, 8, 16)
    close = reference * 0.98
    bad = 1.0 - reference

    close_comparison = compare_depth_maps(reference, close)
    bad_comparison = compare_depth_maps(reference, bad)

    assert close_comparison.quality_pass is True
    assert close_comparison.spearman >= 0.90
    assert bad_comparison.quality_pass is False


def test_validation_requires_valid_depth_quality_and_any_fps_gain():
    stats = DepthImageStats(True, 0, 0, 0.01, 1.0, 0.5)
    reference = torch.linspace(0.01, 1.0, 128).reshape(1, 1, 8, 16)
    comparison = compare_depth_maps(reference, reference * 0.99)

    accepted = validation_report(stats=stats, comparison=comparison, fp32_fps=60.0, int8_fps=61.0)
    rejected = validation_report(stats=stats, comparison=comparison, fp32_fps=60.0, int8_fps=60.0)

    assert accepted["accepted"] is True
    assert accepted["quantized_fps"] == 61.0
    assert rejected["accepted"] is False


def test_tensorrt_precision_aliases_resolve_to_runtime_values():
    assert _resolve_build_precision(precision=None, fp16=True) == "fp16"
    assert _resolve_build_precision(precision=None, fp16=False) == "fp32"
    assert _resolve_build_precision(precision="int8", fp16=None) == "int8"


def test_precision_fallback_switches_after_int8_failure():
    class FakePrimary:
        info = type("Info", (), {"fallback_reason": None})()

        def predict_profile(self, _rgb):
            raise RuntimeError("bad int8 output")

        def close(self):
            pass

    class FakeFallback:
        info = type("Info", (), {"fallback_reason": None})()

        def predict_profile(self, rgb):
            return type("Result", (), {"depth": rgb[:, :1]})()

    provider = PrecisionFallbackProvider(FakePrimary(), FakeFallback, primary_precision="int8")
    result = provider.predict_profile(torch.ones(1, 3, 2, 2))

    assert result.depth.shape == (1, 1, 2, 2)
    assert "INT8 fallback to FP16" in provider.info.fallback_reason
    assert "bad int8 output" in provider.info.fallback_reason


def test_precision_fallback_switches_after_bad_quantized_quality():
    reference = torch.linspace(0.01, 1.0, 128).reshape(1, 1, 8, 16)

    class FakePrimary:
        info = type("Info", (), {"fallback_reason": None})()

        def predict_profile(self, _rgb):
            return DepthProfileResult(
                depth=reference.flatten().flip(0).reshape_as(reference),
                preprocess_ms=0.0,
                model_ms=0.0,
                postprocess_ms=0.0,
            )

        def close(self):
            pass

    class FakeFallback:
        info = type("Info", (), {"fallback_reason": None})()

        def predict_profile(self, _rgb):
            return DepthProfileResult(
                depth=reference,
                preprocess_ms=0.0,
                model_ms=0.0,
                postprocess_ms=0.0,
            )

    provider = PrecisionFallbackProvider(FakePrimary(), FakeFallback, primary_precision="int8")
    result = provider.predict_profile(torch.ones(1, 3, 2, 2))

    assert torch.equal(result.depth, reference)
    assert "INT8 self-validation failed" in provider.info.fallback_reason


def test_migraphx_int8_quantization_uses_qlinear_conv_and_preserves_float_interface(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")

    from onnx import TensorProto, helper

    weight = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        [1, 3, 3, 3],
        torch.randn(1, 3, 3, 3).flatten().tolist(),
    )
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [1], [0.0])
    conv = helper.make_node("Conv", ["input", "weight", "bias"], ["output"], pads=[1, 1, 1, 1])
    graph = helper.make_graph(
        [conv],
        "tiny_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 8, 8])],
        initializer=[weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    source = tmp_path / "tiny_fp32.onnx"
    target = tmp_path / "tiny_int8_qdq.onnx"
    onnx.save(model, source)

    assert onnx_source_is_float32(source) is True
    quantize_onnx_int8_for_migraphx(
        source,
        target,
        calibration_data=[torch.randn(1, 3, 8, 8) for _ in range(2)],
    )

    quantized = onnx.load(str(target))
    op_types = {node.op_type for node in quantized.graph.node}
    assert "QLinearConv" in op_types
    assert "QuantizeLinear" in op_types
    assert "DequantizeLinear" in op_types
    assert quantized.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_int8_artifact_paths_are_distinct():
    paths = artifact_paths_for_model("Distill-Any-Depth-Base", cache_dir="models", export_height=288, export_width=512)

    assert paths.trt_int8_path.name == "model_int8_294x518.trt"
    assert paths.trt_fp8_path.name == "model_fp8_294x518.trt"
    assert paths.migraphx_fp32_path.name == "model_fp32_294x518.mgx"
    assert paths.migraphx_fp8_path.name == "model_fp8_fp32cal_294x518.mgx"
    assert paths.migraphx_int8_path.name == "model_int8_qlinear_fp32cal_294x518.mgx"
    assert paths.trt_path_for_precision("fp8") == paths.trt_fp8_path
    assert paths.trt_path_for_precision("int8") == paths.trt_int8_path
    assert paths.migraphx_path_for_precision("fp32") == paths.migraphx_fp32_path
    assert paths.migraphx_path_for_precision("fp8") == paths.migraphx_fp8_path
