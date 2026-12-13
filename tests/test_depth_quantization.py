from __future__ import annotations

import numpy as np
import pytest
import torch
from stereo_runtime.depth_provider import (
    MIN_DEPTH_RESPONSE,
    DepthProfileResult,
    DepthProviderConfig,
    DepthProviderInfo,
    GpuOnlyProvider,
    PrecisionFallbackProvider,
    _normalize_depth_canonical,
    _precision_fallback_ladder,
    _preferred_fallback_precision,
)
from stereo_runtime.depth_quantization import (
    DepthImageStats,
    compare_depth_maps,
    depth_image_stats,
    detail_noise_limit,
    validation_report,
)
from stereo_runtime.migraphx_quantization import (
    _deduplicate_onnx_producers,
    _migraphx_int8_nodes,
    _tensorrt_int8_nodes,
    _topologically_sort_graph,
    lower_onnx_float_ops_to_fp16,
    onnx_source_is_float32,
    onnx_source_uses_external_data,
    quantize_onnx_int8_for_migraphx,
    quantize_onnx_int8_qdq,
)
from stereo_runtime.model_artifacts import artifact_paths_for_model
from stereo_runtime.onnx_fp4_quantization import quantization_available
from stereo_runtime.onnx_fp8_quantization import _sanitize_qdq_axes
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
    assert close_comparison.production_quality_pass is True
    assert close_comparison.spearman >= 0.98
    assert close_comparison.boundary_f1 >= 0.85
    assert bad_comparison.production_quality_pass is False


def test_depth_noise_gate_rejects_grainy_map_but_keeps_smooth_scale_shift():
    torch.manual_seed(0)
    reference = torch.linspace(0.05, 0.95, 32 * 64).reshape(1, 1, 32, 64)
    smooth = reference * 1.04 + 0.005
    noisy = reference + torch.randn_like(reference) * 0.08

    smooth_comparison = compare_depth_maps(reference, smooth)
    noisy_comparison = compare_depth_maps(reference, noisy)

    assert smooth_comparison.quality_pass is True
    assert smooth_comparison.production_quality_pass is True
    assert noisy_comparison.quality_pass is False
    assert noisy_comparison.production_quality_pass is False
    assert noisy_comparison.detail_noise_ratio > smooth_comparison.detail_noise_ratio


def test_precision_specific_noise_budget_rejects_fp8_grain_but_accepts_int8():
    torch.manual_seed(0)
    reference = torch.linspace(0.05, 0.95, 32 * 64).reshape(1, 1, 32, 64)
    candidate = reference + torch.randn_like(reference) * 0.025

    fp8 = compare_depth_maps(
        reference,
        candidate,
        max_detail_noise_ratio=detail_noise_limit("fp8"),
    )
    int8 = compare_depth_maps(
        reference,
        candidate,
        max_detail_noise_ratio=detail_noise_limit("int8"),
    )

    assert detail_noise_limit("fp8") < detail_noise_limit("int8")
    assert fp8.detail_noise_ratio > fp8.detail_noise_limit
    assert fp8.quality_pass is False
    assert int8.detail_noise_ratio <= int8.detail_noise_limit
    assert int8.quality_pass is True


def test_validation_requires_valid_depth_quality_and_any_fps_gain():
    stats = DepthImageStats(True, 0, 0, 0.01, 1.0, 0.5)
    reference = torch.linspace(0.01, 1.0, 128).reshape(1, 1, 8, 16)
    comparison = compare_depth_maps(reference, reference * 0.99)

    accepted = validation_report(stats=stats, comparison=comparison, fp32_fps=60.0, int8_fps=67.0)
    rejected = validation_report(stats=stats, comparison=comparison, fp32_fps=60.0, int8_fps=60.0)

    assert accepted["accepted"] is True
    assert accepted["quantized_fps"] == 67.0
    assert accepted["fps_ratio"] >= 1.10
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


def test_qdq_axis_sanitizer_forces_axis_zero_only_for_scalar_scales(tmp_path):
    import pytest

    pytest.importorskip("onnx")

    from onnx import TensorProto, helper, numpy_helper

    scalar_scale = numpy_helper.from_array(np.array(0.125, dtype=np.float32), name="scalar_scale")
    vector_scale = numpy_helper.from_array(np.array([0.1, 0.2, 0.3], dtype=np.float32), name="vector_scale")
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "scalar_scale"], ["scalar_q"], axis=1),
        helper.make_node("DequantizeLinear", ["scalar_q", "scalar_scale"], ["scalar_out"], axis=1),
        helper.make_node("QuantizeLinear", ["input", "vector_scale"], ["vector_q"], axis=1),
        helper.make_node("DequantizeLinear", ["vector_q", "vector_scale"], ["vector_out"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "qdq_axes",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 2, 2])],
        [
            helper.make_tensor_value_info("scalar_out", TensorProto.FLOAT, [1, 3, 2, 2]),
            helper.make_tensor_value_info("vector_out", TensorProto.FLOAT, [1, 3, 2, 2]),
        ],
        initializer=[scalar_scale, vector_scale],
    )
    model = helper.make_model(graph)

    assert _sanitize_qdq_axes(model) == 2
    for node in model.graph.node[:2]:
        axis = next(attribute for attribute in node.attribute if attribute.name == "axis")
        assert axis.i == 0
    for node in model.graph.node[2:]:
        axis = next(attribute for attribute in node.attribute if attribute.name == "axis")
        assert axis.i == 1


def test_float32_source_detection_rejects_half_precision_graph_io(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")

    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "half_io",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    source = tmp_path / "half_io.onnx"
    onnx.save(helper.make_model(graph), source)

    assert onnx_source_is_float32(source) is False


def test_migraphx_int8_quantization_uses_qlinear_conv_and_preserves_float_interface(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")

    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(torch.randn(1, 3, 3, 3).numpy(), name="weight")
    bias = numpy_helper.from_array(torch.zeros(1).numpy(), name="bias")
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


def test_precision_fallback_ladder_skips_fp8_when_hardware_or_runtime_lacks_it(monkeypatch):
    from types import SimpleNamespace

    from stereo_runtime import gpu_capabilities

    profile = SimpleNamespace(
        vendor="nvidia",
        hardware_precisions=("fp32", "fp16", "int8", "int4"),
    )
    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", lambda *_args, **_kwargs: profile)
    monkeypatch.setattr(
        gpu_capabilities,
        "precision_capabilities",
        lambda *_args, **_kwargs: tuple(
            SimpleNamespace(mode=mode, available=mode in {"fp16", "int8"})
            for mode in ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4")
        ),
    )

    int4 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="int4")
    int8 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="int8")
    fp8 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="fp8")

    assert _precision_fallback_ladder(int4, torch.device("cuda")) == ("int8", "fp16")
    assert _precision_fallback_ladder(int8, torch.device("cuda")) == ("fp16",)
    assert _preferred_fallback_precision(int4, torch.device("cuda")) == "int8"
    assert _preferred_fallback_precision(fp8, torch.device("cuda")) == "fp16"


def test_precision_fallback_ladder_keeps_fp8_between_int8_and_fp16(monkeypatch):
    from types import SimpleNamespace

    from stereo_runtime import gpu_capabilities

    profile = SimpleNamespace(
        vendor="nvidia",
        hardware_precisions=("fp32", "fp16", "int8", "fp8", "int4"),
    )
    monkeypatch.setattr(gpu_capabilities, "detect_gpu_profile", lambda *_args, **_kwargs: profile)
    monkeypatch.setattr(
        gpu_capabilities,
        "precision_capabilities",
        lambda *_args, **_kwargs: tuple(
            SimpleNamespace(mode=mode, available=mode in {"fp16", "int8", "fp8"})
            for mode in ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4")
        ),
    )

    int4 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="int4")
    int8 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="int8")
    nvfp4 = DepthProviderConfig(device="cuda", backend="tensorrt_native", precision="nvfp4")

    assert _precision_fallback_ladder(int4, torch.device("cuda")) == ("int8", "fp8", "fp16")
    assert _precision_fallback_ladder(int8, torch.device("cuda")) == ("fp8", "fp16")
    assert _precision_fallback_ladder(nvfp4, torch.device("cuda")) == ("fp8", "fp16")


def test_precision_fallback_provider_can_descend_multiple_levels():
    reference = torch.linspace(0.01, 1.0, 128).reshape(1, 1, 8, 16)

    class FakeProvider:
        info = type("Info", (), {"fallback_reason": None})()

        def __init__(self, failure: str | None = None):
            self.failure = failure

        def predict_profile(self, rgb):
            if self.failure:
                raise RuntimeError(self.failure)
            return type("Result", (), {"depth": rgb[:, :1]})()

        def close(self):
            pass

    fp16 = FakeProvider()
    int8 = PrecisionFallbackProvider(
        FakeProvider("bad int8 output"),
        lambda: fp16,
        primary_precision="int8",
        fallback_precision="fp16",
    )
    int4 = PrecisionFallbackProvider(
        FakeProvider("bad int4 output"),
        lambda: int8,
        primary_precision="int4",
        fallback_precision="int8",
    )

    result = int4.predict_profile(torch.ones(1, 3, 8, 16))

    assert result.depth.shape == (1, 1, 8, 16)
    assert reference.shape == result.depth.shape
    assert "INT8 fallback to FP16" in int4.info.fallback_reason
    assert "bad int8 output" in int4.info.fallback_reason


def test_duplicate_fp16_repair_casts_drop_self_referential_producer():
    import pytest

    pytest.importorskip("onnx")
    from onnx import helper

    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["input"], ["cast_input"], name="fp16_cast", to=10),
            helper.make_node("Cast", ["cast_input"], ["cast_input"], name="fp32_repair", to=1),
            helper.make_node("QuantizeLinear", ["cast_input", "scale"], ["output"]),
        ],
        "duplicate_cast_outputs",
        [helper.make_tensor_value_info("input", 1, [1, 4])],
        [helper.make_tensor_value_info("output", 3, [1, 4])],
        [
            helper.make_tensor("scale", 1, [1], [0.25]),
            helper.make_tensor("zero", 3, [1], [0]),
        ],
    )
    graph.node[2].input.append("zero")
    model = helper.make_model(graph)

    assert _deduplicate_onnx_producers(model) == 1
    producers = [node for node in model.graph.node if "cast_input" in node.output]
    assert len(producers) == 1
    assert producers[0].name == "fp16_cast"


def test_topological_sort_moves_fp16_cast_producers_before_consumers():
    import pytest

    pytest.importorskip("onnx")
    from onnx import helper

    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["cast_input", "scale"], ["output"], name="consumer"),
            helper.make_node("Cast", ["input"], ["cast_input"], name="producer", to=10),
        ],
        "unsorted_fp16",
        [helper.make_tensor_value_info("input", 1, [1, 4])],
        [helper.make_tensor_value_info("output", 1, [1, 4])],
        [helper.make_tensor("scale", 1, [1], [1.0])],
    )

    assert _topologically_sort_graph(graph) == 1
    assert [node.name for node in graph.node] == ["producer", "consumer"]


def test_quantized_graph_lowers_unquantized_float_ops_to_fp16(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")

    from onnx import TensorProto, helper, numpy_helper

    scale = numpy_helper.from_array(torch.tensor(0.25, dtype=torch.float32).numpy(), name="scale")
    zero = numpy_helper.from_array(torch.tensor(0, dtype=torch.int8).numpy(), name="zero")
    multiplier = numpy_helper.from_array(torch.tensor([1.5], dtype=torch.float32).numpy(), name="multiplier")
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["input", "scale", "zero"], ["quantized"]),
            helper.make_node("DequantizeLinear", ["quantized", "scale", "zero"], ["dequantized"]),
            helper.make_node("Mul", ["dequantized", "multiplier"], ["output"]),
        ],
        "mixed_precision_quantized",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])],
        [scale, zero, multiplier],
    )
    source = tmp_path / "mixed_fp32.onnx"
    target = tmp_path / "mixed_fp16_fallback.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(source))

    lower_onnx_float_ops_to_fp16(source, target)

    lowered = onnx.load(str(target), load_external_data=False)
    op_types = {node.op_type for node in lowered.graph.node}
    assert {"QuantizeLinear", "DequantizeLinear", "Mul"} <= op_types
    assert lowered.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert lowered.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    fp16_casts = [
        node
        for node in lowered.graph.node
        if node.op_type == "Cast"
        and any(attribute.name == "to" and int(attribute.i) == TensorProto.FLOAT16 for attribute in node.attribute)
    ]
    assert fp16_casts
    quantize = next(node for node in lowered.graph.node if node.op_type == "QuantizeLinear")
    producers = {output: node for node in lowered.graph.node for output in node.output}
    boundary_cast = producers[quantize.input[0]]
    scale_type = next(item.data_type for item in lowered.graph.initializer if item.name == quantize.input[1])
    assert boundary_cast.op_type == "Cast"
    assert next(int(attribute.i) for attribute in boundary_cast.attribute if attribute.name == "to") == scale_type


def test_tensorrt_int8_quantization_uses_conservative_qdq_conv_graph(tmp_path):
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

    quantize_onnx_int8_qdq(
        source,
        target,
        calibration_data=[torch.randn(1, 3, 8, 8) for _ in range(2)],
    )

    quantized = onnx.load(str(target))
    op_types = {node.op_type for node in quantized.graph.node}
    initializers = {item.name: item for item in quantized.graph.initializer}
    conv = next(node for node in quantized.graph.node if node.op_type == "Conv")
    assert "QuantizeLinear" in op_types
    assert "DequantizeLinear" in op_types
    assert "QLinearConv" not in op_types
    assert conv.input[2] in initializers
    assert initializers[conv.input[2]].data_type == TensorProto.FLOAT
    assert quantized.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_tensorrt_int8_quantization_preserves_external_data(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")

    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(torch.randn(1, 3, 3, 3).numpy(), name="weight")
    bias = numpy_helper.from_array(torch.zeros(1).numpy(), name="bias")
    conv = helper.make_node("Conv", ["input", "weight", "bias"], ["output"], pads=[1, 1, 1, 1])
    graph = helper.make_graph(
        [conv],
        "tiny_external_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 8, 8])],
        initializer=[weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    source = tmp_path / "tiny_external.onnx"
    target = tmp_path / "tiny_external_int8_qdq.onnx"
    onnx.external_data_helper.convert_model_to_external_data(
        model,
        all_tensors_to_one_file=True,
        location=source.name + ".data",
        size_threshold=0,
    )
    onnx.save(model, str(source))

    assert onnx_source_uses_external_data(source) is True
    quantize_onnx_int8_qdq(
        source,
        target,
        calibration_data=[torch.randn(1, 3, 8, 8) for _ in range(2)],
    )

    assert target.is_file()
    quantized = onnx.load(str(target), load_external_data=True)
    op_types = {node.op_type for node in quantized.graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= op_types
    assert "QLinearConv" not in op_types


def test_tensorrt_int8_for_flashdepth_keeps_depth_head_floating_point():
    import pytest

    pytest.importorskip("onnx")

    from onnx import helper

    conv_names = [
        "/patch_embed/proj/Conv",
        "/depth_head/projects.0/Conv",
        "/depth_head/refinenet1/out_conv/Conv",
        "/output_conv1/Conv",
        "/output_conv2/output_conv2.0/Conv",
    ]
    nodes = [
        helper.make_node("Conv", ["input", "weight"], [f"output_{index}"], name=name)
        for index, name in enumerate(conv_names)
    ]
    model = helper.make_model(helper.make_graph(nodes, "flashdepth_scope", [], []))

    assert _tensorrt_int8_nodes(model) == ["/patch_embed/proj/Conv"]


def test_tensorrt_int8_for_da3_keeps_refiner_and_output_conv_floating_point():
    import pytest

    pytest.importorskip("onnx")

    from onnx import helper

    conv_names = [
        "/backbone/patch_embed/proj/Conv",
        "/backbone/blocks.0/mlp/fc1/Conv",
        "/depth_head/refinenet4/resConfUnit2/conv1/Conv",
        "/output_conv1/Conv",
    ]
    nodes = [
        helper.make_node("Conv", ["input", "weight"], [f"output_{index}"], name=name)
        for index, name in enumerate(conv_names)
    ]
    model = helper.make_model(helper.make_graph(nodes, "da3_scope", [], []))

    assert _tensorrt_int8_nodes(model) == [
        "/backbone/patch_embed/proj/Conv",
        "/backbone/blocks.0/mlp/fc1/Conv",
    ]


def test_migraphx_int8_for_infinidepth_keeps_basic_encoder_floating_point():
    import pytest

    pytest.importorskip("onnx")

    from onnx import helper

    conv_names = [
        "/model/patch_embed/proj/Conv",
        "/model/basic_encoder/conv1/Conv",
        "/model/basic_encoder/layer1/layer1.0/conv1/Conv",
    ]
    nodes = [
        helper.make_node("Conv", ["input", "weight"], [f"output_{index}"], name=name)
        for index, name in enumerate(conv_names)
    ]
    model = helper.make_model(helper.make_graph(nodes, "infinidepth_scope", [], []))

    assert _migraphx_int8_nodes(model) == ["/model/patch_embed/proj/Conv"]


def test_int8_artifact_paths_are_distinct():
    paths = artifact_paths_for_model("Distill-Any-Depth-Base", cache_dir="models", export_height=288, export_width=512)

    assert paths.trt_int8_path.name == "model_int8_294x518.trt"
    assert paths.trt_fp8_path.name == "model_fp8_294x518.trt"
    assert paths.trt_nvfp4_path.name == "model_nvfp4_294x518.trt"
    assert paths.trt_mxfp4_path.name == "model_mxfp4_294x518.trt"
    assert paths.trt_int4_path.name == "model_int4_294x518.trt"
    assert paths.migraphx_fp32_path.name == "model_fp32_294x518.mgx"
    assert paths.migraphx_fp8_path.name == "model_fp8_fp32cal_294x518.mgx"
    assert paths.migraphx_int8_path.name == "model_int8_qlinear_fp32cal_294x518.mgx"
    assert paths.trt_path_for_precision("fp8") == paths.trt_fp8_path
    assert paths.trt_path_for_precision("int8") == paths.trt_int8_path
    assert paths.trt_path_for_precision("nvfp4") == paths.trt_nvfp4_path
    assert paths.trt_path_for_precision("mxfp4") == paths.trt_mxfp4_path
    assert paths.trt_path_for_precision("int4") == paths.trt_int4_path
    assert paths.migraphx_path_for_precision("fp32") == paths.migraphx_fp32_path
    assert paths.migraphx_path_for_precision("fp8") == paths.migraphx_fp8_path


def test_gpu_only_provider_rejects_cpu_depth_output():
    reference = torch.linspace(0.01, 1.0, 64).reshape(1, 1, 8, 8)

    class FakeProvider:
        info = DepthProviderInfo(
            provider="fake",
            model_name="fake",
            model_id="fake",
            depth_resolution=8,
            cache_dir=".",
            runtime="migraphx-int8",
            output_device="cuda",
        )

        def predict_profile(self, _rgb):
            return DepthProfileResult(
                depth=reference,
                preprocess_ms=0.0,
                model_ms=0.0,
                postprocess_ms=0.0,
            )

    provider = GpuOnlyProvider(
        FakeProvider(),
        DepthProviderConfig(device="cuda", gpu_only=True, precision="int8"),
    )
    with pytest.raises(RuntimeError, match="CPU depth result"):
        provider.predict_profile(torch.ones(1, 3, 2, 2))
    assert provider.info.gpu_only is True
    assert provider.info.cpu_fallback_rejected is True


def test_fp4_quantizer_capabilities_are_explicit():
    int4_available, int4_reason = quantization_available("int4")
    nvfp4_available, nvfp4_reason = quantization_available("nvfp4")
    mxfp4_available, mxfp4_reason = quantization_available("mxfp4")
    assert isinstance(int4_available, bool)
    assert "INT4" in int4_reason
    assert isinstance(nvfp4_available, bool)
    assert "NVFP4" in nvfp4_reason
    assert isinstance(mxfp4_available, bool)
    assert "MXFP4" in mxfp4_reason


def test_gpu_only_factory_rejects_cpu_device_before_backend_selection():
    from stereo_runtime.depth_provider import create_depth_provider

    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        create_depth_provider(
            DepthProviderConfig(backend="pytorch", device="cpu", gpu_only=True)
        )
