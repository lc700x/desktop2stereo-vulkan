from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch


def _qdq_conv_model(path: Path, *, custom_domain: str = "", scale_value: float = 0.05) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weight = np.zeros((4, 3, 3, 3), dtype=np.int8)
    bias = np.zeros((4,), dtype=np.float32)
    x_scale = np.asarray(0.02, dtype=np.float32)
    x_zero = np.asarray(0, dtype=np.int8)
    w_scale = np.full((4,), scale_value, dtype=np.float32)
    w_zero = np.zeros((4,), dtype=np.int8)

    initializers = [
        numpy_helper.from_array(x_scale, name="x_scale"),
        numpy_helper.from_array(x_zero, name="x_zero"),
        numpy_helper.from_array(weight, name="weight_q"),
        numpy_helper.from_array(w_scale, name="w_scale"),
        numpy_helper.from_array(w_zero, name="w_zero"),
        numpy_helper.from_array(bias, name="bias"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "x_scale", "x_zero"], ["input_q"], name="quant_input"),
        helper.make_node(
            "DequantizeLinear",
            ["input_q", "x_scale", "x_zero"],
            ["input_dq"],
            name="dequant_input",
        ),
        helper.make_node(
            "DequantizeLinear",
            ["weight_q", "w_scale", "w_zero"],
            ["weight_dq"],
            name="dequant_weight",
            axis=0,
        ),
        helper.make_node(
            "Conv",
            ["input_dq", "weight_dq", "bias"],
            ["output"],
            name="conv",
            pads=[1, 1, 1, 1],
            domain=custom_domain,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_qdq_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=9,
    )
    onnx.save(model, str(path))
    return path


def test_validate_prequantized_qdq_accepts_standard_int8_graph(tmp_path):
    from stereo_runtime.migraphx_quantization import validate_prequantized_qdq_onnx

    path = _qdq_conv_model(tmp_path / "qdq_conv.onnx")

    summary = validate_prequantized_qdq_onnx(path)

    assert summary["quantize_nodes"] == 1
    assert summary["dequantize_nodes"] == 2
    assert summary["scale_count"] == 3
    assert summary["zero_point_count"] == 3
    assert summary["quantized_compute_ops"] == {"Conv": 1}
    assert summary["total_quantized_compute_ops"] == 1


def test_validate_prequantized_qdq_counts_ops_through_fp16_casts(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from stereo_runtime.migraphx_quantization import validate_prequantized_qdq_onnx

    weight_conv = np.zeros((4, 3, 3, 3), dtype=np.int8)
    weight_mm = np.zeros((4, 2), dtype=np.int8)
    bias = np.zeros((4,), dtype=np.float32)
    x_scale = np.asarray(0.02, dtype=np.float32)
    w_scale = np.asarray(0.05, dtype=np.float32)
    x_zero = np.asarray(0, dtype=np.int8)
    w_zero = np.asarray(0, dtype=np.int8)
    initializers = [
        numpy_helper.from_array(x_scale, name="x_scale"),
        numpy_helper.from_array(x_zero, name="x_zero"),
        numpy_helper.from_array(w_scale, name="w_scale"),
        numpy_helper.from_array(w_zero, name="w_zero"),
        numpy_helper.from_array(weight_conv, name="w_conv"),
        numpy_helper.from_array(weight_mm, name="w_mm"),
        numpy_helper.from_array(bias, name="bias"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "x_scale", "x_zero"], ["q0"], name="q0_node"),
        helper.make_node("DequantizeLinear", ["q0", "x_scale", "x_zero"], ["dq0"], name="dq0_node"),
        helper.make_node("Cast", ["dq0"], ["dq0_fp16"], name="cast0", to=TensorProto.FLOAT16),
        helper.make_node("DequantizeLinear", ["w_conv", "w_scale", "w_zero"], ["w_conv_dq"], name="w_conv_dq_node"),
        helper.make_node("Cast", ["w_conv_dq"], ["w_conv_fp16"], name="w_conv_cast", to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["dq0_fp16", "w_conv_fp16", "bias"], ["conv0"], name="conv0", pads=[1, 1, 1, 1]),
        helper.make_node("Cast", ["conv0"], ["conv0_fp32"], name="conv0_cast", to=TensorProto.FLOAT),
        helper.make_node("QuantizeLinear", ["conv0_fp32", "x_scale", "x_zero"], ["q1"], name="q1_node"),
        helper.make_node("DequantizeLinear", ["q1", "x_scale", "x_zero"], ["dq1"], name="dq1_node"),
        helper.make_node("Cast", ["dq1"], ["dq1_fp16"], name="cast1", to=TensorProto.FLOAT16),
        helper.make_node("DequantizeLinear", ["w_mm", "w_scale", "w_zero"], ["w_mm_dq"], name="w_mm_dq_node", axis=1),
        helper.make_node("Cast", ["w_mm_dq"], ["w_mm_fp16"], name="w_mm_cast", to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["dq1_fp16", "w_mm_fp16"], ["output"], name="matmul0"),
    ]
    graph = helper.make_graph(
        nodes,
        "qdq_cast_chain",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 2])],
        initializers,
    )
    path = tmp_path / "qdq_cast_chain.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9),
        str(path),
    )

    summary = validate_prequantized_qdq_onnx(path)

    assert summary["quantized_compute_ops"] == {"Conv": 1, "MatMul": 1}
    assert summary["total_quantized_compute_ops"] == 2


def test_validate_prequantized_qdq_rejects_custom_domain(tmp_path):
    from stereo_runtime.migraphx_quantization import (
        QuantizationUnavailableError,
        validate_prequantized_qdq_onnx,
    )

    path = _qdq_conv_model(tmp_path / "custom_domain.onnx", custom_domain="com.microsoft")

    with pytest.raises(QuantizationUnavailableError, match="unsupported operator domains"):
        validate_prequantized_qdq_onnx(path)


def test_validate_prequantized_qdq_rejects_missing_qdq_nodes(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from stereo_runtime.migraphx_quantization import (
        QuantizationUnavailableError,
        validate_prequantized_qdq_onnx,
    )

    graph = helper.make_graph(
        [helper.make_node("Relu", ["input"], ["output"])],
        "plain_relu",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    path = tmp_path / "plain.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))

    with pytest.raises(QuantizationUnavailableError, match="both QuantizeLinear and DequantizeLinear"):
        validate_prequantized_qdq_onnx(path)


def test_validate_prequantized_qdq_rejects_nonpositive_scale(tmp_path):
    from stereo_runtime.migraphx_quantization import (
        QuantizationUnavailableError,
        validate_prequantized_qdq_onnx,
    )

    path = _qdq_conv_model(tmp_path / "zero_scale.onnx", scale_value=0.0)

    with pytest.raises(QuantizationUnavailableError, match="invalid scale tensor"):
        validate_prequantized_qdq_onnx(path)


def test_build_migraphx_graph_prequantized_qdq_preserves_fp16_lowered_qdq_graph(
    monkeypatch,
    tmp_path,
):
    from stereo_runtime.providers.amd import migraphx as migraphx_provider

    calls: list[object] = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

        def print(self):
            os.write(1, b"symbol_name=mlir_quant_convolution_dequantizelinear\n")

    def fake_parse(path):
        calls.append(("parse", Path(path).name))
        return Program()

    fake_mx = types.SimpleNamespace(
        parse_onnx=fake_parse,
        get_target=lambda name: name,
        autocast_fp8=lambda _prog: pytest.fail("prequantized QDQ must not use FP8 fallback"),
        quantize_fp16=lambda _prog: pytest.fail(
            "prequantized QDQ already contains FP16-lowered float ops; a second MIGraphX FP16 pass would strip zero points"
        ),
        save=lambda _prog, path: calls.append(("save", Path(path).name)),
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    monkeypatch.setattr(
        "stereo_runtime.migraphx_quantization.quantize_onnx_int8_for_migraphx",
        lambda *_args, **_kwargs: pytest.fail("prequantized QDQ must not re-quantize"),
    )

    onnx_path = _qdq_conv_model(tmp_path / "model_fp32.onnx")
    graph_path = tmp_path / "model.mgx"
    assert (
        migraphx_provider.build_migraphx_graph(
            onnx_path,
            graph_path,
            precision="int8",
            prequantized_qdq=True,
            force=True,
        )
        == graph_path
    )
    assert ("parse", onnx_path.name) in calls
    assert ("compile", "gpu", False) in calls
    assert ("save", graph_path.name) in calls


def test_build_migraphx_graph_prequantized_qdq_rejects_missing_int8_kernels(
    monkeypatch,
    tmp_path,
):
    from stereo_runtime.providers.amd import migraphx as migraphx_provider

    class Program:
        def compile(self, target, offload_copy=False):
            del target, offload_copy

        def print(self):
            os.write(1, b"symbol_name=hip_copy_kernel\n")

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda _path: Program(),
        get_target=lambda name: name,
        quantize_fp16=lambda _prog: None,
        save=lambda *_args: pytest.fail("unverified graph must not be saved"),
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = _qdq_conv_model(tmp_path / "model_fp32.onnx")

    with pytest.raises(RuntimeError, match="without quant_convolution"):
        migraphx_provider.build_migraphx_graph(
            onnx_path,
            tmp_path / "model.mgx",
            precision="int8",
            prequantized_qdq=True,
            force=True,
        )


def test_verify_migraphx_quantized_kernels_accepts_fused_quant_dot():
    from stereo_runtime.providers.amd.migraphx import _verify_migraphx_quantized_kernels

    class Program:
        def print(self):
            os.write(1, b"symbol_name=mlir_quantizelinear_quant_dot_dequantizelinear\n")

    summary = _verify_migraphx_quantized_kernels(Program())

    assert summary["quant_dot"] == 1
    assert summary["quant_convolution"] == 0


def test_build_migraphx_graph_default_int8_path_still_quantizes(monkeypatch, tmp_path):
    from stereo_runtime.providers.amd import migraphx as migraphx_provider

    calls: list[object] = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

        def print(self):
            os.write(1, b"symbol_name=mlir_quant_convolution\n")

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: calls.append(("parse", Path(path).name)) or Program(),
        get_target=lambda name: name,
        autocast_fp8=lambda _prog: calls.append(("autocast_fp8",)),
        quantize_fp16=lambda _prog: calls.append(("quantize_fp16",)),
        save=lambda _prog, _path: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)

    def fake_quantizer(source, target, *, calibration_data):
        calls.append(("quantize_int8", len(calibration_data)))
        Path(target).write_bytes(Path(source).read_bytes())

    monkeypatch.setattr(
        "stereo_runtime.migraphx_quantization.quantize_onnx_int8_for_migraphx",
        fake_quantizer,
    )
    onnx_path = _qdq_conv_model(tmp_path / "model_fp32.onnx")
    graph_path = tmp_path / "model.mgx"

    migraphx_provider.build_migraphx_graph(
        onnx_path,
        graph_path,
        precision="int8",
        calibration_data=[torch.zeros(1, 3, 8, 8)],
        force=True,
    )

    assert ("quantize_int8", 1) in calls
    assert ("autocast_fp8",) in calls
    assert ("compile", "gpu", False) in calls


class _FakeTrTensor:
    def __init__(self, name: str, shape: tuple[int, ...]) -> None:
        self.name = name
        self.shape = shape


class _FakeTrLayer:
    def __init__(self, layer_type: object, name: str) -> None:
        self.type = layer_type
        self.name = name
        self.precision = None


def _fake_tensorrt_module():
    calls: dict[str, list[object]] = {
        "flags": [],
        "quant_flags": [],
        "calibrator_set": [],
        "parsed": [],
    }

    class Logger:
        ERROR = 0

        def __init__(self, _level: int) -> None:
            pass

    class NetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 1

    class LayerType:
        QUANTIZE = "QUANTIZE"
        DEQUANTIZE = "DEQUANTIZE"
        SOFTMAX = "SOFTMAX"
        MATRIX_MULTIPLY = "MATMUL"

    class BuilderFlag:
        FP16 = "FP16"
        INT8 = "INT8"
        TF32 = "TF32"
        OBEY_PRECISION_CONSTRAINTS = "OBEY"
        SPARSE_WEIGHTS = "SPARSE"

    class QuantizationFlag:
        CALIBRATE_BEFORE_FUSION = "CALIBRATE"

    class MemoryPoolType:
        WORKSPACE = "WORKSPACE"

    class OptimizationProfile:
        def set_shape(self, *_args):
            return None

    class Config:
        def __init__(self) -> None:
            self._calibrator = None

        @property
        def int8_calibrator(self):
            return self._calibrator

        @int8_calibrator.setter
        def int8_calibrator(self, value):
            self._calibrator = value
            calls["calibrator_set"].append(value)

        def set_flag(self, flag):
            calls["flags"].append(flag)

        def set_quantization_flag(self, flag):
            calls["quant_flags"].append(flag)

        def set_memory_pool_limit(self, *_args):
            return None

        def add_optimization_profile(self, _profile):
            return None

        def set_calibration_profile(self, _profile):
            return None

    class Network:
        num_layers = 2

        def get_layer(self, index):
            return _FakeTrLayer(LayerType.QUANTIZE if index == 0 else LayerType.DEQUANTIZE, f"layer{index}")

        def get_input(self, _index):
            return _FakeTrTensor("input", (1, 3, 8, 8))

    class Parser:
        def __init__(self, _network, _logger) -> None:
            self.num_errors = 0

        def parse(self, data, path=None):
            calls["parsed"].append((data, path))
            return True

        def get_error(self, _index):
            return ""

    class Builder:
        def __init__(self, _logger) -> None:
            self.config = Config()

        def create_network(self, _flags):
            return Network()

        def create_builder_config(self):
            return self.config

        def create_optimization_profile(self):
            return OptimizationProfile()

        def build_serialized_network(self, _network, _config):
            return b"fake-trt-engine"

    module = types.ModuleType("tensorrt")
    module.Logger = Logger
    module.NetworkDefinitionCreationFlag = NetworkDefinitionCreationFlag
    module.LayerType = LayerType
    module.BuilderFlag = BuilderFlag
    module.QuantizationFlag = QuantizationFlag
    module.MemoryPoolType = MemoryPoolType
    module.Builder = Builder
    module.OnnxParser = Parser
    module.calls = calls
    return module


def test_build_native_tensorrt_prequantized_qdq_skips_quantizer_and_calibrator(
    monkeypatch,
    tmp_path,
):
    from stereo_runtime.providers.nvidia import tensorrt_native

    fake_trt = _fake_tensorrt_module()
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(tensorrt_native, "ensure_tensorrt_dll_path", lambda: None)
    monkeypatch.setattr(tensorrt_native, "_attach_tensorrt_progress_monitor", lambda *_args: None)
    monkeypatch.setattr(
        "stereo_runtime.onnx_fp8_quantization.quantize_onnx_int8_modelopt",
        lambda *_args, **_kwargs: pytest.fail("prequantized QDQ must not run ModelOpt/ORT quantization"),
    )
    monkeypatch.setattr(
        tensorrt_native,
        "_make_tensorrt_entropy_calibrator",
        lambda *_args, **_kwargs: pytest.fail("prequantized QDQ must not attach a calibrator"),
    )

    onnx_path = _qdq_conv_model(tmp_path / "model_fp32_qdq.onnx")
    engine_path = tmp_path / "model.trt"

    result = tensorrt_native.build_native_tensorrt_engine(
        onnx_path,
        engine_path,
        precision="int8",
        prequantized_qdq=True,
        force=True,
    )

    assert result == engine_path
    assert engine_path.read_bytes() == b"fake-trt-engine"
    assert fake_trt.BuilderFlag.INT8 in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.FP16 not in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS in fake_trt.calls["flags"]
    assert fake_trt.calls["calibrator_set"] == []
    assert fake_trt.calls["parsed"]
