from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


class _FakeTrTensor:
    def __init__(self, name: str, shape: tuple[int, ...]) -> None:
        self.name = name
        self.shape = shape


class _FakeTrLayer:
    def __init__(self, layer_type: object, name: str) -> None:
        self.type = layer_type
        self.name = name
        self.precision = None


def _fake_tensorrt_module(*, qdq_layers: bool = True):
    calls: dict[str, list[object]] = {
        "flags": [],
        "quant_flags": [],
        "calibrator_set": [],
        "calibration_profiles": [],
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
        CONVOLUTION = "CONVOLUTION"

    class BuilderFlag:
        FP16 = "FP16"
        INT8 = "INT8"
        FP8 = "FP8"
        FP4 = "FP4"
        INT4 = "INT4"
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
            calls["calibration_profiles"].append(_profile)

    class Network:
        def __init__(self) -> None:
            self.num_layers = 2 if qdq_layers else 1

        def get_layer(self, index):
            if qdq_layers:
                layer_type = LayerType.QUANTIZE if index == 0 else LayerType.DEQUANTIZE
            else:
                layer_type = LayerType.CONVOLUTION
            return _FakeTrLayer(layer_type, f"layer{index}")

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


def _patch_build_dependencies(monkeypatch, fake_trt):
    tensorrt_native = __import__(
        "stereo_runtime.providers.nvidia.tensorrt_native",
        fromlist=["build_native_tensorrt_engine"],
    )
    calls: dict[str, list[object]] = {
        "int8_quantize": [],
        "fp8_quantize": [],
        "lower": [],
        "calibrator": [],
    }

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(tensorrt_native, "ensure_tensorrt_dll_path", lambda: None)
    monkeypatch.setattr(tensorrt_native, "_attach_tensorrt_progress_monitor", lambda *_args: None)

    def fake_int8_quantize(source, target, *, calibration_data):
        calls["int8_quantize"].append((Path(source), Path(target), len(calibration_data)))
        Path(target).write_bytes(b"fake-int8-qdq")
        return Path(target)

    def fake_fp8_quantize(source, target, *, calibration_data):
        calls["fp8_quantize"].append((Path(source), Path(target), len(calibration_data)))
        Path(target).write_bytes(b"fake-fp8-qdq")
        return Path(target)

    def fake_lower(source, target):
        calls["lower"].append((Path(source), Path(target)))
        Path(target).write_bytes(b"fake-lowered-graph")
        return Path(target)

    def fail_calibrator(*_args, **_kwargs):
        calls["calibrator"].append(True)
        raise AssertionError("explicit INT8 Q/DQ builds must not attach an entropy calibrator")

    monkeypatch.setattr(
        "stereo_runtime.migraphx_quantization.quantize_onnx_int8_qdq",
        fake_int8_quantize,
    )
    monkeypatch.setattr(
        "stereo_runtime.onnx_fp8_quantization.quantize_onnx_fp8",
        fake_fp8_quantize,
    )
    monkeypatch.setattr(
        "stereo_runtime.migraphx_quantization.lower_onnx_float_ops_to_fp16",
        fake_lower,
    )
    monkeypatch.setattr(tensorrt_native, "_make_tensorrt_entropy_calibrator", fail_calibrator)
    return tensorrt_native, calls


def test_native_tensorrt_int8_obeys_explicit_qdq_without_implicit_calibrator(monkeypatch, tmp_path):
    fake_trt = _fake_tensorrt_module(qdq_layers=True)
    tensorrt_native, calls = _patch_build_dependencies(monkeypatch, fake_trt)

    onnx_path = tmp_path / "model_fp32.onnx"
    engine_path = tmp_path / "model_int8.trt"
    onnx_path.write_bytes(b"source")

    result = tensorrt_native.build_native_tensorrt_engine(
        onnx_path,
        engine_path,
        precision="int8",
        calibration_data=[object()],
        calibration_cache_path=tmp_path / "model.calib",
        force=True,
    )

    assert result == engine_path
    assert engine_path.read_bytes() == b"fake-trt-engine"
    assert len(calls["int8_quantize"]) == 1
    assert calls["int8_quantize"][0][2] == 1
    assert len(calls["lower"]) == 1
    assert calls["fp8_quantize"] == []
    assert calls["calibrator"] == []
    assert fake_trt.BuilderFlag.INT8 in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.FP16 in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS in fake_trt.calls["flags"]
    assert fake_trt.QuantizationFlag.CALIBRATE_BEFORE_FUSION not in fake_trt.calls["quant_flags"]
    assert fake_trt.calls["calibrator_set"] == []
    assert fake_trt.calls["parsed"]
    assert not (engine_path.with_name("model_int8_int8_qdq.onnx")).exists()


def test_native_tensorrt_int8_rejects_missing_qdq_layers(monkeypatch, tmp_path):
    fake_trt = _fake_tensorrt_module(qdq_layers=False)
    tensorrt_native, calls = _patch_build_dependencies(monkeypatch, fake_trt)

    onnx_path = tmp_path / "model_fp32.onnx"
    engine_path = tmp_path / "model_int8.trt"
    onnx_path.write_bytes(b"source")

    with pytest.raises(RuntimeError, match="did not import explicit Q/DQ layers"):
        tensorrt_native.build_native_tensorrt_engine(
            onnx_path,
            engine_path,
            precision="int8",
            calibration_data=[object()],
            force=True,
        )

    assert not engine_path.exists()
    assert len(calls["int8_quantize"]) == 1
    assert calls["calibrator"] == []


def test_native_tensorrt_fp8_keeps_fp16_builder_flag(monkeypatch, tmp_path):
    fake_trt = _fake_tensorrt_module(qdq_layers=True)
    tensorrt_native, calls = _patch_build_dependencies(monkeypatch, fake_trt)

    onnx_path = tmp_path / "model_fp32.onnx"
    engine_path = tmp_path / "model_fp8.trt"
    onnx_path.write_bytes(b"source")

    result = tensorrt_native.build_native_tensorrt_engine(
        onnx_path,
        engine_path,
        precision="fp8",
        calibration_data=[object()],
        force=True,
    )

    assert result == engine_path
    assert len(calls["fp8_quantize"]) == 1
    assert fake_trt.BuilderFlag.FP8 in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.FP16 in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.INT8 not in fake_trt.calls["flags"]
    assert fake_trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS not in fake_trt.calls["flags"]
    assert calls["calibrator"] == []
