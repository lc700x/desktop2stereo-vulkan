from __future__ import annotations

import torch
from stereo_runtime.adapter import runtime_config_from_d2s_settings


def test_rocm_respects_disabled_migraphx_setting(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "MIGraphX": False,
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "pytorch_rocm"
    assert config.build_migraphx_graph is False


def test_rocm_uses_migraphx_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "MIGraphX": True,
            "Depth CUDA Graph": True,
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "migraphx_rocm"
    assert config.build_migraphx_graph is False
    assert config.use_cuda_graph is False


def test_rocm_uses_migraphx_for_depthpro2(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "DepthPro2-S",
            "MIGraphX": True,
            "Recompile MIGraphX": True,
            "FP16": False,
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "migraphx_rocm"
    assert config.build_migraphx_graph is True
    assert config.force_rebuild_migraphx is True
    assert config.onnx_dtype == "fp16"


def test_rocm_int8_uses_fp32_source_and_migraphx(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "MIGraphX": True,
            "Precision": "INT8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "migraphx_rocm"
    assert config.precision == "int8"
    assert config.onnx_dtype == "fp32"
    assert config.build_migraphx_graph is False


def test_rocm_fp8_uses_fp32_source_and_migraphx(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "MIGraphX": True,
            "Precision": "FP8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "migraphx_rocm"
    assert config.precision == "fp8"
    assert config.onnx_dtype == "fp32"
    assert config.build_migraphx_graph is False


def test_nvidia_fp8_uses_tensorrt_and_fp32_source(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "TensorRT": True,
            "Precision": "FP8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "tensorrt_native"
    assert config.precision == "fp8"
    assert config.onnx_dtype == "fp32"
    assert config.build_trt_engine is False


def test_nvidia_int8_uses_tensorrt_and_fp32_source(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "TensorRT": True,
            "Precision": "INT8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "tensorrt_native"
    assert config.precision == "int8"
    assert config.onnx_dtype == "fp32"
    assert config.build_trt_engine is False


def test_nvidia_recompile_checkbox_is_the_only_cached_engine_rebuild_request(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    normal = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "TensorRT": True,
        },
        cache_dir=tmp_path,
        device="cuda",
    )
    forced = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "TensorRT": True,
            "Recompile TensorRT": True,
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert normal.build_trt_engine is False
    assert normal.force_rebuild_trt is False
    assert forced.build_trt_engine is True
    assert forced.force_rebuild_trt is True


def test_int8_without_accelerator_falls_back_to_fp16(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "Precision": "INT8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.precision == "fp16"
    assert config.onnx_dtype == "fp16"


def test_fp8_without_accelerator_falls_back_to_fp16(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Base",
            "Precision": "FP8",
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.precision == "fp16"
    assert config.onnx_dtype == "fp16"


def test_nvidia_ignores_stale_migraphx_toggle_when_tensorrt_is_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Small",
            "MIGraphX": True,
            "TensorRT": True,
        },
        cache_dir=tmp_path,
        device="cuda",
    )

    assert config.depth_backend == "tensorrt_native"


def test_macos_ignores_stale_windows_gpu_backend_toggles(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)

    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Small",
            "MIGraphX": True,
            "TensorRT": True,
        },
        cache_dir=tmp_path,
        device="mps",
    )

    assert config.depth_backend == "auto"
