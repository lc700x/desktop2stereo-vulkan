from __future__ import annotations

import pytest

from stereo_runtime.gpu_capabilities import (
    BACKEND_MIGRAPHX,
    BACKEND_TENSORRT,
    GpuComputeProfile,
    precision_capabilities,
    precision_settings,
)


@pytest.fixture(autouse=True)
def _disable_bundled_measured_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(tmp_path / "missing.json"))


class FakeBuilderFlag:
    INT8 = object()
    FP8 = object()
    FP4 = object()
    INT4 = object()


class FakeTensorRT:
    BuilderFlag = FakeBuilderFlag


class FakeMIGraphX:
    @staticmethod
    def quantize_int8():
        return None

    @staticmethod
    def quantize_fp8():
        return None


def _profile(vendor, architecture, modes, token):
    return GpuComputeProfile(
        vendor=vendor,
        architecture=architecture,
        arch_token=token,
        device_name=f"{vendor}-{architecture}",
        device_index=0,
        runtime="cuda" if vendor == "nvidia" else "rocm",
        hardware_precisions=tuple(modes),
    )


def _quant_probe(mode):
    available = mode in {"fp8", "int4"}
    return available, f"{mode} probe" if available else f"{mode} unavailable"


def _quant_probe_with_nvfp4(mode):
    available = mode in {"fp8", "nvfp4", "int4"}
    return available, f"{mode} probe"


def _amd_quant_probe(mode):
    available = mode == "int4"
    return available, f"{mode} MIGraphX probe"


def test_nvidia_precision_matrix_matches_architecture_capabilities():
    turing = _profile("nvidia", "turing", ("fp32", "fp16", "int8", "int4"), "sm_75")
    ada = _profile("nvidia", "ada", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_89")
    blackwell = _profile(
        "nvidia",
        "blackwell",
        ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4"),
        "sm_120",
    )

    assert precision_settings(
        turing,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    ) == ("INT4", "INT8", "FP16", "FP32")
    assert precision_settings(
        ada,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")
    assert precision_settings(
        blackwell,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")

    nvfp4_capabilities = precision_capabilities(
        blackwell,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe_with_nvfp4,
    )
    assert [cap.setting for cap in nvfp4_capabilities if cap.available] == [
        "INT4",
        "NVFP4",
        "INT8",
        "FP8",
        "FP16",
        "FP32",
    ]


def test_tensorrt_precision_probes_dispatch_by_mode(monkeypatch):
    from stereo_runtime import gpu_capabilities
    from stereo_runtime import onnx_fp4_quantization, onnx_fp8_quantization

    calls = []

    def fp8_probe(mode):
        calls.append(("fp8", mode))
        return True, "fp8 probe"

    def fp4_probe(mode):
        calls.append(("fp4", mode))
        return True, f"{mode} probe"

    monkeypatch.setattr(onnx_fp8_quantization, "quantization_available", fp8_probe)
    monkeypatch.setattr(onnx_fp4_quantization, "quantization_available", fp4_probe)
    profile = _profile(
        "nvidia",
        "blackwell",
        ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4"),
        "sm_120",
    )

    capabilities = gpu_capabilities.precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
    )

    assert {"FP8", "NVFP4", "INT4"}.issubset(
        {cap.setting for cap in capabilities if cap.available}
    )
    assert ("fp8", "fp8") in calls
    assert ("fp4", "nvfp4") in calls
    assert ("fp4", "int4") in calls
    assert ("fp8", "int4") not in calls


def test_amd_precision_matrix_uses_runtime_lowbit_probes():
    rdna2 = _profile("amd", "rdna2", ("fp32", "fp16", "int8", "int4"), "gfx1030")
    rdna4 = _profile(
        "amd",
        "rdna4",
        ("fp32", "fp16", "int8", "fp8", "int4"),
        "gfx1200",
    )

    assert precision_settings(
        rdna2,
        backend=BACKEND_MIGRAPHX,
        model_name="Depth-Anything-V2-Small",
        mx_module=FakeMIGraphX,
        quantization_probe=_amd_quant_probe,
    ) == ("INT4", "INT8", "FP16", "FP32")
    assert precision_settings(
        rdna4,
        backend=BACKEND_MIGRAPHX,
        model_name="Depth-Anything-V2-Small",
        mx_module=FakeMIGraphX,
        quantization_probe=_amd_quant_probe,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")


def test_model_backend_block_removes_quantized_modes():
    profile = _profile("nvidia", "ada", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_89")
    capabilities = precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="DepthPro-Large",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    )
    assert {cap.setting for cap in capabilities if cap.available} == {"FP32", "FP16"}


def test_video_depth_exposes_quantized_modes_for_tensorrt_validation():
    profile = _profile("nvidia", "ada", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_89")
    capabilities = precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="Video-Depth-Anything-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    )
    assert {"FP32", "FP16", "INT8", "FP8", "INT4"}.issubset(
        {cap.setting for cap in capabilities if cap.available}
    )


def test_tensorrt_int8_is_available_for_flashdepth_after_scoped_quantization():
    profile = _profile("nvidia", "blackwell", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_120")
    capabilities = precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="FlashDepth-S",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
    )
    int8 = next(cap for cap in capabilities if cap.mode == "int8")
    assert int8.available is True
    assert int8.source == "runtime"
    assert "available" in int8.reason.casefold()



def test_cpu_profile_exposes_no_gpu_inference_precision():
    profile = GpuComputeProfile(
        vendor="cpu",
        architecture="cpu",
        arch_token="cpu",
        device_name="CPU",
        device_index=0,
        runtime="cpu",
        hardware_precisions=("fp32",),
    )
    assert precision_settings(profile, backend=None, model_name=None) == ("FP32",)
