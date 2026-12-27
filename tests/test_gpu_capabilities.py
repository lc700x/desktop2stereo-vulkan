from __future__ import annotations

import json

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
        include_unmeasured=True,
    ) == ("INT4", "INT8", "FP16", "FP32")
    assert precision_settings(
        ada,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
        include_unmeasured=True,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")
    assert precision_settings(
        blackwell,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
        include_unmeasured=True,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")

    nvfp4_capabilities = precision_capabilities(
        blackwell,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe_with_nvfp4,
        include_unmeasured=True,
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
    from stereo_runtime import gpu_capabilities, onnx_fp4_quantization, onnx_fp8_quantization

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
        include_unmeasured=True,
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
        include_unmeasured=True,
    ) == ("INT4", "INT8", "FP16", "FP32")
    assert precision_settings(
        rdna4,
        backend=BACKEND_MIGRAPHX,
        model_name="Depth-Anything-V2-Small",
        mx_module=FakeMIGraphX,
        quantization_probe=_amd_quant_probe,
        include_unmeasured=True,
    ) == ("INT4", "INT8", "FP8", "FP16", "FP32")


def test_model_backend_block_removes_quantized_modes():
    profile = _profile("nvidia", "ada", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_89")
    capabilities = precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="DepthPro-Large",
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe,
        include_unmeasured=True,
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
        include_unmeasured=True,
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
        include_unmeasured=True,
    )
    int8 = next(cap for cap in capabilities if cap.mode == "int8")
    assert int8.available is True
    assert int8.source == "runtime"
    assert "available" in int8.reason.casefold()



def test_unmeasured_quantized_modes_are_hidden_in_production():
    profile = _profile("nvidia", "ada", ("fp32", "fp16", "int8", "fp8", "int4"), "sm_89")

    assert precision_settings(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        long_edge=518,
        trt_module=FakeTensorRT,
        quantization_probe=lambda mode: (True, f"{mode} probe"),
    ) == ("FP16", "FP32")


def test_measured_amd_quantized_mode_is_hidden_when_slower(monkeypatch, tmp_path):
    import stereo_runtime.precision_validation as validation_module

    profile = _profile(
        "amd",
        "rdna4",
        ("fp32", "fp16", "int8", "fp8", "int4"),
        "gfx1200",
    )
    fingerprint = {
        "vendor": "amd",
        "arch_token": "gfx1200",
        "device_name": profile.device_name,
        "torch_version": "2.11.0+rocm",
        "torch_cuda": None,
        "torch_hip": "7.16",
        "backend": BACKEND_MIGRAPHX,
        "accelerator": "migraphx",
        "accelerator_version": "0.1.2",
        "implementation_sha256": "b" * 64,
    }
    common = {
        "status": "ok",
        "quality_pass": True,
        "finite": True,
        "zero_free": True,
        "precision_label_pass": True,
        "gpu_only": True,
        "spearman": 0.999,
        "normalized_mae": 0.002,
        "boundary_f1": 0.99,
        "detail_noise_ratio": 0.05,
    }
    profile_path = tmp_path / "amd-precision.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "platforms": {
                    "amd": {
                        "gfx1200": {
                            "models": {
                                "Depth-Anything-V2-Small": {
                                    "long_edge": 518,
                                    "fingerprint": fingerprint,
                                    "fp16": {**common, "fps": 100.0, "p95_ms": 10.0},
                                    "fp8": {
                                        **common,
                                        "fps": 60.0,
                                        "p95_ms": 12.0,
                                        "artifact_size_bytes": 1234,
                                    },
                                    "int8": {
                                        **common,
                                        "fps": 40.0,
                                        "p95_ms": 20.0,
                                        "artifact_size_bytes": 1234,
                                    },
                                    "int4": {
                                        **common,
                                        "fps": 35.0,
                                        "p95_ms": 24.0,
                                        "artifact_size_bytes": 1234,
                                    },
                                }
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(profile_path))
    monkeypatch.setattr(validation_module, "_runtime_fingerprint", lambda *_args: fingerprint)

    assert precision_settings(
        profile,
        backend=BACKEND_MIGRAPHX,
        model_name="Depth-Anything-V2-Small",
        long_edge=518,
        mx_module=FakeMIGraphX,
        quantization_probe=_amd_quant_probe,
    ) == ("FP16", "FP32")


def test_mxfp4_is_always_hidden_from_production():
    profile = _profile(
        "nvidia",
        "blackwell",
        ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4"),
        "sm_120",
    )
    capabilities = precision_capabilities(
        profile,
        backend=BACKEND_TENSORRT,
        model_name="Depth-Anything-V2-Small",
        long_edge=518,
        trt_module=FakeTensorRT,
        quantization_probe=_quant_probe_with_nvfp4,
        include_unmeasured=True,
    )
    mxfp4 = next(cap for cap in capabilities if cap.mode == "mxfp4")
    assert mxfp4.available is False
    assert "hidden" in mxfp4.reason.casefold()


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


def test_production_skips_the_lowbit_probe_the_validation_table_would_reject():
    rdna4 = _profile("amd", "rdna4", ("fp32", "fp16", "int8", "fp8", "int4"), "gfx1200")

    def probe(mode):
        raise AssertionError(f"probed {mode}")

    assert precision_settings(
        rdna4,
        backend=BACKEND_MIGRAPHX,
        model_name="Depth-Anything-V2-Small",
        mx_module=FakeMIGraphX,
        quantization_probe=probe,
    ) == ("FP16", "FP32")
