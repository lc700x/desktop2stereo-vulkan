"""GPU architecture and precision capability detection.

The GUI, runtime adapters, and benchmark scripts share this module so a precision
option is only exposed when the GPU family, active accelerator API, and model
compatibility all agree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .model_capabilities import (
    DISABLE_MIGRAPHX_KEYWORDS,
    DISABLE_TRT_INT8_KEYWORDS,
    DISABLE_TRT_KEYWORDS,
)
from .precision import PrecisionMode, PrecisionSetting, precision_setting

ArchitectureSource = Literal["architecture", "runtime", "model", "cpu"]
BACKEND_TENSORRT = "tensorrt_native"
BACKEND_MIGRAPHX = "migraphx_rocm"
PRECISION_DISPLAY_ORDER: tuple[PrecisionMode, ...] = (
    "int4",
    "nvfp4",
    "mxfp4",
    "int8",
    "fp8",
    "fp16",
    "fp32",
)


@dataclass(frozen=True)
class PrecisionCapability:
    mode: PrecisionMode
    available: bool
    reason: str
    source: ArchitectureSource

    @property
    def setting(self) -> PrecisionSetting:
        return precision_setting(self.mode)


@dataclass(frozen=True)
class GpuComputeProfile:
    vendor: Literal["nvidia", "amd", "cpu", "other"]
    architecture: str
    arch_token: str
    device_name: str
    device_index: int
    runtime: Literal["cuda", "rocm", "cpu", "other"]
    hardware_precisions: tuple[PrecisionMode, ...]
    notes: tuple[str, ...] = ()

    def to_report(self) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "architecture": self.architecture,
            "arch_token": self.arch_token,
            "device_name": self.device_name,
            "device_index": self.device_index,
            "runtime": self.runtime,
            "hardware_precisions": list(self.hardware_precisions),
            "notes": list(self.notes),
        }


def _nvidia_architecture(compute_capability: tuple[int, int]) -> str:
    major, minor = compute_capability
    if (major, minor) >= (10, 0):
        return "blackwell"
    if (major, minor) >= (8, 9):
        return "ada"
    if (major, minor) >= (8, 0):
        return "ampere"
    if (major, minor) >= (7, 5):
        return "turing"
    return "unsupported"


def _amd_architecture(arch_token: str) -> str:
    token = arch_token.strip().casefold()
    if token.startswith("gfx12"):
        return "rdna4"
    if token.startswith("gfx11"):
        return "rdna3"
    if token.startswith("gfx103"):
        return "rdna2"
    return "unsupported"


def _hardware_precisions(vendor: str, architecture: str) -> tuple[PrecisionMode, ...]:
    if vendor == "cpu":
        return ("fp32",)
    if vendor == "nvidia":
        if architecture == "turing" or architecture == "ampere":
            return ("fp32", "fp16", "int8", "int4")
        if architecture == "ada":
            return ("fp32", "fp16", "int8", "fp8", "int4")
        if architecture == "blackwell":
            return ("fp32", "fp16", "int8", "fp8", "nvfp4", "mxfp4", "int4")
    if vendor == "amd":
        if architecture in {"rdna2", "rdna3"}:
            return ("fp32", "fp16", "int8", "mxfp4", "int4")
        if architecture == "rdna4":
            return ("fp32", "fp16", "int8", "fp8", "mxfp4", "int4")
    return ("fp32", "fp16")


def detect_gpu_profile(device: str | torch.device | None = None, *, device_index: int | None = None) -> GpuComputeProfile:
    """Detect one GPU without requiring accelerator packages to be importable."""

    resolved = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if resolved.type == "cuda" and torch.cuda.is_available():
        index = int(resolved.index if resolved.index is not None else (device_index or 0))
        props = torch.cuda.get_device_properties(index)
        name = str(props.name)
        is_rocm = bool(getattr(torch.version, "hip", None))
        if is_rocm:
            arch_token = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
            architecture = _amd_architecture(arch_token)
            return GpuComputeProfile(
                vendor="amd",
                architecture=architecture,
                arch_token=arch_token,
                device_name=name,
                device_index=index,
                runtime="rocm",
                hardware_precisions=_hardware_precisions("amd", architecture),
            )
        capability = torch.cuda.get_device_capability(index)
        architecture = _nvidia_architecture(capability)
        arch_token = f"sm_{capability[0]}{capability[1]}"
        return GpuComputeProfile(
            vendor="nvidia",
            architecture=architecture,
            arch_token=arch_token,
            device_name=name,
            device_index=index,
            runtime="cuda",
            hardware_precisions=_hardware_precisions("nvidia", architecture),
        )
    return GpuComputeProfile(
        vendor="cpu",
        architecture="cpu",
        arch_token="cpu",
        device_name="CPU",
        device_index=0,
        runtime="cpu",
        hardware_precisions=("fp32",),
        notes=("GPU-only depth inference is enabled; CPU inference is not permitted.",),
    )


def _tensorrt_flags(trt_module: Any | None) -> set[str]:
    if trt_module is None:
        try:
            import tensorrt as trt_module  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001 - optional accelerator package
            return set()
    return {name for name in dir(getattr(trt_module, "BuilderFlag", object())) if name.isupper()}


def _migraphx_api(mx_module: Any | None) -> set[str]:
    if mx_module is None:
        try:
            import migraphx as mx_module  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001 - optional accelerator package
            return set()
    return set(dir(mx_module))


def _model_allowed(model_name: str | None, backend: str) -> tuple[bool, str]:
    if not model_name:
        return True, ""
    name = model_name.casefold()
    blocked = DISABLE_TRT_KEYWORDS if backend == BACKEND_TENSORRT else DISABLE_MIGRAPHX_KEYWORDS
    if any(keyword in name for keyword in blocked):
        return False, f"{backend} is disabled for model {model_name}."
    return True, ""


def precision_capabilities(
    profile: GpuComputeProfile,
    *,
    backend: str | None = None,
    model_name: str | None = None,
    trt_module: Any | None = None,
    mx_module: Any | None = None,
    quantization_probe: Callable[[PrecisionMode], tuple[bool, str]] | None = None,
) -> tuple[PrecisionCapability, ...]:
    """Resolve every precision mode to an availability decision with a reason."""

    capabilities: dict[PrecisionMode, PrecisionCapability] = {
        "fp32": PrecisionCapability("fp32", True, "Always available for depth inference.", "architecture"),
        "fp16": PrecisionCapability(
            "fp16",
            profile.vendor != "cpu",
            "GPU FP16 is required for this build." if profile.vendor == "cpu" else "GPU FP16 is supported.",
            "cpu" if profile.vendor == "cpu" else "architecture",
        ),
        "fp8": PrecisionCapability("fp8", False, "FP8 is not supported on this GPU.", "architecture"),
        "int8": PrecisionCapability("int8", False, "INT8 is not supported on this GPU.", "architecture"),
        "nvfp4": PrecisionCapability("nvfp4", False, "NVFP4 requires a native FP4 backend.", "architecture"),
        "mxfp4": PrecisionCapability("mxfp4", False, "MXFP4 requires a native FP4 backend.", "architecture"),
        "int4": PrecisionCapability("int4", False, "INT4 requires a native INT4 backend.", "architecture"),
    }
    if profile.vendor == "cpu":
        return tuple(capabilities[mode] for mode in PRECISION_DISPLAY_ORDER)

    model_allowed, model_reason = _model_allowed(model_name, backend or "")
    if not model_allowed:
        for mode in ("fp8", "int8", "nvfp4", "mxfp4", "int4"):
            current = capabilities[mode]
            capabilities[mode] = PrecisionCapability(current.mode, False, model_reason, "model")
        return tuple(capabilities[mode] for mode in PRECISION_DISPLAY_ORDER)

    if backend == BACKEND_TENSORRT and profile.vendor == "nvidia":
        flags = _tensorrt_flags(trt_module)
        if "INT8" in flags and "int8" in profile.hardware_precisions:
            blocked_int8 = any(
                keyword in str(model_name or "").casefold()
                for keyword in DISABLE_TRT_INT8_KEYWORDS
            )
            capabilities["int8"] = PrecisionCapability(
                "int8",
                not blocked_int8,
                (
                    "INT8 is disabled for this model because its validation gate did not pass."
                    if blocked_int8
                    else "TensorRT INT8 is available."
                ),
                "model" if blocked_int8 else "runtime",
            )
        elif "int8" in profile.hardware_precisions:
            capabilities["int8"] = PrecisionCapability("int8", False, "TensorRT does not expose BuilderFlag.INT8.", "runtime")
        if "FP8" in flags and "fp8" in profile.hardware_precisions:
            capabilities["fp8"] = PrecisionCapability("fp8", True, "TensorRT FP8 is available.", "runtime")
        elif "fp8" in profile.hardware_precisions:
            capabilities["fp8"] = PrecisionCapability("fp8", False, "TensorRT does not expose BuilderFlag.FP8.", "runtime")
        if profile.architecture == "blackwell" and "FP4" in flags:
            if quantization_probe is None:
                from .onnx_fp4_quantization import quantization_available as quantization_probe

            nv_available, nv_reason = quantization_probe("nvfp4")
            capabilities["nvfp4"] = PrecisionCapability(
                "nvfp4",
                nv_available,
                nv_reason if not nv_available else "TensorRT and ModelOpt NVFP4 are available.",
                "runtime",
            )
            mx_available, mx_reason = quantization_probe("mxfp4")
            capabilities["mxfp4"] = PrecisionCapability(
                "mxfp4",
                mx_available,
                mx_reason,
                "runtime",
            )
        if "INT4" in flags and "int4" in profile.hardware_precisions:
            if quantization_probe is None:
                from .onnx_fp4_quantization import quantization_available as quantization_probe

            int4_available, int4_reason = quantization_probe("int4")
            capabilities["int4"] = PrecisionCapability(
                "int4",
                int4_available,
                int4_reason,
                "runtime",
            )
    elif backend == BACKEND_MIGRAPHX and profile.vendor == "amd":
        api = _migraphx_api(mx_module)
        if "quantize_int8" in api and "int8" in profile.hardware_precisions:
            capabilities["int8"] = PrecisionCapability("int8", True, "MIGraphX INT8 is available.", "runtime")
        elif "int8" in profile.hardware_precisions:
            capabilities["int8"] = PrecisionCapability("int8", False, "MIGraphX does not expose quantize_int8.", "runtime")
        if "quantize_fp8" in api and "fp8" in profile.hardware_precisions:
            capabilities["fp8"] = PrecisionCapability("fp8", True, "MIGraphX FP8 is available.", "runtime")
        elif "fp8" in profile.hardware_precisions:
            capabilities["fp8"] = PrecisionCapability("fp8", False, "MIGraphX does not expose quantize_fp8.", "runtime")
        capabilities["nvfp4"] = PrecisionCapability(
            "nvfp4",
            False,
            "NVFP4 is an NVIDIA TensorRT format and is not available through MIGraphX.",
            "architecture",
        )
        for mode in ("mxfp4", "int4"):
            if mode not in profile.hardware_precisions:
                capabilities[mode] = PrecisionCapability(
                    mode,
                    False,
                    f"{mode.upper()} is not supported by this AMD architecture.",
                    "architecture",
                )
                continue
            if quantization_probe is None:
                from .migraphx_lowbit_quantization import quantization_available as quantization_probe

            lowbit_available, lowbit_reason = quantization_probe(mode)
            capabilities[mode] = PrecisionCapability(
                mode,
                lowbit_available,
                lowbit_reason,
                "runtime",
            )

    # Measured profiles are authoritative for quality and speed. This gate is
    # fail-closed for any model/precision that was benchmarked and did not beat
    # its FP16 baseline; unmeasured combinations remain runtime-probed.
    from .precision_validation import precision_validation

    for mode, capability in tuple(capabilities.items()):
        if not capability.available:
            continue
        validation = precision_validation(
            profile,
            model_name=model_name,
            mode=mode,
        )
        if validation is not None and not validation.available:
            capabilities[mode] = PrecisionCapability(
                mode,
                False,
                validation.reason,
                "runtime",
            )
    return tuple(capabilities[mode] for mode in PRECISION_DISPLAY_ORDER)


def precision_settings(
    profile: GpuComputeProfile,
    *,
    backend: str | None,
    model_name: str | None,
    trt_module: Any | None = None,
    mx_module: Any | None = None,
    quantization_probe: Callable[[PrecisionMode], tuple[bool, str]] | None = None,
) -> tuple[PrecisionSetting, ...]:
    return tuple(
        capability.setting
        for capability in precision_capabilities(
            profile,
            backend=backend,
            model_name=model_name,
            trt_module=trt_module,
            mx_module=mx_module,
            quantization_probe=quantization_probe,
        )
        if capability.available
    )
