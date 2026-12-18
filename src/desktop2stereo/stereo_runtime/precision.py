"""Shared depth precision selection and legacy settings migration."""

from __future__ import annotations

from typing import Any, Literal

PrecisionMode = Literal["fp32", "fp16", "fp8", "int8", "nvfp4", "mxfp4", "int4"]
PrecisionSetting = Literal["FP32", "FP16", "FP8", "INT8", "NVFP4", "MXFP4", "INT4"]

PRECISION_SETTINGS: tuple[PrecisionSetting, ...] = (
    "INT4",
    "NVFP4",
    "INT8",
    "FP8",
    "FP16",
    "FP32",
)
QUANTIZED_PRECISIONS: tuple[PrecisionMode, ...] = ("fp8", "int8", "nvfp4", "int4")
DEFAULT_PRECISION: PrecisionMode = "fp16"
# User-facing Auto option shared by the GPU Precision selector (TensorRT on
# NVIDIA, MIGraphX on AMD) and its settings persistence.
PRECISION_AUTO_OPTION = "Auto"


def is_auto_precision(value: Any) -> bool:
    """Return whether a user-facing value requests the Auto recommendation."""
    return str(value if value is not None else "").strip().casefold() == "auto"


def normalize_precision(value: Any, *, fp16_legacy: Any = None) -> PrecisionMode:
    """Normalize a user-facing precision value to the runtime spelling.

    ``Precision`` is authoritative. The legacy ``FP16`` boolean is accepted so
    existing settings files continue to load without a separate migration.
    Unknown values intentionally resolve to the safe FP16 default. ``Auto`` is
    resolved by capability-aware callers (see ``gpu_capabilities``); context-free
    callers keep FP16 as the safe production fallback.
    """
    if is_auto_precision(value):
        return DEFAULT_PRECISION
    if value is not None and str(value).strip():
        key = str(value).strip().casefold().replace("-", "")
        if key in {"fp32", "float32", "32"}:
            return "fp32"
        if key in {"fp16", "float16", "half", "16"}:
            return "fp16"
        if key in {"fp8", "float8", "fp8e4m3", "fp8e5m2"}:
            return "fp8"
        if key in {"int8", "8", "qint8"}:
            return "int8"
        if key in {"nvfp4", "float4", "fp4"}:
            return "nvfp4"
        if key in {"mxfp4", "mxfp4e2m1"}:
            return "mxfp4"
        if key in {"int4", "qint4", "w4a16", "w4a8"}:
            return "int4"
    if fp16_legacy is not None:
        return "fp16" if bool(fp16_legacy) else "fp32"
    return DEFAULT_PRECISION


def precision_setting(mode: PrecisionMode) -> PrecisionSetting:
    return {
        "fp32": "FP32",
        "fp16": "FP16",
        "fp8": "FP8",
        "int8": "INT8",
        "nvfp4": "NVFP4",
        "mxfp4": "MXFP4",
        "int4": "INT4",
    }[mode]


def precision_from_settings(settings: dict[str, Any]) -> PrecisionMode:
    return normalize_precision(settings.get("Precision"), fp16_legacy=settings.get("FP16"))


def precision_selection_from_settings(settings: dict[str, Any]) -> str:
    """Return the dropdown value to restore: Auto or an explicit mode label."""
    if is_auto_precision(settings.get("Precision")):
        return PRECISION_AUTO_OPTION
    return precision_setting(precision_from_settings(settings))


def precision_selection_setting(value: Any, *, default: str = PRECISION_AUTO_OPTION) -> str:
    """Normalize a dropdown value for settings persistence."""
    if is_auto_precision(value):
        return PRECISION_AUTO_OPTION
    setting = str(value or "").strip().upper()
    if setting in PRECISION_SETTINGS:
        return setting
    if is_auto_precision(default):
        return PRECISION_AUTO_OPTION
    return precision_setting(normalize_precision(default))
