"""Shared depth precision selection and legacy settings migration."""

from __future__ import annotations

from typing import Any, Literal

PrecisionMode = Literal["fp32", "fp16", "fp8", "int8", "nvfp4", "mxfp4", "int4"]
PrecisionSetting = Literal["FP32", "FP16", "FP8", "INT8", "NVFP4", "MXFP4", "INT4"]

PRECISION_SETTINGS: tuple[PrecisionSetting, ...] = (
    "INT4",
    "NVFP4",
    "MXFP4",
    "INT8",
    "FP8",
    "FP16",
    "FP32",
)
QUANTIZED_PRECISIONS: tuple[PrecisionMode, ...] = ("fp8", "int8", "nvfp4", "mxfp4", "int4")
DEFAULT_PRECISION: PrecisionMode = "fp16"


def normalize_precision(value: Any, *, fp16_legacy: Any = None) -> PrecisionMode:
    """Normalize a user-facing precision value to the runtime spelling.

    ``Precision`` is authoritative. The legacy ``FP16`` boolean is accepted so
    existing settings files continue to load without a separate migration.
    Unknown values intentionally resolve to the safe FP16 default.
    """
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
