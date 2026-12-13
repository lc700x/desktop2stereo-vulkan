"""Shared depth precision selection and legacy settings migration."""

from __future__ import annotations

from typing import Any, Literal

PrecisionMode = Literal["fp32", "fp16", "fp8", "int8"]
PrecisionSetting = Literal["FP32", "FP16", "FP8", "INT8"]

PRECISION_SETTINGS: tuple[PrecisionSetting, ...] = ("FP32", "FP16", "FP8", "INT8")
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
    if fp16_legacy is not None:
        return "fp16" if bool(fp16_legacy) else "fp32"
    return DEFAULT_PRECISION


def precision_setting(mode: PrecisionMode) -> PrecisionSetting:
    return {"fp32": "FP32", "fp16": "FP16", "fp8": "FP8", "int8": "INT8"}[mode]


def precision_from_settings(settings: dict[str, Any]) -> PrecisionMode:
    return normalize_precision(settings.get("Precision"), fp16_legacy=settings.get("FP16"))
