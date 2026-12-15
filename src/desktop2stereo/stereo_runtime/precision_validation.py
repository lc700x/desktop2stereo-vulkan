"""Fail-closed production validation for measured GPU depth precisions.

The benchmark is authoritative for both quality and speed. Quantized modes are
available in the normal product only when the exact GPU, runtime, model,
resolution, and artifact family have a measured record that passes the
production gate below. Missing or stale measurements are not treated as
implicit approval.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .precision import PrecisionMode

if TYPE_CHECKING:
    from .gpu_capabilities import GpuComputeProfile

DEFAULT_PROFILE_PATH = Path(__file__).with_name("gpu_precision_validation.json")

MIN_SPEARMAN = 0.98
MAX_NORMALIZED_MAE = 0.05
MIN_BOUNDARY_F1 = 0.85
MIN_FPS_RATIO = 1.10
MAX_P95_RATIO = 1.05
FP8_MAX_DETAIL_NOISE_RATIO = 0.25
INT8_MAX_DETAIL_NOISE_RATIO = 0.35
PRODUCTION_PROFILE_SCHEMA_VERSION = 2

_DETAIL_NOISE_LIMITS = {
    "fp8": FP8_MAX_DETAIL_NOISE_RATIO,
    "int8": INT8_MAX_DETAIL_NOISE_RATIO,
    "nvfp4": INT8_MAX_DETAIL_NOISE_RATIO,
    "mxfp4": INT8_MAX_DETAIL_NOISE_RATIO,
    "int4": INT8_MAX_DETAIL_NOISE_RATIO,
}


def detail_noise_limit(mode: str | None) -> float:
    """Return the validated high-frequency noise budget for one precision."""
    return _DETAIL_NOISE_LIMITS.get(str(mode or "").casefold(), INT8_MAX_DETAIL_NOISE_RATIO)


PrecisionClassification = Literal[
    "Recommended",
    "Model-specific",
    "Experimental",
    "Compatibility",
    "Unavailable",
]

_FINGERPRINT_FIELDS = (
    "vendor",
    "arch_token",
    "device_name",
    "torch_version",
    "torch_cuda",
    "torch_hip",
    "backend",
    "accelerator",
    "accelerator_version",
)
_ACCELERATOR_NAMES = {
    "tensorrt_native": "tensorrt",
    "migraphx_rocm": "migraphx",
}


@dataclass(frozen=True)
class PrecisionValidation:
    """One measured precision decision suitable for UI and runtime gating."""

    available: bool
    reason: str
    classification: PrecisionClassification = "Unavailable"
    accuracy_percent: float | None = None


def _profile_path() -> Path:
    override = os.environ.get("D2S_PRECISION_VALIDATION_FILE", "").strip()
    return Path(override) if override else DEFAULT_PROFILE_PATH


@lru_cache(maxsize=1)
def _load_profile(path_text: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    try:
        payload = json.loads(Path(path_text).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _profile_data() -> dict[str, Any]:
    path = _profile_path()
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return {}
    return _load_profile(str(path), mtime_ns)


def _entry(profile: GpuComputeProfile, model_name: str | None) -> dict[str, Any]:
    if not model_name:
        return {}
    data = _profile_data()
    platforms = data.get("platforms")
    if not isinstance(platforms, dict):
        return {}
    vendor = platforms.get(profile.vendor)
    if not isinstance(vendor, dict):
        return {}
    architecture = vendor.get(profile.arch_token) or vendor.get(profile.architecture)
    if not isinstance(architecture, dict):
        return {}
    models = architecture.get("models")
    if not isinstance(models, dict):
        return {}
    entry = models.get(model_name)
    return entry if isinstance(entry, dict) else {}


@lru_cache(maxsize=4)
def _runtime_accelerator_version(backend: str) -> str:
    try:
        if backend == "tensorrt_native":
            import tensorrt as trt  # type: ignore[import-not-found]

            return str(getattr(trt, "__version__", "unknown"))
        if backend == "migraphx_rocm":
            import migraphx as mx  # type: ignore[import-not-found]

            return str(getattr(mx, "__version__", "unknown"))
    except Exception as exc:  # noqa: BLE001 - optional accelerator package
        return f"unavailable:{type(exc).__name__}"
    return "not-required"


def _runtime_fingerprint(profile: GpuComputeProfile, backend: str | None) -> dict[str, Any]:
    import torch

    backend_name = str(backend or "")
    return {
        "vendor": profile.vendor,
        "arch_token": profile.arch_token,
        "device_name": profile.device_name,
        "torch_version": str(torch.__version__),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "backend": backend_name or None,
        "accelerator": _ACCELERATOR_NAMES.get(backend_name),
        "accelerator_version": _runtime_accelerator_version(backend_name),
    }


def _fingerprint_problem(
    recorded: Any,
    actual: dict[str, Any],
) -> str | None:
    if not isinstance(recorded, dict):
        return "no production fingerprint is recorded"
    missing = [field for field in _FINGERPRINT_FIELDS if field not in recorded]
    if missing:
        return "production fingerprint is missing " + ", ".join(missing)
    for field in _FINGERPRINT_FIELDS:
        expected = recorded.get(field)
        observed = actual.get(field)
        if str(expected) != str(observed):
            return (
                f"production fingerprint mismatch for {field}: "
                f"measured {expected!r}, runtime {observed!r}"
            )
    implementation_sha256 = str(recorded.get("implementation_sha256") or "")
    if len(implementation_sha256) != 64:
        return "production fingerprint has no valid implementation SHA-256"
    return None


def _artifact_problem(candidate: dict[str, Any]) -> str | None:
    artifact_path = str(candidate.get("artifact_path") or "").strip()
    artifact_size = candidate.get("artifact_size_bytes")
    if artifact_path:
        return None
    if isinstance(artifact_size, (int, float)) and float(artifact_size) > 0.0:
        return None
    return "no generated artifact identity (path or size) is recorded"


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _classification(mode: PrecisionMode) -> PrecisionClassification:
    return {
        "fp8": "Recommended",
        "int8": "Model-specific",
        "nvfp4": "Experimental",
        "int4": "Experimental",
    }.get(mode, "Experimental")


def precision_validation(
    profile: GpuComputeProfile,
    *,
    model_name: str | None,
    mode: PrecisionMode,
    backend: str | None = None,
    long_edge: int | None = None,
) -> PrecisionValidation | None:
    """Return a strict measured gate, or ``None`` when the mode is unmeasured.

    A recorded but incomplete or stale entry returns ``available=False``. This
    distinction is intentional: old benchmark files never become implicit
    production approval merely because they contain a precision key.
    """

    entry = _entry(profile, model_name)
    if not entry:
        return None
    candidate = entry.get(mode)
    if not isinstance(candidate, dict):
        return None
    if mode in {"fp32", "fp16"}:
        status = str(candidate.get("status") or "")
        if status and status != "ok":
            return PrecisionValidation(False, f"{mode.upper()} baseline status is {status}.")
        return None

    failures: list[str] = []
    hard_failures: list[str] = []
    if _profile_data().get("schema_version") != PRODUCTION_PROFILE_SCHEMA_VERSION:
        hard_failures.append(
            "validation profile is not production schema "
            f"v{PRODUCTION_PROFILE_SCHEMA_VERSION}"
        )
    recorded_long_edge = entry.get("long_edge")
    if long_edge is None:
        hard_failures.append("runtime depth resolution was not supplied")
    elif _number(recorded_long_edge) is None or int(float(recorded_long_edge)) != int(long_edge):
        hard_failures.append(
            f"depth resolution mismatch: measured {recorded_long_edge!r}, runtime {int(long_edge)}"
        )
    fingerprint_error = _fingerprint_problem(
        entry.get("fingerprint"),
        _runtime_fingerprint(profile, backend),
    )
    if fingerprint_error:
        hard_failures.append(fingerprint_error)
    artifact_error = _artifact_problem(candidate)
    if artifact_error:
        hard_failures.append(artifact_error)

    status = str(candidate.get("status") or "")
    if status != "ok":
        hard_failures.append(f"validation status is {status or 'unknown'}")
    if not bool(candidate.get("quality_pass")):
        hard_failures.append("the calibrated depth noise gate did not pass")
    nonfinite_count = candidate.get("nonfinite_count")
    zero_count = candidate.get("zero_count")
    if not bool(candidate.get("finite")) or (
        isinstance(nonfinite_count, int) and nonfinite_count > 0
    ):
        hard_failures.append("the result emitted NaN or Inf")
    if not bool(candidate.get("zero_free")) or (
        isinstance(zero_count, int) and zero_count > 0
    ):
        hard_failures.append("the result emitted zero-valued depth samples")
    if not bool(candidate.get("precision_label_pass")):
        hard_failures.append("the provider did not prove the requested precision was executed")
    if not bool(candidate.get("gpu_only")):
        hard_failures.append("GPU-only inference was not proven")

    failures.extend(hard_failures)

    spearman = _number(candidate.get("spearman"))
    normalized_mae = _number(candidate.get("normalized_mae"))
    boundary_f1 = _number(candidate.get("boundary_f1"))
    if spearman is None or spearman < MIN_SPEARMAN:
        failures.append(f"Spearman {spearman!r} is below {MIN_SPEARMAN:.2f}")
    if normalized_mae is None or normalized_mae > MAX_NORMALIZED_MAE:
        failures.append(
            f"normalized MAE {normalized_mae!r} exceeds {MAX_NORMALIZED_MAE:.3f}"
        )
    if boundary_f1 is None or boundary_f1 < MIN_BOUNDARY_F1:
        failures.append(f"boundary F1 {boundary_f1!r} is below {MIN_BOUNDARY_F1:.2f}")

    noise_limit = detail_noise_limit(mode)
    detail_noise_ratio = _number(candidate.get("detail_noise_ratio"))
    if detail_noise_ratio is None:
        failures.append("detail noise ratio is missing")
    elif detail_noise_ratio > noise_limit:
        failures.append(
            f"detail noise ratio {detail_noise_ratio!r} exceeds {noise_limit:.2f}"
        )

    baseline = entry.get("fp16")
    if not isinstance(baseline, dict):
        failures.append("the FP16 baseline measurement is missing")
        baseline = {}
    baseline_fps = _number(baseline.get("fps"))
    candidate_fps = _number(candidate.get("fps"))
    if baseline_fps is None or candidate_fps is None:
        failures.append("FPS is missing from the candidate or FP16 baseline")
        fps_ratio = None
    else:
        fps_ratio = candidate_fps / baseline_fps if baseline_fps > 0.0 else None
        if fps_ratio is None or fps_ratio < MIN_FPS_RATIO:
            failures.append(
                f"FPS ratio {fps_ratio!r} is below {MIN_FPS_RATIO:.2f}x "
                f"({candidate_fps:.2f} vs FP16 {baseline_fps:.2f})"
            )

    baseline_p95 = _number(baseline.get("p95_ms"))
    candidate_p95 = _number(candidate.get("p95_ms"))
    if baseline_p95 is None or candidate_p95 is None or baseline_p95 <= 0.0:
        failures.append("P95 latency is missing from the candidate or FP16 baseline")
        p95_ratio = None
    else:
        p95_ratio = candidate_p95 / baseline_p95
        if p95_ratio > MAX_P95_RATIO:
            failures.append(
                f"P95 latency ratio {p95_ratio:.3f}x exceeds {MAX_P95_RATIO:.2f}x"
            )

    if failures:
        reason = f"{mode.upper()} production gate failed: " + "; ".join(failures) + "."
        accuracy_percent = (
            max(0.0, min(100.0, (1.0 - normalized_mae) * 100.0))
            if normalized_mae is not None
            else None
        )
        return PrecisionValidation(False, reason, "Unavailable", accuracy_percent)

    assert fps_ratio is not None
    assert p95_ratio is not None
    assert spearman is not None
    assert normalized_mae is not None
    assert boundary_f1 is not None
    assert detail_noise_ratio is not None
    classification = _classification(mode)
    return PrecisionValidation(
        True,
        (
            f"{mode.upper()} {classification.lower()} pass: {fps_ratio:.2f}x FP16 FPS, "
            f"P95 {p95_ratio:.2f}x, Spearman {spearman:.4f}, "
            f"NMAE {normalized_mae:.4f}, boundary F1 {boundary_f1:.4f}, "
            f"noise {detail_noise_ratio:.4f}."
        ),
        classification,
        max(0.0, min(100.0, (1.0 - normalized_mae) * 100.0)),
    )
