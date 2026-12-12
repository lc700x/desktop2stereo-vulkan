"""Runtime precision validation from measured GPU model profiles.

The benchmark is authoritative for speed. A quantized mode stays visible only
when it completed on the GPU, remained finite and zero-free, passed the depth
quality gate, and measured faster than the model's FP16 baseline.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .precision import PrecisionMode

if TYPE_CHECKING:
    from .gpu_capabilities import GpuComputeProfile

DEFAULT_PROFILE_PATH = Path(__file__).with_name("gpu_precision_validation.json")


@dataclass(frozen=True)
class PrecisionValidation:
    available: bool
    reason: str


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


def precision_validation(
    profile: GpuComputeProfile,
    *,
    model_name: str | None,
    mode: PrecisionMode,
) -> PrecisionValidation | None:
    """Return a measured speed/quality gate, or ``None`` when unmeasured."""

    entry = _entry(profile, model_name)
    if not entry:
        return None
    baseline = entry.get("fp16")
    candidate = entry.get(mode)
    if not isinstance(candidate, dict):
        return None
    if mode in {"fp32", "fp16"}:
        status = str(candidate.get("status") or "")
        if status and status != "ok":
            return PrecisionValidation(False, f"{mode.upper()} baseline status is {status}.")
        return None

    status = str(candidate.get("status") or "")
    if status != "ok":
        return PrecisionValidation(False, f"{mode.upper()} validation status is {status or 'unknown'}.")
    if not bool(candidate.get("quality_pass")):
        return PrecisionValidation(False, f"{mode.upper()} failed the depth quality gate.")
    if not bool(candidate.get("finite")):
        return PrecisionValidation(False, f"{mode.upper()} emitted NaN or Inf.")
    if not bool(candidate.get("zero_free")):
        return PrecisionValidation(False, f"{mode.upper()} emitted zero-valued depth samples.")
    candidate_fps = candidate.get("fps")
    baseline_fps = baseline.get("fps") if isinstance(baseline, dict) else None
    if not isinstance(candidate_fps, (int, float)) or not isinstance(baseline_fps, (int, float)):
        return None
    if float(candidate_fps) <= float(baseline_fps):
        return PrecisionValidation(
            False,
            f"{mode.upper()} measured {float(candidate_fps):.2f} FPS, not faster than "
            f"FP16 {float(baseline_fps):.2f} FPS.",
        )
    return PrecisionValidation(True, f"{mode.upper()} is faster than FP16 on this GPU/model.")
