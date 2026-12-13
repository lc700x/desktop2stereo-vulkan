"""INT8 validation metrics and acceptance helpers."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .precision_validation import (
    MAX_NORMALIZED_MAE,
    MIN_BOUNDARY_F1,
    MIN_FPS_RATIO,
    MIN_SPEARMAN,
)

INT8_MIN_SPEARMAN = MIN_SPEARMAN
INT8_MAX_NORMALIZED_MAE = MAX_NORMALIZED_MAE
INT8_MAX_DETAIL_NOISE_RATIO = 0.35
FP8_MAX_DETAIL_NOISE_RATIO = 0.25
_DETAIL_NOISE_LIMITS = {
    "fp8": FP8_MAX_DETAIL_NOISE_RATIO,
    "int8": INT8_MAX_DETAIL_NOISE_RATIO,
    "nvfp4": INT8_MAX_DETAIL_NOISE_RATIO,
    "mxfp4": INT8_MAX_DETAIL_NOISE_RATIO,
    "int4": INT8_MAX_DETAIL_NOISE_RATIO,
}


def detail_noise_limit(precision: str | None) -> float:
    """Return the validated high-frequency noise budget for one precision."""

    return _DETAIL_NOISE_LIMITS.get(str(precision or "").casefold(), INT8_MAX_DETAIL_NOISE_RATIO)


@dataclass(frozen=True)
class DepthImageStats:
    finite: bool
    nonfinite_count: int
    zero_count: int
    min_value: float | None
    max_value: float | None
    mean_value: float | None


@dataclass(frozen=True)
class DepthQualityComparison:
    spearman: float
    normalized_mae: float
    normalized_rmse: float
    max_abs: float
    detail_noise_ratio: float
    detail_noise_limit: float
    boundary_f1: float
    quality_pass: bool
    production_quality_pass: bool


def depth_image_stats(depth: torch.Tensor) -> DepthImageStats:
    if not isinstance(depth, torch.Tensor) or depth.numel() == 0:
        return DepthImageStats(False, 0, 0, None, None, None)
    values = depth.detach().float()
    finite = torch.isfinite(values)
    finite_values = values[finite]
    nonfinite_count = int((~finite).sum().item())
    zero_count = int((values == 0).sum().item())
    if finite_values.numel() == 0:
        return DepthImageStats(False, nonfinite_count, zero_count, None, None, None)
    return DepthImageStats(
        finite=nonfinite_count == 0,
        nonfinite_count=nonfinite_count,
        zero_count=zero_count,
        min_value=float(finite_values.min().item()),
        max_value=float(finite_values.max().item()),
        mean_value=float(finite_values.mean().item()),
    )


def _spearman(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    finite = torch.isfinite(reference) & torch.isfinite(candidate)
    a = reference[finite]
    b = candidate[finite]
    if a.numel() < 2:
        return 0.0
    rank_a = torch.argsort(torch.argsort(a)).float()
    rank_b = torch.argsort(torch.argsort(b)).float()
    rank_a -= rank_a.mean()
    rank_b -= rank_b.mean()
    denom = rank_a.norm() * rank_b.norm()
    return float((rank_a * rank_b).sum() / denom.clamp_min(1e-8))


def _boundary_f1(reference: torch.Tensor, candidate: torch.Tensor, threshold: float = 0.10) -> float:
    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = F.interpolate(
            candidate,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    reference = (reference - reference.amin()) / (reference.amax() - reference.amin()).clamp_min(1e-8)
    candidate = (candidate - candidate.amin()) / (candidate.amax() - candidate.amin()).clamp_min(1e-8)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=reference.device,
    )
    kernel = torch.stack((sobel_x, sobel_x.T)).unsqueeze(1)

    def edge(value: torch.Tensor) -> torch.Tensor:
        while value.ndim > 2:
            value = value.squeeze(0)
        value = value.unsqueeze(0).unsqueeze(0)
        gx, gy = F.conv2d(value, kernel, padding=1).unbind(1)
        return (gx.square() + gy.square()).sqrt().squeeze(1) > threshold

    reference_edge = edge(reference)
    candidate_edge = edge(candidate)
    reference_count = int(reference_edge.sum().item())
    candidate_count = int(candidate_edge.sum().item())
    if reference_count == 0 and candidate_count == 0:
        return 1.0
    if reference_count == 0 or candidate_count == 0:
        return 0.0
    true_positive = int((reference_edge & candidate_edge).sum().item())
    precision = true_positive / candidate_count
    recall = true_positive / reference_count
    denominator = precision + recall
    return 0.0 if denominator <= 0.0 else float(2.0 * precision * recall / denominator)


def _detail_noise_ratio(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Measure high-frequency depth-map noise against the FP16 reference."""

    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = F.interpolate(
            candidate,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    while reference.ndim < 4:
        reference = reference.unsqueeze(0)
    while candidate.ndim < 4:
        candidate = candidate.unsqueeze(0)
    finite = torch.isfinite(reference) & torch.isfinite(candidate)
    if not finite.any():
        return math.inf
    reference = torch.where(finite, reference, torch.zeros_like(reference))
    candidate = torch.where(finite, candidate, torch.zeros_like(candidate))
    reference_hf = reference - F.avg_pool2d(reference, 5, stride=1, padding=2)
    candidate_hf = candidate - F.avg_pool2d(candidate, 5, stride=1, padding=2)
    residual = (candidate_hf - reference_hf)[finite]
    reference_energy = reference_hf[finite]
    if residual.numel() == 0:
        return math.inf
    denominator = float(reference_energy.square().mean().sqrt().item())
    return float(residual.square().mean().sqrt().item() / max(denominator, 1e-8))


def compare_depth_maps(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    max_detail_noise_ratio: float = INT8_MAX_DETAIL_NOISE_RATIO,
) -> DepthQualityComparison:
    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = F.interpolate(
            candidate,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    diff = (reference - candidate).abs()
    finite = torch.isfinite(diff)
    valid_diff = diff[finite]
    reference_values = reference[torch.isfinite(reference)]
    if reference_values.numel():
        scale = float(reference_values.quantile(0.95) - reference_values.quantile(0.05))
    else:
        scale = 0.0
    scale = max(scale, 1e-8)
    mae = float(valid_diff.mean().item()) if valid_diff.numel() else math.inf
    rmse = float(valid_diff.square().mean().sqrt().item()) if valid_diff.numel() else math.inf
    max_abs = float(valid_diff.max().item()) if valid_diff.numel() else math.inf
    spearman = _spearman(reference, candidate)
    detail_noise_ratio = _detail_noise_ratio(reference, candidate)
    boundary_f1 = _boundary_f1(reference, candidate)
    normalized_mae = mae / scale
    normalized_rmse = rmse / scale
    noise_pass = bool(
        math.isfinite(detail_noise_ratio)
        and detail_noise_ratio <= float(max_detail_noise_ratio)
    )
    production_quality_pass = bool(
        noise_pass
        and math.isfinite(spearman)
        and spearman >= MIN_SPEARMAN
        and math.isfinite(normalized_mae)
        and normalized_mae <= MAX_NORMALIZED_MAE
        and math.isfinite(boundary_f1)
        and boundary_f1 >= MIN_BOUNDARY_F1
    )
    return DepthQualityComparison(
        spearman=spearman,
        normalized_mae=normalized_mae,
        normalized_rmse=normalized_rmse,
        max_abs=max_abs,
        detail_noise_ratio=detail_noise_ratio,
        detail_noise_limit=float(max_detail_noise_ratio),
        boundary_f1=boundary_f1,
        quality_pass=noise_pass,
        production_quality_pass=production_quality_pass,
    )


def save_validation_sidecar(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_validation_sidecar(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def validation_report(
    *,
    stats: DepthImageStats,
    comparison: DepthQualityComparison | None,
    fp32_fps: float | None,
    quantized_fps: float | None = None,
    int8_fps: float | None = None,
) -> dict[str, Any]:
    target_fps = quantized_fps if quantized_fps is not None else int8_fps
    fps_ratio = None
    if fp32_fps is not None and target_fps is not None and fp32_fps > 0.0:
        fps_ratio = target_fps / fp32_fps
    performance_pass = bool(fps_ratio is not None and fps_ratio >= MIN_FPS_RATIO)
    validity_pass = stats.finite and stats.zero_count == 0 and stats.nonfinite_count == 0
    quality_pass = comparison is None or comparison.production_quality_pass
    accepted = bool(validity_pass and quality_pass and performance_pass)
    return {
        "stats": asdict(stats),
        "comparison": asdict(comparison) if comparison is not None else None,
        "fp32_fps": fp32_fps,
        "quantized_fps": target_fps,
        "int8_fps": target_fps,
        "fps_ratio": fps_ratio,
        "validity_pass": validity_pass,
        "quality_pass": quality_pass,
        "performance_pass": performance_pass,
        "accepted": accepted,
    }
