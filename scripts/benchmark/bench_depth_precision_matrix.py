#!/usr/bin/env python3
"""Benchmark the GPU precision matrix for all registered depth models.

The benchmark is deliberately fail-closed:

* depth inference must stay on a GPU;
* an accelerated run must report the precision that was requested;
* NaN, Inf, and zero-valued depth samples are rejected;
* unsupported or unavailable paths are recorded instead of silently falling
  back to CPU or FP16.

The script is resumable per platform.  It writes sanitized JSON/CSV state,
depth-map/contact-sheet evidence, and a Markdown report under
``docs/evidence/20261211-gpu-precision-matrix/`` by default.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = ROOT / "src" / "desktop2stereo"
sys.path.insert(0, str(APP_ROOT))

DEFAULT_OUT_DIR = ROOT / "docs" / "evidence" / "20261211-gpu-precision-matrix"
DEFAULT_CACHE_DIR = ROOT / "outputs" / "gpu-precision-matrix-cache"
LEGACY_CACHE_DIR = ROOT / "outputs" / "depth-int8-cache"
DEFAULT_SAMPLES = ("desktop.png", "4K.jpg", "house.jpg")
BACKENDS = {"nvidia": "tensorrt_native", "amd": "migraphx_rocm"}
TEMPORAL_FAMILIES = {"video-depth-anything", "metric-video-depth-anything", "flashdepth"}
PRECISION_ORDER = ("fp32", "fp16", "int8", "fp8", "nvfp4", "int4")
QUANTIZED = frozenset(("int8", "fp8", "nvfp4", "int4"))
MIN_SPEARMAN = 0.98
MAX_NORMALIZED_MAE = 0.05
MIN_BOUNDARY_F1 = 0.85
MIN_FPS_RATIO = 1.10
MAX_P95_RATIO = 1.05
ACCEPTANCE_MODEL_RESOLUTIONS = {
    "DepthPro2-L": 512,
    "Distill-Any-Depth-Large": 512,
    "FlashDepth-L": 512,
    "DA3MONO-LARGE": 504,
    "DA3-LARGE": 504,
}
IMPLEMENTATION_FILES = (
    "scripts/benchmark/bench_depth_precision_matrix.py",
    "src/desktop2stereo/stereo_runtime/depth_provider.py",
    "src/desktop2stereo/stereo_runtime/depth_quantization.py",
    "src/desktop2stereo/stereo_runtime/gpu_capabilities.py",
    "src/desktop2stereo/stereo_runtime/migraphx_lowbit_quantization.py",
    "src/desktop2stereo/stereo_runtime/migraphx_quantization.py",
    "src/desktop2stereo/stereo_runtime/model_capabilities.py",
    "src/desktop2stereo/stereo_runtime/onnx_export.py",
    "src/desktop2stereo/stereo_runtime/onnx_fp4_quantization.py",
    "src/desktop2stereo/stereo_runtime/onnx_fp8_quantization.py",
    "src/desktop2stereo/stereo_runtime/precision.py",
    "src/desktop2stereo/stereo_runtime/providers/amd/migraphx.py",
    "src/desktop2stereo/stereo_runtime/providers/nvidia/tensorrt_native.py",
)


def _implementation_fingerprint() -> str:
    """Identify the benchmark/runtime implementation behind each result."""

    digest = hashlib.sha256()
    for relative_path in IMPLEMENTATION_FILES:
        path = ROOT / relative_path
        digest.update(relative_path.encode("utf-8"))
        try:
            digest.update(path.read_bytes())
        except FileNotFoundError:
            digest.update(b"<missing>")
    return digest.hexdigest()


def _is_acceptance_focus_model(model_name: str) -> bool:
    """Return whether a model belongs to the Base/Large or DA3 acceptance set."""

    folded = model_name.casefold()
    tokens = {token for token in re.split(r"[^a-z0-9]+", folded) if token}
    return (
        folded.startswith("da3")
        or "video-depth" in folded
        or "metric" in folded
        or bool(tokens & {"base", "large", "b", "l"})
    )


def _cleanup_model_artifacts(paths: Any, cache_dir: Path) -> None:
    """Remove generated model artifacts only when they live in the benchmark cache."""

    if paths is None:
        return
    model_dir = getattr(paths, "model_dir", None)
    if model_dir is None:
        return
    target = Path(model_dir).resolve()
    root = Path(cache_dir).resolve()
    if target == root or root not in target.parents:
        return
    shutil.rmtree(target, ignore_errors=True)


def _accelerated_mode_passes(row: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """A production accelerated mode must be valid, accurate, GPU-only, and faster."""

    baseline_fps = baseline.get("fps")
    candidate_fps = row.get("fps")
    baseline_p95 = baseline.get("p95_ms")
    candidate_p95 = row.get("p95_ms")
    spearman = row.get("spearman")
    normalized_mae = row.get("normalized_mae")
    boundary_f1 = row.get("boundary_f1")
    fps_ratio = (
        float(candidate_fps) / float(baseline_fps)
        if isinstance(baseline_fps, (int, float))
        and isinstance(candidate_fps, (int, float))
        and float(baseline_fps) > 0.0
        else None
    )
    p95_ratio = (
        float(candidate_p95) / float(baseline_p95)
        if isinstance(baseline_p95, (int, float))
        and isinstance(candidate_p95, (int, float))
        and float(baseline_p95) > 0.0
        else None
    )
    return bool(
        row.get("status") == "ok"
        and row.get("quality_pass") is True
        and row.get("finite") is True
        and (row.get("nonfinite_count") or 0) == 0
        and (row.get("zero_count") or 0) == 0
        and row.get("precision_label_pass") is True
        and row.get("gpu_only") is True
        and isinstance(spearman, (int, float))
        and float(spearman) >= MIN_SPEARMAN
        and isinstance(normalized_mae, (int, float))
        and float(normalized_mae) <= MAX_NORMALIZED_MAE
        and isinstance(boundary_f1, (int, float))
        and float(boundary_f1) >= MIN_BOUNDARY_F1
        and fps_ratio is not None
        and fps_ratio >= MIN_FPS_RATIO
        and p95_ratio is not None
        and p95_ratio <= MAX_P95_RATIO
    )


def _mode_acceptance_label(row: dict[str, Any] | None, baseline: dict[str, Any]) -> str:
    if not row:
        return "n/a"
    status = str(row.get("status") or "missing")
    if status == "unsupported":
        return "unsupported"
    if status != "ok":
        return status
    baseline_fps = baseline.get("fps")
    candidate_fps = row.get("fps")
    if (
        isinstance(baseline_fps, (int, float))
        and isinstance(candidate_fps, (int, float))
        and candidate_fps <= baseline_fps
    ):
        return "slower"
    if (
        isinstance(baseline_fps, (int, float))
        and isinstance(candidate_fps, (int, float))
        and candidate_fps < baseline_fps * MIN_FPS_RATIO
    ):
        return "below-production-gain"
    return "ok" if _accelerated_mode_passes(row, baseline) else "rejected"


def _acceptance_focus_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a compact pass/fail ledger for Base/Large and DA3 model variants."""

    accepted: list[dict[str, Any]] = []
    for platform in sorted({row["platform"] for row in rows}):
        models = sorted(
            {
                row["model"]
                for row in rows
                if row["platform"] == platform and _is_acceptance_focus_model(str(row["model"]))
            }
        )
        for model in models:
            model_rows = {
                row["precision"]: row
                for row in rows
                if row["platform"] == platform and row["model"] == model
            }
            fp16 = model_rows.get("fp16") or {}
            accelerated = [
                row
                for precision, row in model_rows.items()
                if precision in QUANTIZED and row.get("status") != "unsupported"
            ]
            exposed_rows = [row for row in model_rows.values() if row.get("precision") is not None]
            supported_ok = bool(fp16) and fp16.get("status") == "ok" and bool(accelerated)
            all_exposed_ok = supported_ok and all(
                _accelerated_mode_passes(row, fp16)
                for row in exposed_rows
                if row.get("precision") in QUANTIZED and row.get("status") != "unsupported"
            )
            accepted.append(
                {
                    "platform": platform,
                    "model": model,
                    "fp16": fp16.get("status"),
                    "int8": _mode_acceptance_label(model_rows.get("int8"), fp16),
                    "fp8": _mode_acceptance_label(model_rows.get("fp8"), fp16),
                    "nvfp4": _mode_acceptance_label(model_rows.get("nvfp4"), fp16),
                    "int4": _mode_acceptance_label(model_rows.get("int4"), fp16),
                    "accelerated_passed": all_exposed_ok,
                }
            )
    return accepted


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _sanitize_text(value: Any) -> str:
    text = str(value)
    for prefix in (str(ROOT), str(LEGACY_CACHE_DIR), str(Path.home())):
        text = text.replace(prefix, "<local>")
    text = re.sub(r"(?i)(?:[A-Z]:[\\/]|/)[^\s\"']+", "<local-path>", text)
    return text


def _sanitize_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_payload(item) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value)
    return value


def long_edge_for_model(model_name: str, default_resolution: int | None = None) -> int:
    """Return the measured acceptance resolution for a model.

    The acceptance matrix intentionally uses a small explicit map instead of
    silently changing every registry default.  Models not in the map retain
    their registry resolution so older benchmark invocations stay compatible.
    """

    if model_name in ACCEPTANCE_MODEL_RESOLUTIONS:
        return int(ACCEPTANCE_MODEL_RESOLUTIONS[model_name])
    return int(default_resolution or 518)


def requested_size(long_edge: int) -> tuple[int, int]:
    width = max(1, int(long_edge))
    height = max(1, round(width * 294.0 / 518.0))
    return height, width


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return float(ordered[index])


def merge_timing_summaries(summaries: list[dict[str, Any]]) -> dict[str, float | int]:
    """Merge repeat summaries conservatively for the production gate.

    Raw samples are intentionally not retained in the published report.  The
    repeat merge therefore uses the lowest throughput and the worst latency
    percentiles, which prevents a lucky repeat from making a mode pass.
    """

    valid = [summary for summary in summaries if isinstance(summary, dict) and summary]
    if not valid:
        return summarize_ms([])
    counts = sum(int(summary.get("count") or 0) for summary in valid)
    return {
        "count": counts,
        "mean_ms": max(float(summary.get("mean_ms") or 0.0) for summary in valid),
        "median_ms": max(float(summary.get("median_ms") or 0.0) for summary in valid),
        "p90_ms": max(float(summary.get("p90_ms") or 0.0) for summary in valid),
        "p95_ms": max(float(summary.get("p95_ms") or 0.0) for summary in valid),
        "p99_ms": max(float(summary.get("p99_ms") or 0.0) for summary in valid),
        "min_ms": min(float(summary.get("min_ms") or 0.0) for summary in valid),
        "max_ms": max(float(summary.get("max_ms") or 0.0) for summary in valid),
        "fps": min(float(summary.get("fps") or 0.0) for summary in valid),
    }


def summarize_ms(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "fps": 0.0,
        }
    mean = float(statistics.mean(values))
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": float(statistics.median(values)),
        "p90_ms": percentile(values, 0.90),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
        "fps": float(1000.0 / mean) if mean > 0.0 else 0.0,
    }


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


_VRAM_BASELINE_BYTES: int | None = None


def _reset_peak_vram() -> None:
    global _VRAM_BASELINE_BYTES
    import torch

    _VRAM_BASELINE_BYTES = None
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        _VRAM_BASELINE_BYTES = int(total_bytes - free_bytes)
        torch.cuda.reset_peak_memory_stats()
    except RuntimeError:
        pass


def _peak_vram_mb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        torch.cuda.synchronize()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        device_used = int(total_bytes - free_bytes)
        resident_delta = max(0, device_used - (_VRAM_BASELINE_BYTES or 0))
        allocator_peak = int(torch.cuda.max_memory_allocated())
        return float(max(resident_delta, allocator_peak) / (1024.0 * 1024.0))
    except RuntimeError:
        return None


def environment_report(platform: str) -> dict[str, Any]:
    import torch

    report: dict[str, Any] = {
        "platform": platform,
        "python": Path(sys.executable).name,
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        try:
            capability = list(torch.cuda.get_device_capability(0))
        except Exception:  # noqa: BLE001 - ROCm may not expose CUDA capability metadata
            capability = None
        report.update(
            {
                "gpu": str(props.name),
                "gpu_memory_mb": float(getattr(props, "total_memory", 0) / (1024.0 * 1024.0)),
                "gpu_capability": capability,
            }
        )
        if torch.version.hip:
            report["gcn_arch"] = str(getattr(props, "gcnArchName", "") or "")
        elif capability is not None:
            report["gcn_arch"] = f"sm_{capability[0]}{capability[1]}"
    if platform == "nvidia":
        try:
            import tensorrt as trt

            report["tensorrt"] = trt.__version__
        except Exception as exc:  # noqa: BLE001 - optional runtime probe
            report["tensorrt"] = f"unavailable: {type(exc).__name__}: {exc}"
    else:
        try:
            import migraphx as mx

            report["migraphx"] = getattr(mx, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001 - optional runtime probe
            report["migraphx"] = f"unavailable: {type(exc).__name__}: {exc}"
    return report


def _read_rgb(path: Path, long_edge: int, temporal_frame: int = 0):
    import torch
    from PIL import Image

    image = Image.open(path).convert("RGB")
    height, width = requested_size(long_edge)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    rgb = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    rgb = rgb.view(height, width, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    if temporal_frame:
        # Deterministic, content-preserving motion avoids relying on a video file
        # while exercising temporal history for video-capable families.
        dx = ((temporal_frame * 3) % 7) - 3
        dy = ((temporal_frame * 2) % 5) - 2
        rgb = torch.roll(rgb, shifts=(dy, dx), dims=(-2, -1))
    if torch.cuda.is_available():
        rgb = rgb.cuda()
    return rgb.contiguous()


def _sample_inputs(samples_dir: Path, long_edge: int, temporal: bool, frames: int):
    paths = [samples_dir / name for name in DEFAULT_SAMPLES if (samples_dir / name).is_file()]
    if not paths:
        paths = sorted(
            path for path in samples_dir.iterdir() if path.suffix.casefold() in {".png", ".jpg", ".jpeg"}
        )[:3]
    if not paths:
        raise FileNotFoundError(f"no RGB samples found in {samples_dir}")
    return paths[:3], frames if temporal else 1


def _artifact_root_candidates(args: argparse.Namespace, platform: str) -> list[Path]:
    return [
        Path(args.cache_dir) / platform,
        Path(args.cache_dir),
        LEGACY_CACHE_DIR / platform,
        LEGACY_CACHE_DIR,
        ROOT / "models",
    ]


def _artifact_paths(spec: Any, root: Path, long_edge: int):
    from stereo_runtime.model_artifacts import artifact_paths_for_model

    height, width = requested_size(long_edge)
    return artifact_paths_for_model(
        spec.name,
        cache_dir=root,
        export_height=height,
        export_width=width,
    )


def _find_artifacts(spec: Any, args: argparse.Namespace, platform: str, long_edge: int):
    for root in _artifact_root_candidates(args, platform):
        try:
            paths = _artifact_paths(spec, root, long_edge)
        except Exception:  # noqa: BLE001, S112 - optional artifact roots
            continue
        candidates = (
            paths.onnx_fp16_path,
            paths.onnx_fp32_path,
            paths.trt_fp16_path,
            paths.trt_fp8_path,
            paths.trt_int8_path,
            paths.trt_nvfp4_path,
            paths.trt_mxfp4_path,
            paths.trt_int4_path,
            paths.migraphx_fp16_path,
            paths.migraphx_fp8_path,
            paths.migraphx_int8_path,
            paths.migraphx_mxfp4_path,
            paths.migraphx_int4_path,
        )
        if any(path.is_file() for path in candidates):
            return root, paths
    return None, None


def _ensure_artifacts(spec: Any, args: argparse.Namespace, platform: str, long_edge: int):
    root, paths = _find_artifacts(spec, args, platform, long_edge)
    if root is not None:
        requested_modes = {item.strip() for item in args.precisions.split(",") if item.strip()}
        if platform == "amd" and requested_modes & QUANTIZED and not paths.onnx_fp32_path.is_file():
            from stereo_runtime.model_artifacts import prepare_model_artifacts

            height, width = requested_size(long_edge)
            try:
                prepared = prepare_model_artifacts(
                    spec.name,
                    cache_dir=root,
                    model_dir=paths.model_dir,
                    export_height=height,
                    export_width=width,
                    onnx_dtype="fp32",
                    local_files_only=True,
                    download_if_missing=False,
                    export_onnx_if_missing=True,
                    artifact_backend="onnx",
                )
            except Exception as exc:  # noqa: BLE001 - record a resumable model failure
                return None, None, f"{type(exc).__name__}: {exc}"
            return root, prepared.paths, None
        return root, paths, None
    if not args.download:
        return None, None, "no local ONNX/engine artifact and --download was not requested"
    from stereo_runtime.model_artifacts import prepare_model_artifacts

    height, width = requested_size(long_edge)
    download_root = Path(args.cache_dir) / platform
    try:
        prepared = prepare_model_artifacts(
            spec.name,
            cache_dir=download_root,
            export_height=height,
            export_width=width,
            # Quantized AMD paths require an actual FP32 graph.  Keep one
            # canonical FP32 source so INT8/FP8/INT4 calibration cannot
            # accidentally feed float32 tensors into an FP16 ONNX graph.
            onnx_dtype="fp32",
            local_files_only=False,
            download_if_missing=True,
            export_onnx_if_missing=True,
            artifact_backend="onnx",
        )
    except Exception as exc:  # noqa: BLE001 - record a resumable model failure
        return None, None, f"{type(exc).__name__}: {exc}"
    return download_root, prepared.paths, None


def _provider_for(
    *,
    platform: str,
    spec: Any,
    paths: Any,
    root: Path,
    precision: str,
    long_edge: int,
    samples_dir: Path,
    args: argparse.Namespace,
):
    from stereo_runtime.depth_provider import DepthProviderConfig, create_depth_provider

    fp32 = paths.onnx_fp32_path if paths.onnx_fp32_path.is_file() else paths.onnx_fp16_path
    fp16 = paths.onnx_fp16_path if paths.onnx_fp16_path.is_file() else fp32
    source_onnx = fp32 if precision in QUANTIZED or precision == "fp32" else fp16
    if platform == "nvidia" and precision in QUANTIZED and fp16.is_file():
        from stereo_runtime.migraphx_quantization import onnx_source_is_float32

        try:
            if not onnx_source_is_float32(fp32):
                source_onnx = fp16
        except Exception:  # noqa: BLE001 - optional source inspection must not hide the run
            source_onnx = fp16
    if not source_onnx.is_file():
        raise FileNotFoundError(f"missing ONNX source for {precision}: {source_onnx}")
    if platform == "nvidia":
        engine_path = paths.trt_path_for_precision(precision)
        backend = BACKENDS[platform]
    else:
        engine_path = paths.migraphx_path_for_precision(precision)
        backend = BACKENDS[platform]
    patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
    cfg = DepthProviderConfig(
        backend=backend,
        model_id=spec.model_id,
        model_name=spec.name,
        device="cuda",
        gpu_only=True,
        cache_dir=root,
        onnx_path=source_onnx,
        onnx_dtype="fp32" if source_onnx == fp32 else "fp16",
        precision=precision,
        calibration_dir=samples_dir,
        # Build only a missing graph (or an explicitly invalidated one).
        # Setting build_engine=True unconditionally recreates a valid TensorRT
        # engine on every repeat and makes FPS comparisons meaningless.
        build_engine=not engine_path.is_file(),
        force_rebuild=bool(
            args.force_rebuild
            or (
                precision in QUANTIZED
                and bool(getattr(args, "force_rebuild_quantized", False))
            )
        ),
        local_files_only=not bool(args.download),
        allow_pytorch_fallback=False,
        allow_precision_fallback=False,
        prefer_native_tensorrt=platform == "nvidia",
        prefer_tensorrt=platform == "nvidia",
        depth_resolution=int(long_edge),
        patch_size=patch_size,
        engine_path=engine_path,
    )
    return create_depth_provider(cfg), engine_path


def _iter_depth(provider: Any, frames: list[Any], *, antialias_strength: float = 0.0):
    from stereo_runtime.depth_upsample import model_depth_antialiasing

    for frame in frames:
        with model_depth_antialiasing(antialias_strength):
            result = provider.predict_profile(frame)
        depth = getattr(result, "depth", None)
        if depth is None:
            raise RuntimeError("provider returned no depth tensor")
        if getattr(depth, "device", None) is not None and str(depth.device.type).casefold() == "cpu":
            raise RuntimeError("GPU-only inference rejected a CPU depth result")
        yield result, depth


def _depth_stats(depth: Any) -> dict[str, Any]:
    from stereo_runtime.depth_quantization import depth_image_stats

    return depth_image_stats(depth).__dict__


def _boundary_f1(reference: Any, candidate: Any, threshold: float = 0.10) -> float:
    import torch
    import torch.nn.functional as F

    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = F.interpolate(candidate, size=reference.shape[-2:], mode="bilinear", align_corners=False)
    reference = (reference - reference.amin()) / (reference.amax() - reference.amin()).clamp_min(1e-8)
    candidate = (candidate - candidate.amin()) / (candidate.amax() - candidate.amin()).clamp_min(1e-8)
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=reference.device)
    sobel_y = sobel_x.T
    kernel = torch.stack((sobel_x, sobel_y)).unsqueeze(1)

    def edge(value):
        while value.ndim > 2:
            value = value.squeeze(0)
        value = value.unsqueeze(0).unsqueeze(0)
        gx, gy = F.conv2d(value, kernel, padding=1).unbind(1)
        return (gx.square() + gy.square()).sqrt().squeeze(1) > threshold

    ref_edge = edge(reference)
    cand_edge = edge(candidate)
    true_positive = int((ref_edge & cand_edge).sum().item())
    precision = true_positive / max(1, int(cand_edge.sum().item()))
    recall = true_positive / max(1, int(ref_edge.sum().item()))
    return 0.0 if precision + recall <= 0.0 else float(2.0 * precision * recall / (precision + recall))


def _quality(reference: Any, candidate: Any, precision: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from stereo_runtime.depth_quantization import (
        _detail_noise_ratio,
        _spearman,
        detail_noise_limit,
    )

    noise_limit = detail_noise_limit(precision)
    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = F.interpolate(candidate, size=reference.shape[-2:], mode="bilinear", align_corners=False)
    diff = (reference - candidate).abs()
    finite = torch.isfinite(diff)
    safe_diff = diff[finite]
    if safe_diff.numel() == 0:
        return {
            "spearman": 0.0,
            "normalized_mae": None,
            "normalized_rmse": None,
            "boundary_f1": 0.0,
            "max_abs": None,
            "detail_noise_ratio": math.inf,
            "detail_noise_limit": noise_limit,
            "fidelity_pass": False,
            "quality_pass": False,
        }
    values = reference[torch.isfinite(reference)]
    scale = float(values.quantile(0.95) - values.quantile(0.05)) if values.numel() else 0.0
    scale = max(scale, 1e-8)
    mae = float(safe_diff.mean().item())
    rmse = float(safe_diff.square().mean().sqrt().item())
    spearman = float(_spearman(reference, candidate))
    normalized_mae = mae / scale
    boundary_f1 = _boundary_f1(reference, candidate)
    detail_noise_ratio = float(_detail_noise_ratio(reference, candidate))
    fidelity_pass = bool(
        math.isfinite(spearman)
        and spearman >= MIN_SPEARMAN
        and math.isfinite(normalized_mae)
        and normalized_mae <= MAX_NORMALIZED_MAE
    )
    noise_pass = bool(
        math.isfinite(detail_noise_ratio)
        and detail_noise_ratio <= noise_limit
    )
    boundary_pass = bool(
        math.isfinite(boundary_f1)
        and boundary_f1 >= MIN_BOUNDARY_F1
    )
    production_pass = bool(fidelity_pass and noise_pass and boundary_pass)
    return {
        "spearman": spearman,
        "normalized_mae": normalized_mae,
        "normalized_rmse": rmse / scale,
        "boundary_f1": boundary_f1,
        "max_abs": float(safe_diff.max().item()),
        "detail_noise_ratio": detail_noise_ratio,
        "detail_noise_limit": noise_limit,
        "fidelity_pass": fidelity_pass,
        "noise_pass": noise_pass,
        "boundary_pass": boundary_pass,
        "quality_pass": production_pass,
        "production_quality_pass": production_pass,
    }


def _mode_report(provider: Any, precision: str) -> dict[str, Any]:
    info = getattr(provider, "info", None)
    if info is None:
        return {}
    report = info.to_report() if hasattr(info, "to_report") else {}
    report["requested_precision"] = getattr(info, "requested_precision", None)
    report["executed_precision"] = getattr(info, "executed_precision", None)
    report["fallback_reason"] = getattr(info, "fallback_reason", None)
    report["gpu_only"] = getattr(info, "gpu_only", None)
    report["cpu_fallback_rejected"] = getattr(info, "cpu_fallback_rejected", None)
    return _sanitize_payload(report)


def _check_precision(provider: Any, precision: str, sample_depths: list[Any]) -> tuple[bool, str | None]:
    info = getattr(provider, "info", None)
    if info is None:
        return False, "provider did not expose inference metadata"
    requested = getattr(info, "requested_precision", None)
    executed = getattr(info, "executed_precision", None)
    if requested is not None and str(requested) != precision:
        return False, f"requested precision mismatch: {requested!r} != {precision!r}"
    if executed is not None and str(executed) != precision:
        return False, f"executed precision mismatch: {executed!r} != {precision!r}"
    if getattr(info, "fallback_reason", None):
        return False, f"fallback was reported: {info.fallback_reason}"
    if getattr(info, "cpu_fallback_rejected", False):
        return False, "CPU fallback was rejected"
    for depth in sample_depths:
        if getattr(depth, "device", None) is None or str(depth.device.type).casefold() == "cpu":
            return False, "depth tensor was not on a GPU"
    return True, None


def _run_mode(
    *,
    platform: str,
    spec: Any,
    paths: Any,
    root: Path,
    precision: str,
    long_edge: int,
    samples_dir: Path,
    sample_paths: list[Path],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[Any], Any | None]:
    run: dict[str, Any] = {
        "model": spec.name,
        "family": spec.family,
        "backend": BACKENDS[platform],
        "precision": precision,
        "long_edge": int(long_edge),
        "status": "failed",
        "error": None,
        "sample_count": len(sample_paths),
        "temporal_frames": args.temporal_frames if spec.family in TEMPORAL_FAMILIES else 1,
    }
    provider = None
    _reset_peak_vram()
    try:
        setup_start = time.perf_counter()
        provider, artifact_path = _provider_for(
            platform=platform,
            spec=spec,
            paths=paths,
            root=root,
            precision=precision,
            long_edge=long_edge,
            samples_dir=samples_dir,
            args=args,
        )
        load = getattr(provider, "load", None)
        if callable(load):
            load()
        antialias_strength = max(0.0, float(args.depth_antialias_strength))
        first_frames = [
            _read_rgb(path, long_edge, frame)
            for path in sample_paths
            for frame in range(run["temporal_frames"])
        ]
        first_result, first_depth = next(_iter_depth(provider, first_frames, antialias_strength=antialias_strength))
        _sync()
        run["build_load_ms"] = (time.perf_counter() - setup_start) * 1000.0
        run["artifact_path"] = Path(artifact_path).name if artifact_path else None
        run["artifact_size_bytes"] = (
            int(artifact_path.stat().st_size) if artifact_path is not None and artifact_path.is_file() else None
        )
        del first_result, first_depth, first_frames

        # Accuracy pass: three held-out images, each temporal sequence taking
        # the final frame.  All samples use the same deterministic inputs for
        # every precision.
        depths: list[Any] = []
        for sample_path in sample_paths:
            frames = [
                _read_rgb(sample_path, long_edge, frame)
                for frame in range(run["temporal_frames"])
            ]
            reset = getattr(provider, "reset", None)
            if callable(reset):
                reset()
            last = None
            for result, depth in _iter_depth(provider, frames, antialias_strength=antialias_strength):
                last = (result, depth)
            if last is None:
                raise RuntimeError("temporal sequence produced no frame")
            depths.append(last[1].detach().float())
            del frames, result, depth
        run["depth_shapes"] = [list(depth.shape) for depth in depths]
        run["stats"] = [_depth_stats(depth) for depth in depths]
        run["depth_antialias_strength"] = antialias_strength
        run["display_gamma"] = _display_gamma_for_spec(spec)
        run["quality_gate_pass"] = all(
            stat["finite"] and stat["nonfinite_count"] == 0 and stat["zero_count"] == 0
            for stat in run["stats"]
        )
        precision_ok, precision_error = _check_precision(provider, precision, depths)
        run["precision_label_pass"] = precision_ok
        if precision_error:
            run["error"] = precision_error
            return run, depths, provider

        timings: list[float] = []
        warmup_seconds = float(getattr(args, "warmup_seconds", 0.0) or 0.0)
        duration_seconds = float(getattr(args, "duration_seconds", 0.0) or 0.0)

        def warmup_once() -> None:
            frames = [
                _read_rgb(sample_paths[0], long_edge, frame)
                for frame in range(run["temporal_frames"])
            ]
            try:
                for _result, _depth in _iter_depth(
                    provider, frames, antialias_strength=antialias_strength
                ):
                    _sync()
            finally:
                del frames

        if warmup_seconds > 0.0:
            warmup_deadline = time.perf_counter() + warmup_seconds
            while time.perf_counter() < warmup_deadline:
                warmup_once()
        else:
            for _ in range(max(0, int(args.warmup))):
                warmup_once()

        def measure_once() -> None:
            frames = [
                _read_rgb(sample_paths[0], long_edge, frame)
                for frame in range(run["temporal_frames"])
            ]
            iteration_start = time.perf_counter()
            try:
                for _result, _depth in _iter_depth(
                    provider, frames, antialias_strength=antialias_strength
                ):
                    _sync()
                    timings.append((time.perf_counter() - iteration_start) * 1000.0 / len(frames))
                    iteration_start = time.perf_counter()
            finally:
                del frames

        measured_start = time.perf_counter()
        if duration_seconds > 0.0:
            deadline = measured_start + duration_seconds
            while time.perf_counter() < deadline:
                measure_once()
        else:
            for _ in range(max(1, int(args.iters))):
                measure_once()
        run["timings"] = summarize_ms(timings)
        run["measured_seconds"] = time.perf_counter() - measured_start
        run["measurement_protocol"] = {
            "warmup_seconds": warmup_seconds,
            "warmup_iterations": 0 if warmup_seconds > 0.0 else max(0, int(args.warmup)),
            "duration_seconds": duration_seconds,
            "iteration_budget": 0 if duration_seconds > 0.0 else max(1, int(args.iters)),
            "temporal_frames": run["temporal_frames"],
        }
        run["peak_vram_mb"] = _peak_vram_mb()
        run["vram_measurement"] = "device_used_delta"
        run["provider"] = _mode_report(provider, precision)
        run["status"] = "ok" if run["quality_gate_pass"] and precision_ok else "quality_failed"
        return run, depths, provider
    except Exception as exc:  # noqa: BLE001 - benchmark records failed paths
        run["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        run["peak_vram_mb"] = _peak_vram_mb()
        run["vram_measurement"] = "device_used_delta"
        return run, [], provider


def _merge_mode_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce two steady-state repeats to one conservative production row."""

    if not runs:
        return {"status": "failed", "error": "no repeated measurement was produced"}
    if len(runs) == 1:
        return runs[0]
    merged = dict(runs[0])
    merged["timings"] = merge_timing_summaries(
        [run.get("timings") or {} for run in runs]
    )
    merged["measured_seconds"] = sum(float(run.get("measured_seconds") or 0.0) for run in runs)
    merged["build_load_ms"] = max(float(run.get("build_load_ms") or 0.0) for run in runs)
    merged["peak_vram_mb"] = max(
        (float(run["peak_vram_mb"]) for run in runs if run.get("peak_vram_mb") is not None),
        default=None,
    )
    merged["status"] = "ok" if all(run.get("status") == "ok" for run in runs) else (
        "quality_failed"
        if any(run.get("status") == "quality_failed" for run in runs)
        else "failed"
    )
    merged["quality_gate_pass"] = all(bool(run.get("quality_gate_pass")) for run in runs)
    merged["precision_label_pass"] = all(bool(run.get("precision_label_pass")) for run in runs)
    merged["error"] = next((run.get("error") for run in runs if run.get("error")), None)
    protocol = dict(merged.get("measurement_protocol") or {})
    protocol["repeats"] = len(runs)
    merged["measurement_protocol"] = protocol
    merged["repeats"] = runs
    return merged


def _run_mode_repeated(
    *,
    platform: str,
    spec: Any,
    paths: Any,
    root: Path,
    precision: str,
    long_edge: int,
    samples_dir: Path,
    sample_paths: list[Path],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[Any], Any | None]:
    """Run the configured number of independent steady-state measurements."""

    repeat_count = max(1, int(getattr(args, "repeats", 1) or 1))
    runs: list[dict[str, Any]] = []
    reference_depths: list[Any] | None = None
    for repeat_index in range(repeat_count):
        run, depths, provider = _run_mode(
            platform=platform,
            spec=spec,
            paths=paths,
            root=root,
            precision=precision,
            long_edge=long_edge,
            samples_dir=samples_dir,
            sample_paths=sample_paths,
            args=args,
        )
        run["repeat_index"] = repeat_index
        runs.append(run)
        if depths and reference_depths is None:
            reference_depths = depths
        if provider is not None:
            try:
                provider.close()
            except Exception:  # noqa: BLE001, S110 - cleanup must not mask measurement
                pass
    merged = _merge_mode_runs(runs)
    return merged, reference_depths or [], None


def _display_gamma_for_spec(spec: Any) -> float:
    if getattr(spec, "family", None) == "flashdepth":
        return 0.35
    if getattr(spec, "family", None) == "da3":
        return 0.4
    return 1.0


def _save_depth_png(depth: Any, path: Path, *, display_gamma: float = 1.0) -> None:
    from stereo_runtime.depth_postprocess import depth_display_response
    from stereo_runtime.io import save_depth

    path.parent.mkdir(parents=True, exist_ok=True)
    save_depth(depth_display_response(depth, gamma=display_gamma), path)


def _save_diff_png(reference: Any, candidate: Any, path: Path) -> None:
    import torch
    from PIL import Image

    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = torch.nn.functional.interpolate(
            candidate, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )
    diff = (reference - candidate).abs().squeeze()
    diff = diff / diff.amax().clamp_min(1e-8)
    pixels = (diff * 255.0).to(torch.uint8).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="L").save(path)


def _state_path(out_dir: Path, platform: str) -> Path:
    return out_dir / f"state-{platform}.json"


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"runs": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"runs": {}}
    return payload if isinstance(payload, dict) else {"runs": {}}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _precision_availability(
    platform: str,
    spec: Any,
    args: argparse.Namespace,
    *,
    long_edge: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    from stereo_runtime.gpu_capabilities import detect_gpu_profile, precision_capabilities

    profile = detect_gpu_profile("cuda", device_index=0)
    caps = precision_capabilities(
        profile,
        backend=BACKENDS[platform],
        model_name=spec.name,
        long_edge=int(long_edge or spec.default_resolution),
        include_unmeasured=True,
    )
    available = [cap.mode for cap in caps if cap.available]
    reasons = {cap.mode: cap.reason for cap in caps if not cap.available}
    return [mode for mode in PRECISION_ORDER if mode in available], reasons


def run_platform(args: argparse.Namespace) -> int:
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = _state_path(out_dir, args.platform)
    state = _load_state(state_path) if args.resume else {"runs": {}}
    implementation_sha256 = _implementation_fingerprint()
    state["environment"] = environment_report(args.platform)
    state["benchmark_config"] = {
        "implementation_sha256": implementation_sha256,
        "warmup": int(args.warmup),
        "warmup_seconds": float(args.warmup_seconds),
        "measured_iterations": int(args.iters),
        "duration_seconds": float(args.duration_seconds),
        "repeats": int(args.repeats),
        "temporal_frames": int(args.temporal_frames),
        "sample_count_per_model": 3,
        "quality_gate": {
            "min_spearman": MIN_SPEARMAN,
            "max_normalized_mae": MAX_NORMALIZED_MAE,
            "min_boundary_f1": MIN_BOUNDARY_F1,
            "min_fps_ratio": MIN_FPS_RATIO,
            "max_p95_ratio": MAX_P95_RATIO,
            "detail_noise_limits": {
                "fp8": 0.25,
                "int8": 0.35,
                "nvfp4": 0.35,
                "int4": 0.35,
            },
        },
    }
    specs = _selected_specs(args)
    selected_models = [spec.name for spec in specs]
    planned_models = set(state.get("planned_models", ()))
    planned_models.update(
        item.get("model")
        for item in state.get("runs", {}).values()
        if isinstance(item, dict) and item.get("model")
    )
    planned_models.update(selected_models)
    state["planned_models"] = sorted(planned_models)
    state.setdefault("runs", {})
    state["run_status"] = "partial"
    _write_state(state_path, state)

    for index, spec in enumerate(specs, 1):
        long_edge = long_edge_for_model(spec.name, int(spec.default_resolution))
        key = f"{slug(spec.name)}:{long_edge}"
        print(f"[{args.platform} {index}/{len(specs)}] {spec.name} @ {long_edge}", flush=True)
        available_modes, unavailable_reasons = _precision_availability(
            args.platform, spec, args, long_edge=long_edge
        )
        requested_modes = [item.strip() for item in args.precisions.split(",") if item.strip()]
        modes = available_modes
        requested_unavailable: list[str] = []
        if requested_modes:
            modes = [mode for mode in modes if mode in requested_modes]
            requested_unavailable = [
                mode
                for mode in requested_modes
                if mode in PRECISION_ORDER and mode not in available_modes
            ]
            if any(mode in QUANTIZED for mode in requested_modes):
                modes = ["fp16", *modes]
        if "fp32" not in modes and "fp16" in modes and not requested_modes:
            modes = ["fp32", *modes]
        existing_entry = state["runs"].get(key, {}) if args.resume else {}
        if (
            not isinstance(existing_entry, dict)
            or existing_entry.get("implementation_sha256") != implementation_sha256
        ):
            prior_runs = existing_entry.get("runs", {}) if isinstance(existing_entry, dict) else {}
            reusable_runs = {
                mode: run
                for mode, run in prior_runs.items()
                if mode in {"fp16", "fp32"} and run.get("status") == "ok"
            }
            existing_entry = {
                "runs": reusable_runs,
                "supported_precisions": sorted(reusable_runs),
                "implementation_sha256": implementation_sha256,
            }
            if args.resume:
                # Preserve valid floating-point baselines, but invalidate every
                # quantized graph cache produced by the previous implementation.
                args.force_rebuild_quantized = True
        existing_runs = existing_entry.get("runs", {}) if isinstance(existing_entry, dict) else {}
        if existing_runs:
            pending_modes = [
                mode
                for mode in modes
                if existing_runs.get(mode, {}).get("status") not in {"ok", "unsupported"}
            ]
            pending_unavailable = [
                mode
                for mode in requested_unavailable
                if existing_runs.get(mode, {}).get("status") != "unsupported"
            ]
            if not pending_modes and not pending_unavailable:
                print("  already validated; skipping", flush=True)
                continue
        root, paths, artifact_error = _ensure_artifacts(spec, args, args.platform, long_edge)
        if artifact_error:
            state["runs"][key] = {
                "model": spec.name,
                "family": spec.family,
                "backend": BACKENDS[args.platform],
                "long_edge": long_edge,
                "status": "unavailable",
                "error": _sanitize_text(artifact_error),
                "precision": None,
            }
            _write_state(state_path, state)
            continue
        for mode in requested_unavailable:
            print(
                f"  {mode}: unavailable - "
                f"{unavailable_reasons.get(mode, 'runtime capability gate rejected the mode')}",
                flush=True,
            )
        existing_modes = existing_entry.get("supported_precisions", ()) if isinstance(existing_entry, dict) else ()
        combined_modes = [
            mode
            for mode in PRECISION_ORDER
            if mode in set(modes).union(existing_modes, existing_runs)
        ]
        runs = dict(existing_runs)
        for mode in requested_unavailable:
            runs[mode] = {
                "model": spec.name,
                "precision": mode,
                "status": "unsupported",
                "error": unavailable_reasons.get(mode, f"{mode.upper()} is unavailable on this GPU"),
                "quality_gate_pass": False,
                "precision_label_pass": False,
            }
        state["runs"][key] = {
            "model": spec.name,
            "family": spec.family,
            "backend": BACKENDS[args.platform],
            "long_edge": long_edge,
            "implementation_sha256": implementation_sha256,
            "status": "planned",
            "supported_precisions": combined_modes,
            "runs": runs,
        }
        sample_paths, _ = _sample_inputs(Path(args.samples_dir), long_edge, spec.family in TEMPORAL_FAMILIES, args.temporal_frames)
        reference: list[Any] = []
        for mode in modes:
            if mode not in {"fp16", "fp32"} and "fp16" not in modes:
                continue
            print(f"  {mode}", flush=True)
            run, depths, provider = _run_mode_repeated(
                platform=args.platform,
                spec=spec,
                paths=paths,
                root=root,
                precision=mode,
                long_edge=long_edge,
                samples_dir=Path(args.samples_dir),
                sample_paths=sample_paths,
                args=args,
            )
            if mode == "fp16":
                reference = depths
            if mode in QUANTIZED:
                if reference:
                    try:
                        run["quality"] = [
                            _quality(ref, candidate, mode)
                            for ref, candidate in zip(reference, depths)
                        ] if depths else []
                    except Exception as exc:  # noqa: BLE001 - quality failure is a benchmark result
                        run["quality"] = []
                        run["error"] = _sanitize_text(f"quality evaluation failed: {type(exc).__name__}: {exc}")
                    run["quality_gate_pass"] = bool(
                        run.get("quality_gate_pass")
                        and run["quality"]
                        and all(item.get("quality_pass") for item in run["quality"])
                    )
                else:
                    run["quality"] = []
                    run["quality_gate_pass"] = False
                    run["error"] = run.get("error") or "FP16 reference unavailable"
                if run["status"] == "ok" and not run["quality_gate_pass"]:
                    run["status"] = "quality_failed"
            state["runs"][key]["runs"][mode] = run
            visual_dir = out_dir / "visuals" / args.platform / slug(spec.name) / str(long_edge)
            if depths:
                _save_depth_png(
                    depths[-1],
                    visual_dir / f"{mode}_depth.png",
                    display_gamma=_display_gamma_for_spec(spec),
                )
                if mode in QUANTIZED and reference:
                    _save_diff_png(reference[-1], depths[-1], visual_dir / f"{mode}_diff.png")
            _write_state(state_path, state)
            if provider is not None:
                try:
                    provider.close()
                except Exception:  # noqa: BLE001, S110 - cleanup must not mask benchmark result
                    pass
            del depths, provider
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        state["runs"][key]["status"] = (
            "ok"
            if any(run.get("status") == "ok" for run in state["runs"][key]["runs"].values())
            else "failed"
        )
        _write_state(state_path, state)
        if args.cleanup_model_artifacts:
            _cleanup_model_artifacts(paths, Path(args.cache_dir))
    state["run_status"] = "complete" if all(
        run.get("status") in {"ok", "failed", "unavailable"} for run in state["runs"].values()
    ) else "partial"
    _write_state(state_path, state)
    return 0


def _selected_specs(args: argparse.Namespace) -> list[Any]:
    from stereo_runtime.model_registry import ModelRegistry

    specs = ModelRegistry.default().list()
    if args.models.strip().lower() != "all":
        wanted = {item.strip() for item in args.models.split(",") if item.strip()}
        specs = [spec for spec in specs if spec.name in wanted]
    return specs


def _flatten(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in state.get("runs", {}).values():
        if not isinstance(item, dict):
            continue
        runs = item.get("runs", {})
        if not runs:
            rows.append(
                {
                    "model": item.get("model"),
                    "family": item.get("family"),
                    "long_edge": item.get("long_edge"),
                    "precision": None,
                    "status": item.get("status", "unavailable"),
                    "error": item.get("error"),
                    "fps": None,
                    "mean_ms": None,
                    "median_ms": None,
                    "p90_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                    "build_load_ms": None,
                    "peak_vram_mb": None,
                    "artifact_path": None,
                    "artifact_size_bytes": None,
                    "finite": None,
                    "nonfinite_count": None,
                    "zero_count": None,
                    "spearman": None,
                    "normalized_mae": None,
                    "normalized_rmse": None,
                    "boundary_f1": None,
                    "detail_noise_ratio": None,
                    "quality_pass": None,
                    "precision_label_pass": None,
                    "gpu_only": None,
                    "cpu_fallback_rejected": None,
                }
            )
            continue
        for precision, run in runs.items():
            row = {
                "model": item.get("model"),
                "family": item.get("family"),
                "long_edge": item.get("long_edge"),
                "precision": precision,
                "status": run.get("status"),
                "error": run.get("error"),
                "fps": (run.get("timings") or {}).get("fps"),
                "mean_ms": (run.get("timings") or {}).get("mean_ms"),
                "median_ms": (run.get("timings") or {}).get("median_ms"),
                "p90_ms": (run.get("timings") or {}).get("p90_ms"),
                "p95_ms": (run.get("timings") or {}).get("p95_ms"),
                "p99_ms": (run.get("timings") or {}).get("p99_ms"),
                "build_load_ms": run.get("build_load_ms"),
                "peak_vram_mb": run.get("peak_vram_mb"),
                "artifact_path": run.get("artifact_path"),
                "artifact_size_bytes": run.get("artifact_size_bytes"),
                "finite": all(stat.get("finite") for stat in run.get("stats", [])) if run.get("stats") else None,
                "nonfinite_count": sum(stat.get("nonfinite_count", 0) for stat in run.get("stats", [])),
                "zero_count": sum(stat.get("zero_count", 0) for stat in run.get("stats", [])),
                "spearman": min((q.get("spearman", 0.0) for q in run.get("quality", [])), default=None),
                "normalized_mae": max((q.get("normalized_mae", math.inf) for q in run.get("quality", [])), default=None),
                "normalized_rmse": max((q.get("normalized_rmse", math.inf) for q in run.get("quality", [])), default=None),
                "boundary_f1": min((q.get("boundary_f1", 0.0) for q in run.get("quality", [])), default=None),
                "detail_noise_ratio": max(
                    (q.get("detail_noise_ratio", math.inf) for q in run.get("quality", [])),
                    default=None,
                ),
                "quality_pass": run.get("quality_gate_pass"),
                "precision_label_pass": run.get("precision_label_pass"),
                "gpu_only": (run.get("provider") or {}).get("gpu_only"),
                "cpu_fallback_rejected": (run.get("provider") or {}).get("cpu_fallback_rejected"),
            }
            rows.append(row)
    return rows


def _runtime_validation_profile(states: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the fail-closed profile consumed by GUI and runtime gates."""

    environment_by_platform = {
        str(state.get("_platform") or ""): state
        for state in states
        if state.get("_platform")
    }

    def architecture_for(platform: str, environment: dict[str, Any]) -> str | None:
        if platform == "nvidia":
            capability = environment.get("gpu_capability") or ()
            if len(capability) >= 2:
                return f"sm_{int(capability[0])}{int(capability[1])}"
            token = str(environment.get("gcn_arch") or "")
            return token if token.startswith("sm_") else None
        if platform == "amd":
            token = str(environment.get("gcn_arch") or "").split(":", 1)[0]
            return token or None
        return None

    def fingerprint_for(platform: str, architecture: str) -> dict[str, Any]:
        state = environment_by_platform.get(platform, {})
        environment = state.get("environment") or {}
        benchmark = state.get("benchmark_config") or {}
        accelerator = "tensorrt" if platform == "nvidia" else "migraphx"
        accelerator_version = environment.get(accelerator)
        return {
            "vendor": platform,
            "arch_token": architecture,
            "device_name": environment.get("gpu"),
            "torch_version": environment.get("torch"),
            "torch_cuda": environment.get("torch_cuda"),
            "torch_hip": environment.get("torch_hip"),
            "backend": BACKENDS.get(platform),
            "accelerator": accelerator,
            "accelerator_version": accelerator_version,
            "implementation_sha256": benchmark.get("implementation_sha256"),
            "benchmark_warmup": benchmark.get("warmup"),
            "benchmark_warmup_seconds": benchmark.get("warmup_seconds"),
            "benchmark_iterations": benchmark.get("measured_iterations"),
            "benchmark_duration_seconds": benchmark.get("duration_seconds"),
            "benchmark_repeats": benchmark.get("repeats"),
        }

    platforms: dict[str, Any] = {}
    for row in rows:
        platform = str(row.get("platform") or "")
        model = row.get("model")
        precision = row.get("precision")
        if not platform or not model or not precision:
            continue
        state = environment_by_platform.get(platform, {})
        environment = state.get("environment") or {}
        architecture = architecture_for(platform, environment)
        if not architecture:
            continue
        architecture_entry = (
            platforms.setdefault(platform, {})
            .setdefault(
                architecture,
                {
                    "fingerprint": fingerprint_for(platform, architecture),
                    "models": {},
                },
            )
        )
        model_entry = architecture_entry["models"].setdefault(
            str(model),
            {
                "family": row.get("family"),
                "long_edge": int(row.get("long_edge") or 0),
                "fingerprint": architecture_entry["fingerprint"],
            },
        )
        zero_count = row.get("zero_count")
        model_entry[str(precision)] = {
            "status": row.get("status"),
            "fps": row.get("fps"),
            "mean_ms": row.get("mean_ms"),
            "median_ms": row.get("median_ms"),
            "p90_ms": row.get("p90_ms"),
            "p95_ms": row.get("p95_ms"),
            "p99_ms": row.get("p99_ms"),
            "build_load_ms": row.get("build_load_ms"),
            "peak_vram_mb": row.get("peak_vram_mb"),
            "artifact_path": row.get("artifact_path"),
            "artifact_size_bytes": row.get("artifact_size_bytes"),
            "quality_pass": bool(row.get("quality_pass")),
            "finite": bool(row.get("finite")),
            "zero_free": zero_count == 0 if zero_count is not None else False,
            "nonfinite_count": row.get("nonfinite_count"),
            "zero_count": zero_count,
            "spearman": row.get("spearman"),
            "normalized_mae": row.get("normalized_mae"),
            "normalized_rmse": row.get("normalized_rmse"),
            "boundary_f1": row.get("boundary_f1"),
            "detail_noise_ratio": row.get("detail_noise_ratio"),
            "precision_label_pass": bool(row.get("precision_label_pass")),
            "gpu_only": bool(row.get("gpu_only")),
            "cpu_fallback_rejected": bool(row.get("cpu_fallback_rejected")),
        }
    return {
        "schema_version": 2,
        "source": "Desktop2Stereo GPU precision matrix benchmark",
        "quality_policy": {
            "min_spearman": MIN_SPEARMAN,
            "max_normalized_mae": MAX_NORMALIZED_MAE,
            "min_boundary_f1": MIN_BOUNDARY_F1,
            "min_fps_ratio": MIN_FPS_RATIO,
            "max_p95_ratio": MAX_P95_RATIO,
        },
        "platforms": platforms,
    }


def _precision_rank(precision: str) -> int:
    order = ("int4", "int8", "fp8", "nvfp4")
    return order.index(precision) if precision in order else len(order)


def _winner_for_model(platform: str, model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the fastest measured passing quantized row, else FP16."""

    by_precision = {
        str(row.get("precision")): row
        for row in rows
        if row.get("platform") == platform and row.get("model") == model
    }
    baseline = by_precision.get("fp16") or {}
    candidates = [
        row
        for precision, row in by_precision.items()
        if precision in QUANTIZED and _accelerated_mode_passes(row, baseline)
    ]
    candidates.sort(
        key=lambda row: (
            -float(row.get("fps") or 0.0),
            float(row.get("p95_ms") or math.inf),
            -float(row.get("spearman") or 0.0),
            float(row.get("normalized_mae") or math.inf),
            float(row.get("peak_vram_mb") or math.inf),
            float(row.get("artifact_size_bytes") or math.inf),
            _precision_rank(str(row.get("precision"))),
        )
    )
    winner = candidates[0] if candidates else baseline
    winner_precision = "fp16" if not candidates else str(winner.get("precision"))
    return {
        "platform": platform,
        "model": model,
        "long_edge": winner.get("long_edge"),
        "winner": winner_precision,
        "baseline": "fp16",
        "candidate_precisions": sorted(
            precision for precision in by_precision if precision in QUANTIZED
        ),
        "qualified_precisions": sorted(str(row.get("precision")) for row in candidates),
        "winner_fps": winner.get("fps"),
        "winner_p95_ms": winner.get("p95_ms"),
        "winner_spearman": winner.get("spearman"),
        "winner_normalized_mae": winner.get("normalized_mae"),
        "winner_boundary_f1": winner.get("boundary_f1"),
        "winner_peak_vram_mb": winner.get("peak_vram_mb"),
        "winner_artifact_size_bytes": winner.get("artifact_size_bytes"),
        "reason": (
            "fastest precision passing finite/nonzero, GPU-only, quality, FPS, and P95 gates"
            if candidates
            else "no quantized mode passed all production gates; FP16 remains selected"
        ),
    }


def _precision_selection_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for platform in sorted({str(row.get("platform")) for row in rows if row.get("platform")}):
        models = sorted(
            {
                str(row.get("model"))
                for row in rows
                if row.get("platform") == platform and row.get("model")
            }
        )
        result.extend(_winner_for_model(platform, model, rows) for model in models)
    return result


def _speed_order_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report the required INT4 > INT8 > FP8 > FP16 throughput ordering."""

    order = ("fp16", "fp8", "int8", "int4")
    result: list[dict[str, Any]] = []
    for platform in sorted({row["platform"] for row in rows}):
        models = sorted({row["model"] for row in rows if row["platform"] == platform})
        for model in models:
            by_mode = {
                row["precision"]: row
                for row in rows
                if row["platform"] == platform and row["model"] == model
            }
            fps = {
                mode: (by_mode.get(mode) or {}).get("fps")
                for mode in order
            }
            complete = all(fps[mode] is not None for mode in order)
            ordered = bool(
                complete
                and fps["int4"] > fps["int8"] > fps["fp8"] > fps["fp16"]
            )
            result.append(
                {
                    "platform": platform,
                    "model": model,
                    "fp16_fps": fps["fp16"],
                    "fp8_fps": fps["fp8"],
                    "int8_fps": fps["int8"],
                    "int4_fps": fps["int4"],
                    "required_order": "INT4 > INT8 > FP8 > FP16",
                    "ordered": ordered if complete else None,
                }
            )
    return result


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _ratio(numerator: Any, denominator: Any) -> str:
    if numerator is None or denominator is None or float(denominator) <= 0.0:
        return "n/a"
    return f"{float(numerator) / float(denominator):.2f}x"


def _contact_sheet(out_dir: Path) -> bool:
    from PIL import Image, ImageDraw

    cards = []
    for platform in ("nvidia", "amd"):
        for diff_path in sorted((out_dir / "visuals" / platform).glob("*/*/*_diff.png")):
            precision = diff_path.stem.removesuffix("_diff")
            reference_path = diff_path.with_name("fp16_depth.png")
            candidate_path = diff_path.with_name(f"{precision}_depth.png")
            if not reference_path.is_file() or not candidate_path.is_file():
                continue
            try:
                ref = Image.open(reference_path).convert("RGB")
                candidate = Image.open(candidate_path).convert("RGB")
                diff = Image.open(diff_path).convert("RGB")
            except OSError:
                continue
            ref.thumbnail((180, 102))
            candidate.thumbnail((180, 102))
            diff.thumbnail((180, 102))
            card = Image.new("RGB", (560, 160), "white")
            draw = ImageDraw.Draw(card)
            draw.text((4, 3), f"{platform}/{diff_path.parent.parent.name}/{diff_path.parent.name}", fill="black")
            draw.text((4, 20), "FP16", fill="black")
            draw.text((190, 20), precision.upper(), fill="black")
            draw.text((376, 20), "diff", fill="black")
            card.paste(ref, (4, 36))
            card.paste(candidate, (190, 36))
            card.paste(diff, (376, 36))
            cards.append(card)
    if not cards:
        return False
    columns = 2
    sheet = Image.new("RGB", (560 * columns, 160 * math.ceil(len(cards) / columns)), "#dddddd")
    for index, card in enumerate(cards):
        sheet.paste(card, ((index % columns) * 560, (index // columns) * 160))
    sheet.save(out_dir / "depth_precision_contact_sheet.jpg", quality=90)
    return True


def merge_reports(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    states = []
    for platform in ("nvidia", "amd"):
        path = _state_path(out_dir, platform)
        if path.is_file():
            state = _load_state(path)
            state["_platform"] = platform
            states.append(state)
    if not states:
        raise SystemExit("no platform state files found")
    rows: list[dict[str, Any]] = []
    for state in states:
        for row in _flatten(state):
            row["platform"] = state["_platform"]
            rows.append(row)
    acceptance_focus = _acceptance_focus_rows(rows)
    speed_order = _speed_order_rows(rows)
    precision_selection = _precision_selection_rows(rows)
    runtime_profile = _runtime_validation_profile(states, rows)
    (out_dir / "precision_selection.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selection_policy": {
                    "baseline": "fp16",
                    "minimum_fps_ratio": MIN_FPS_RATIO,
                    "maximum_p95_ratio": MAX_P95_RATIO,
                    "minimum_spearman": MIN_SPEARMAN,
                    "maximum_normalized_mae": MAX_NORMALIZED_MAE,
                    "minimum_boundary_f1": MIN_BOUNDARY_F1,
                },
                "selections": precision_selection,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "gpu_precision_validation.json").write_text(
        json.dumps(runtime_profile, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "states": states,
                "rows": rows,
                "acceptance_focus": acceptance_focus,
                "precision_selection": precision_selection,
                "speed_order": speed_order,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    fields = list(rows[0]) if rows else ["model", "platform"]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    planned = {
        state["_platform"]: len(state.get("planned_models", ())) for state in states
    }
    coverage = {}
    for state in states:
        platform = state["_platform"]
        model_entries = list(state.get("runs", {}).values())
        available_models = sum(1 for item in model_entries if item.get("status") != "unavailable")
        unavailable_models = sum(1 for item in model_entries if item.get("status") == "unavailable")
        failed_models = sum(1 for item in model_entries if item.get("status") == "failed")
        platform_rows = [row for row in rows if row["platform"] == platform]
        coverage[platform] = {
            "planned_models": planned.get(platform, 0),
            "available_models": available_models,
            "unavailable_models": unavailable_models,
            "evaluated_models": len({row["model"] for row in platform_rows if row["status"] == "ok"}),
            "failed_models": failed_models,
            "modes": len(platform_rows),
        }
    quantized_rows = [row for row in rows if row["precision"] in QUANTIZED]
    by_key_for_acceptance = {
        (row["platform"], row["model"], row["precision"]): row
        for row in rows
    }
    faster_quantized_rows = [
        row
        for row in quantized_rows
        if _accelerated_mode_passes(
            row,
            by_key_for_acceptance.get((row["platform"], row["model"], "fp16")) or {},
        )
    ]
    invalid_rows = [
        row
        for row in rows
        if row.get("finite") is False
        or (row.get("nonfinite_count") or 0) > 0
        or (row.get("zero_count") or 0) > 0
    ]
    fallback_rows = [row for row in rows if row.get("error") and "fallback" in str(row["error"]).casefold()]
    gpu_only_failures = [
        row
        for row in rows
        if row.get("status") in {"ok", "quality_failed"} and row.get("gpu_only") is not True
    ]
    quality_failed_rows = [row for row in rows if row.get("status") == "quality_failed"]
    unsupported_rows = [row for row in rows if row.get("status") == "unsupported"]
    complete = all(
        entry.get("status") == "ok"
        for state in states
        for entry in state.get("runs", {}).values()
    )
    sheet = _contact_sheet(out_dir)
    lines = [
        "# GPU Precision Matrix Report",
        "",
        ("This report covers the registered Desktop2Stereo depth model matrix. "
         "The FP16 run is the reference baseline; accelerated modes are accepted only "
         "when their inference remains on the GPU, label the requested precision, "
         "and pass finite/zero/quality gates."),
        "",
        f"- Planned models per platform: {', '.join(f'{k}={v}' for k, v in planned.items())}",
        f"- Run status: {'complete' if complete else 'partial'}",
        "- Available/unavailable/failed model entries: "
        + "; ".join(
            f"{platform}={item['available_models']}/{item['unavailable_models']}/{item['failed_models']}"
            for platform, item in coverage.items()
        ),
        f"- Evaluated rows: {len(rows)} (quantized rows: {len(quantized_rows)})",
        f"- Quantized modes faster than FP16 and fully accepted: {len(faster_quantized_rows)}/{len(quantized_rows)}",
        f"- Rows with NaN/Inf/zero failures: {len(invalid_rows)}",
        f"- Rows with explicit fallback errors: {len(fallback_rows)}",
        f"- Deployed rows rejecting GPU-only inference: {len(gpu_only_failures)}",
        f"- Unsupported requested rows: {len(unsupported_rows)}",
        f"- Rows with quality-gate failures: {len(quality_failed_rows)}",
        (
            f"- Base/Large, DA3, Video-Depth, and Metric acceptance models passed: "
            f"{sum(1 for item in acceptance_focus if item['accelerated_passed'])}/{len(acceptance_focus)}"
        ),
        (
            f"- Speed-order rows passing INT4 > INT8 > FP8 > FP16: "
            f"{sum(1 for item in speed_order if item['ordered'] is True)}/"
            f"{sum(1 for item in speed_order if item['ordered'] is not None)}"
        ),
        (
            "- Production quality gate: Spearman >= 0.98, normalized MAE <= 0.05, "
            "boundary F1 >= 0.85, high-frequency noise ratio <= 0.25 for FP8 and <= 0.35 "
            "for INT8/INT4/NVFP4; production speed requires >= 1.10x FP16 FPS and "
            "P95 latency <= 1.05x FP16."
        ),
        "- Benchmark protocol: "
        + "; ".join(
            f"{state['_platform']} warmup={state.get('benchmark_config', {}).get('warmup', 'unknown')}, "
            f"iterations={state.get('benchmark_config', {}).get('measured_iterations', 'unknown')}, "
            f"temporal_frames={state.get('benchmark_config', {}).get('temporal_frames', 'unknown')}"
            for state in states
        )
        + ".",
        "",
        "## Coverage",
        "",
        "| Platform | Planned models | Available | Unavailable | Passed models | Failed models | Mode rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for platform, item in coverage.items():
        lines.append(
            f"| {platform} | {item['planned_models']} | {item['available_models']} | "
            f"{item['unavailable_models']} | {item['evaluated_models']} | "
            f"{item['failed_models']} | {item['modes']} |"
        )
    lines.extend(
        [
            "",
            "## Environment",
            "",
            "| Platform | GPU | Architecture | Torch | Accelerator |",
            "|---|---|---|---|---|",
        ]
    )
    for state in states:
        env = state.get("environment", {})
        platform = state["_platform"]
        lines.append(
            f"| {platform} | {env.get('gpu', 'unknown')} | {env.get('gcn_arch') or env.get('gpu_capability') or 'unknown'} | "
            f"{env.get('torch', 'unknown')} | {env.get('tensorrt') or env.get('migraphx', 'unknown')} |"
        )
    lines.extend(
        [
            "",
            "## Precision exposure",
            "",
            "| Platform | Model | Exposed precision modes |",
            "|---|---|---|",
        ]
    )
    for state in states:
        platform = state["_platform"]
        for item in state.get("runs", {}).values():
            runs = item.get("runs", {})
            modes = [
                mode
                for mode in item.get("supported_precisions") or []
                if (runs.get(mode) or {}).get("status") != "unsupported"
            ]
            if item.get("status") == "unavailable" or not modes:
                continue
            lines.append(
                f"| {platform} | {item.get('model')} | "
                f"{', '.join(str(mode).upper() for mode in modes)} |"
            )
    lines.extend(
        [
            "",
            "## Base/Large, DA3, Video-Depth, and Metric acceptance",
            "",
            (
                "A model passes this ledger only when FP16 and every exposed accelerated mode "
                "report `ok`; unsupported formats remain visible and do not count as a pass."
            ),
            "",
            "| Platform | Model | FP16 | INT8 | FP8 | NVFP4 | INT4 | Accelerated pass |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for item in acceptance_focus:
        lines.append(
            f"| {item['platform']} | {item['model']} | {item['fp16'] or 'n/a'} | "
            f"{item['int8'] or 'n/a'} | {item['fp8'] or 'n/a'} | {item['nvfp4'] or 'n/a'} | "
            f"{item['int4'] or 'n/a'} | {'yes' if item['accelerated_passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Production precision selection",
            "",
            (
                "Each model selects the fastest quantized mode that passes finite/nonzero, "
                "GPU-only, requested-precision, quality, FPS, and P95 gates. If no quantized "
                "mode passes, FP16 remains the production selection."
            ),
            "",
            "| Platform | Model | Resolution | Winner | Qualified modes | FPS | P95 ms | Spearman | NMAE | VRAM MB |",
            "|---|---|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in precision_selection:
        lines.append(
            f"| {item['platform']} | {item['model']} | {item['long_edge'] or 'n/a'} | "
            f"{str(item['winner']).upper()} | {', '.join(str(mode).upper() for mode in item['qualified_precisions']) or 'none'} | "
            f"{_fmt(item.get('winner_fps'), 2)} | {_fmt(item.get('winner_p95_ms'), 2)} | "
            f"{_fmt(item.get('winner_spearman'))} | {_fmt(item.get('winner_normalized_mae'))} | "
            f"{_fmt(item.get('winner_peak_vram_mb'), 1)} |"
        )
    lines.extend(
        [
            "",
            "## Speed-order acceptance",
            "",
            (
                "Requested order: `INT4 > INT8 > FP8 > FP16` using measured mean FPS. This is "
                "observational; production selection remains fail-closed when a faster lower "
                "precision does not pass the validity and quality gates."
            ),
            "",
            "| Platform | Model | FP16 FPS | FP8 FPS | INT8 FPS | INT4 FPS | Ordered |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in speed_order:
        ordered = "n/a" if item["ordered"] is None else ("yes" if item["ordered"] else "no")
        lines.append(
            f"| {item['platform']} | {item['model']} | {_fmt(item['fp16_fps'], 2)} | "
            f"{_fmt(item['fp8_fps'], 2)} | {_fmt(item['int8_fps'], 2)} | "
            f"{_fmt(item['int4_fps'], 2)} | {ordered} |"
        )
    lines.extend(
        [
            "",
            "## Performance and validity",
            "",
            "| Platform | Model | Precision | Status | FPS | FP16 FPS ratio | Mean ms | Median ms | P90 ms | P95 ms | P99 ms | Build/load ms | Artifact MB | Peak VRAM MB | Noise ratio | Spearman | NMAE | RMSE | Boundary F1 | NaN/Inf | Zeros |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    by_key = {(row["platform"], row["model"], row["precision"]): row for row in rows}
    for row in rows:
        baseline = by_key.get((row["platform"], row["model"], "fp16"))
        fps_ratio = _ratio(row.get("fps"), baseline.get("fps") if baseline else None)
        lines.append(
            f"| {row['platform']} | {row['model']} | {row['precision'] or 'n/a'} | {row['status']} | "
            f"{_fmt(row.get('fps'), 2)} | {fps_ratio} | {_fmt(row.get('mean_ms'), 2)} | "
            f"{_fmt(row.get('median_ms'), 2)} | {_fmt(row.get('p90_ms'), 2)} | {_fmt(row.get('p95_ms'), 2)} | "
            f"{_fmt(row.get('p99_ms'), 2)} | {_fmt(row.get('build_load_ms'), 1)} | "
            f"{_fmt((row.get('artifact_size_bytes') or 0) / (1024.0 * 1024.0) if row.get('artifact_size_bytes') else None, 1)} | "
            f"{_fmt(row.get('peak_vram_mb'), 1)} | {_fmt(row.get('detail_noise_ratio'), 3)} | "
            f"{_fmt(row.get('spearman'))} | {_fmt(row.get('normalized_mae'))} | {_fmt(row.get('normalized_rmse'))} | "
            f"{_fmt(row.get('boundary_f1'))} | {row.get('nonfinite_count')} | {row.get('zero_count')} |"
        )
    if invalid_rows or fallback_rows or gpu_only_failures or quality_failed_rows or unsupported_rows:
        lines.extend(["", "## Fail-closed findings", ""])
        reported = invalid_rows + [row for row in fallback_rows if row not in invalid_rows]
        reported += [row for row in gpu_only_failures if row not in reported]
        reported += [row for row in quality_failed_rows if row not in reported]
        reported += [row for row in unsupported_rows if row not in reported]
        for row in reported:
            detail = row.get("error") or "quality gate rejected the quantized output"
            lines.append(f"- `{row['platform']}/{row['model']}/{row['precision']}`: {detail}")
    if sheet:
        lines.extend(
            [
                "",
                "## Depth map evidence",
                "",
                "![FP16 versus quantized depth maps](depth_precision_contact_sheet.jpg)",
            ]
        )
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            "- Per-model depth and diff maps: `visuals/<platform>/<model>/<long_edge>/`.",
            "- Raw resumable state: `state-<platform>.json`.",
            "- Machine-readable results: `results.json` and `results.csv`.",
            "- NVIDIA INT8 uses symmetric Conv-only Q/DQ quantization; attention and normalization remain floating point.",
            "- Deployment inference is GPU-only; CPU provider/output paths are rejected and are not benchmark passes.",
            (
                "- AMD INT4 is a weight-only MIGraphX storage format. Activations and attention remain "
                "floating point; it is not reported as native INT4 tensor-core compute."
            ),
            "- MXFP4 experiments are intentionally skipped on NVIDIA and AMD because there is no validated execution path.",
            "- Unsupported or unavailable models are represented explicitly and are not reported as passing.",
        ]
    )
    if (out_dir / "gui_precision_aligned_layout.png").is_file():
        lines.append("- GUI precision layout: `gui_precision_aligned_layout.png`.")
    if (out_dir / "openxr_validation_summary.json").is_file():
        lines.append("- OpenXR integration validation: `openxr_validation_summary.json`.")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def _doctor(args: argparse.Namespace) -> int:
    from stereo_runtime.gpu_capabilities import detect_gpu_profile, precision_capabilities
    from stereo_runtime.model_registry import ModelRegistry

    profile = detect_gpu_profile("cuda", device_index=0)
    print(json.dumps(profile.to_report(), indent=2))
    for spec in ModelRegistry.default().list():
        modes = [cap.mode for cap in precision_capabilities(profile, backend=BACKENDS[args.platform], model_name=spec.name) if cap.available]
        print(f"{spec.name}: {', '.join(modes)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["nvidia", "amd"])
    parser.add_argument("--models", default="all", help="'all' or comma-separated registry model names")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--samples-dir", default=str(ROOT / "samples"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=0.0,
        help="Wall-clock warmup duration; overrides iteration warmup when positive",
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0.0,
        help="Wall-clock steady-state measurement duration; overrides --iters when positive",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Independent steady-state repeats")
    parser.add_argument("--temporal-frames", type=int, default=8)
    parser.add_argument("--depth-antialias-strength", type=float, default=2.0)
    parser.add_argument("--precisions", default="", help="comma-separated mode filter, e.g. fp16,int8,fp8")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--force-rebuild-quantized", action="store_true")
    parser.add_argument("--cleanup-model-artifacts", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--doctor", action="store_true")
    args = parser.parse_args()
    if args.merge:
        return merge_reports(args)
    if not args.platform:
        parser.error("--platform is required unless --merge is used")
    if args.warmup_seconds < 0.0 or args.duration_seconds < 0.0:
        parser.error("--warmup-seconds and --duration-seconds must be nonnegative")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.doctor:
        return _doctor(args)
    return run_platform(args)


if __name__ == "__main__":
    raise SystemExit(main())
