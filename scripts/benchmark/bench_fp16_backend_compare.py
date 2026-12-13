#!/usr/bin/env python3
"""Compare accelerated, compiled, and upstream-eager FP16 depth inference.

The three paths are evaluated against the exact same model input contract:
* NVIDIA accelerated: native TensorRT
* AMD accelerated: MIGraphX
* compiled: the bundled upstream PyTorch graph under torch.compile
* original: the bundled upstream PyTorch graph in eager mode

All paths use the same bicubic preprocessing and linear DIBR postprocessing.
The report records the model input shape and every output depth shape so a
resolution mismatch cannot be hidden by an implicit resize during comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = ROOT / "src" / "desktop2stereo"
BENCH_ROOT = ROOT / "scripts" / "benchmark"
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(BENCH_ROOT))

import torch
from bench_depth_precision_matrix import _depth_stats, _read_rgb, _save_depth_png
from gui.model_catalog import GUI_MODEL_CATALOG
from stereo_runtime.depth_onnx_provider import ModelOnnxPreprocessor
from stereo_runtime.depth_provider import (
    DepthProviderConfig,
    _postprocess_model_depth,
    create_depth_provider,
)
from stereo_runtime.depth_upsample import _upsample_depth_canonical
from stereo_runtime.model_artifacts import artifact_paths_for_model
from stereo_runtime.model_impl.custom_models import predict_moge_3_depth_core
from stereo_runtime.model_registry import ModelRegistry
from stereo_runtime.new_model_providers import _prepare_torch_compile_environment, _torch_compile_kwargs
from stereo_runtime.onnx_export import export_depth_model_onnx, load_model_for_dtype
from transformers import AutoModelForDepthEstimation


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _requested_size(long_edge: int) -> tuple[int, int]:
    width = max(1, int(long_edge))
    height = max(1, round(width * 294.0 / 518.0))
    return height, width


def _summarize_ms(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    mean_ms = statistics.fmean(ordered)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {
        "count": len(ordered),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(ordered),
        "p95_ms": p95,
        "fps": 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
    }


def _resolve_model_contract(
    model_id: str,
    long_edge: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int, int]:
    """Return the upstream model input contract for the requested long edge."""
    requested_h, requested_w = _requested_size(long_edge)
    preprocessor = ModelOnnxPreprocessor(
        model_id=model_id,
        device=device,
        dtype=dtype,
        target_resolution=long_edge,
    )
    return preprocessor.input_size(requested_h, requested_w)


def _find_paths(model_name: str, cache_dirs: list[Path], input_h: int, input_w: int):
    registry = ModelRegistry.default()
    candidates: list[tuple[int, int, Any, Path]] = []
    errors: list[str] = []
    for index, cache_dir in enumerate(cache_dirs):
        try:
            paths = artifact_paths_for_model(
                model_name,
                cache_dir=cache_dir,
                export_height=input_h,
                export_width=input_w,
                registry=registry,
            )
        except Exception as exc:  # noqa: BLE001 - evaluate the remaining cache roots
            errors.append(f"{cache_dir}: {type(exc).__name__}: {exc}")
            continue
        # Prefer a cache that already has a model snapshot or an accelerated
        # artifact. Earlier cache roots win exact ties. If every cache is empty,
        # the first usable path is still returned so the provider can download
        # and export into it.
        score = int(paths.model_dir.is_dir())
        score += int(paths.onnx_fp32_path.is_file()) + int(paths.onnx_fp16_path.is_file())
        score += int(paths.trt_fp16_path.is_file()) + int(paths.migraphx_fp16_path.is_file())
        candidates.append((score, index, paths, cache_dir))
    if candidates:
        score, _, paths, cache_dir = max(candidates, key=lambda item: (item[0], -item[1]))
        LOGGER.debug("selected cache %s for %s (score=%d)", cache_dir, model_name, score)
        return paths, cache_dir
    raise FileNotFoundError(
        f"no usable model cache for {model_name} at {input_h}x{input_w}; "
        f"errors={errors}"
    )


def _make_accelerated_provider(
    platform: str,
    paths: Any,
    cache_dir: Path,
    *,
    long_edge: int,
    input_h: int,
    input_w: int,
    force_rebuild: bool = False,
):
    if platform == "nvidia":
        backend = "tensorrt_native"
        engine_path = paths.trt_fp16_path
    else:
        backend = "migraphx_rocm"
        engine_path = paths.migraphx_fp16_path
    spec = ModelRegistry.default().get(paths.model_name)
    patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
    explicit: dict[str, Any] = {}
    # A FP16 engine must be built from the FP16 graph. Building an FP16 engine
    # from an FP32 export can produce valid-looking but noisy depth for temporal
    # and metric-video families, so never use the FP32 ONNX as a shortcut here.
    onnx_path = paths.onnx_fp16_path
    if not onnx_path.is_file():
        LOGGER.info("exporting FP16 ONNX for %s at %dx%d", paths.model_name, input_h, input_w)
        export_depth_model_onnx(
            model_id=paths.model_id,
            output_path=onnx_path,
            cache_dir=cache_dir,
            model_name=paths.model_name,
            device="cuda",
            height=input_h,
            width=input_w,
            dtype="fp16",
            local_files_only=False,
            force_download=False,
        )
    explicit["onnx_path"] = onnx_path
    cfg = DepthProviderConfig(
        backend=backend,
        model_id=paths.model_id,
        model_name=paths.model_name,
        device="cuda",
        gpu_only=True,
        cache_dir=cache_dir,
        onnx_dtype="fp16",
        engine_path=engine_path,
        precision="fp16",
        depth_resolution=long_edge,
        patch_size=patch_size,
        build_engine=(
            force_rebuild
            or not engine_path.is_file()
            or engine_path.stat().st_mtime_ns < onnx_path.stat().st_mtime_ns
        ),
        force_rebuild=force_rebuild,
        local_files_only=False,
        force_download=False,
        allow_pytorch_fallback=False,
        allow_precision_fallback=False,
        depth_upsample="bilinear",
        depth_upsample_edge_strength=0.35,
        **explicit,
    )
    return create_depth_provider(cfg)


def _postprocess_raw(raw: torch.Tensor, model_id: str, rgb: torch.Tensor) -> torch.Tensor:
    depth = _postprocess_model_depth(raw, model_id)
    return _upsample_depth_canonical(
        depth,
        int(rgb.shape[-2]),
        int(rgb.shape[-1]),
        rgb=rgb,
        mode="bilinear",
        edge_strength=0.35,
    )


def _tensor_shape(value: torch.Tensor) -> list[int]:
    return [int(dim) for dim in value.shape]


def _compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    if tuple(reference.shape) != tuple(candidate.shape):
        return {
            "shape_match": False,
            "reference_shape": _tensor_shape(reference),
            "candidate_shape": _tensor_shape(candidate),
        }
    ref = reference.detach().float().flatten()
    cur = candidate.detach().float().flatten()
    diff = (ref - cur).abs()
    ref_centered = ref - ref.mean()
    cur_centered = cur - cur.mean()
    denom = ref_centered.square().sum().sqrt() * cur_centered.square().sum().sqrt()
    cosine = float((ref_centered * cur_centered).sum() / denom.clamp_min(1e-12))
    return {
        "shape_match": True,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "cosine": cosine,
    }


def _run_provider(provider: Any, rgb: torch.Tensor, warmup: int, iters: int) -> dict[str, Any]:
    provider.load()
    first_start = time.perf_counter()
    first_result = provider.predict_profile(rgb)
    _sync()
    first_call_ms = (time.perf_counter() - first_start) * 1000.0
    for _ in range(max(0, warmup)):
        provider.predict_profile(rgb)
        _sync()
    timings: list[float] = []
    result = first_result
    for _ in range(max(1, iters)):
        start = time.perf_counter()
        result = provider.predict_profile(rgb)
        _sync()
        timings.append((time.perf_counter() - start) * 1000.0)
    depth = result.depth.detach().float()
    if provider.info.gpu_only is not True or depth.device.type != "cuda":
        raise RuntimeError(
            "GPU-only comparison requires a CUDA output tensor and gpu_only provider; "
            f"gpu_only={provider.info.gpu_only} device={depth.device}"
        )
    return {
        "status": "ok",
        "first_call_ms": first_call_ms,
        "timings": _summarize_ms(timings),
        "provider": provider.info.to_report(),
        "depth_shape": _tensor_shape(depth),
        "device": str(depth.device),
        "gpu_only": True,
        "stats": _depth_stats(depth),
        "depth": depth,
    }


def _device_matches(actual: torch.device, expected: torch.device) -> bool:
    if actual.type != expected.type:
        return False
    return expected.index is None or actual.index == expected.index


def _time_callable(
    call: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    *,
    expected_device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    first_start = time.perf_counter()
    raw, depth = call()
    if not _device_matches(raw.device, expected_device) or not _device_matches(depth.device, expected_device):
        raise RuntimeError(
            "GPU-only PyTorch inference produced a non-GPU tensor; "
            f"expected={expected_device} raw={raw.device} depth={depth.device}"
        )
    _sync()
    first_call_ms = (time.perf_counter() - first_start) * 1000.0
    for _ in range(max(0, warmup)):
        call()
        _sync()
    timings: list[float] = []
    for _ in range(max(1, iters)):
        start = time.perf_counter()
        raw, depth = call()
        _sync()
        timings.append((time.perf_counter() - start) * 1000.0)
    return depth.detach().float(), {
        "status": "ok",
        "first_call_ms": first_call_ms,
        "timings": _summarize_ms(timings),
        "raw_shape": _tensor_shape(raw),
        "depth_shape": _tensor_shape(depth),
        "device": str(depth.device),
        "gpu_only": True,
        "stats": _depth_stats(depth),
    }


def _release_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_pytorch_paths(
    paths: Any,
    cache_dir: Path,
    rgb: torch.Tensor,
    *,
    input_h: int,
    input_w: int,
    long_edge: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    spec = ModelRegistry.default().get(paths.model_name)
    model = load_model_for_dtype(
        AutoModelForDepthEstimation,
        paths.model_id,
        model_name=paths.model_name,
        dtype=torch.float16,
        device=torch.device("cuda"),
        cache_dir=cache_dir,
        local_files_only=False,
        force_download=False,
        height=input_h,
        width=input_w,
    )
    model = model.cuda().eval()
    if spec.family == "da3":
        model = model.half()
    tensors = (*model.parameters(), *model.buffers())
    tensor_devices = {tensor.device.type for tensor in tensors if tensor is not None}
    if tensor_devices and tensor_devices != {"cuda"}:
        raise RuntimeError(
            "GPU-only upstream inference requires every model tensor on CUDA; "
            f"observed {sorted(tensor_devices)}"
        )
    first_tensor = next((tensor for tensor in tensors if tensor is not None), None)
    runtime_dtype = first_tensor.dtype if first_tensor is not None else torch.float16
    preprocessor = ModelOnnxPreprocessor(
        model_id=paths.model_id,
        device=torch.device("cuda"),
        dtype=runtime_dtype,
        fixed_input_size=(input_h, input_w),
        target_resolution=long_edge,
    )
    model_type = f"{type(model).__module__}.{type(model).__name__}"
    result: dict[str, Any] = {
        "status": "ok",
        "provider": {
            "model_name": paths.model_name,
            "model_id": paths.model_id,
            "backend": "pytorch-upstream-eager",
            "precision": "fp16",
            "gpu_only": True,
            "implementation": model_type,
            "input_shape": [input_h, input_w],
        },
    }

    def eager_call() -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            tensor = preprocessor(rgb)
            raw = model(tensor)
            return raw, _postprocess_raw(raw, paths.model_id, rgb)

    try:
        eager_depth, eager = _time_callable(eager_call, expected_device=torch.device("cuda"), warmup=warmup, iters=iters)
        result["original"] = eager
        result["original"]["depth"] = eager_depth
    except Exception as exc:  # noqa: BLE001 - record the path failure and continue
        result["original"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    try:
        _prepare_torch_compile_environment()
        if spec.family == "moge-3":
            raw_model = model.model

            def compiled_forward(tensor: torch.Tensor):
                return predict_moge_3_depth_core(
                    raw_model,
                    tensor,
                    target_resolution=long_edge,
                )
        else:
            compiled_forward = model
        compiled = torch.compile(
            compiled_forward,
            dynamic=False,
            fullgraph=False,
            **_torch_compile_kwargs(spec.family),
        )

        def compiled_call() -> tuple[torch.Tensor, torch.Tensor]:
            with torch.inference_mode():
                tensor = preprocessor(rgb)
                raw = compiled(tensor)
                return raw, _postprocess_raw(raw, paths.model_id, rgb)

        compile_start = time.perf_counter()
        compiled_depth, compiled_result = _time_callable(compiled_call, expected_device=torch.device("cuda"), warmup=warmup, iters=iters)
        compiled_result["provider"] = {
            "model_name": paths.model_name,
            "model_id": paths.model_id,
            "backend": "torch.compile",
            "precision": "fp16",
            "gpu_only": True,
            "implementation": model_type,
            "input_shape": [input_h, input_w],
        }
        compiled_result["compile_wall_ms"] = (time.perf_counter() - compile_start) * 1000.0
        compiled_result["depth"] = compiled_depth
        result["compiled"] = compiled_result
    except Exception as exc:  # noqa: BLE001 - torch.compile support differs by family
        result["compiled"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    _release_model(model)
    return result


def _stats_are_valid(stats: dict[str, Any]) -> bool:
    if not stats or not stats.get("finite") or int(stats.get("zero_count", 0)) != 0:
        return False
    minimum = stats.get("min_value")
    maximum = stats.get("max_value")
    if minimum is None or maximum is None:
        return False
    return float(maximum) - float(minimum) > 1e-6


def _comparison_is_valid(value: dict[str, Any] | None) -> bool:
    if not value or not value.get("shape_match"):
        return False
    return float(value.get("cosine", 0.0)) >= 0.99 and float(
        value.get("mean_abs_diff", float("inf"))
    ) <= 0.05


def _metric(result: dict[str, Any] | None) -> dict[str, Any]:
    if not result or result.get("status") != "ok":
        return {}
    return {
        "fps": result["timings"]["fps"],
        "mean_ms": result["timings"]["mean_ms"],
        "p95_ms": result["timings"]["p95_ms"],
        "depth_shape": result.get("depth_shape"),
        "valid": bool(
            result.get("gpu_only") or (result.get("provider") or {}).get("gpu_only")
        )
        and _stats_are_valid(result.get("stats", {})),
    }


def _shape_consistent(accelerated: dict[str, Any] | None, pytorch: dict[str, Any]) -> bool:
    results = [accelerated, pytorch.get("original"), pytorch.get("compiled")]
    if any(result is None or result.get("status") != "ok" for result in results):
        return False
    shapes = [tuple(result["depth_shape"]) for result in results if result is not None]
    return len(shapes) == 3 and len(set(shapes)) == 1


def _write_report(
    out_dir: Path,
    rows: list[dict[str, Any]],
    platform: str,
    long_edge: int,
    requested_h: int,
    requested_w: int,
) -> None:
    report = [
        f"# FP16 three-way depth backend comparison: {platform}",
        "",
        f"Requested long edge: `{long_edge}` (`{requested_h}x{requested_w}` source).",
        (
            "Each model is evaluated at its upstream-aligned input shape. TensorRT/MIGraphX, "
            "torch.compile, and upstream eager PyTorch all consume the same preprocessed tensor and "
            "produce a depth map at the same output resolution."
        ),
        "",
        "| Model | Family | Input | Output | TRT/MIGraphX FPS | Eager FPS | Compile FPS | Accel/Eager | Accel/Compile | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        accelerated = row["accelerated"]
        original = row["pytorch"].get("original")
        compiled = row["pytorch"].get("compiled")
        accel_metric = _metric(accelerated)
        original_metric = _metric(original)
        compiled_metric = _metric(compiled)
        accel_fps = accel_metric.get("fps")
        original_fps = original_metric.get("fps")
        compiled_fps = compiled_metric.get("fps")
        accel_eager_ratio = (
            accel_fps / original_fps if accel_fps and original_fps else None
        )
        accel_compile_ratio = (
            accel_fps / compiled_fps if accel_fps and compiled_fps else None
        )
        comparisons = row.get("comparisons", {})
        eager_compare = comparisons.get("accelerated_vs_original") or {}
        compile_compare = comparisons.get("accelerated_vs_compiled") or {}
        fmt_pair = lambda values: (
            f"{values['mean_abs_diff']:.6f}/{values['max_abs_diff']:.6f}/{values['cosine']:.8f}"
            if values.get("shape_match")
            else "shape mismatch"
        )
        statuses = [
            accelerated.get("status", "failed") if accelerated else "failed",
            original.get("status", "failed") if original else "failed",
            compiled.get("status", "failed") if compiled else "failed",
        ]
        valid = (
            row["shape_consistent"]
            and all(value == "ok" for value in statuses)
            and all(metric.get("valid") for metric in (accel_metric, original_metric, compiled_metric))
            and all(
                _comparison_is_valid(value)
                for value in (
                    eager_compare,
                    compile_compare,
                    comparisons.get("original_vs_compiled"),
                )
            )
        )
        report.append(
            "| {model} | {family} | {input_shape} | {output_shape} | {accel_fps} | {original_fps} | "
            "{compiled_fps} | {accel_eager} | {accel_compile} | {eager_compare} | {compile_compare} | {valid} |".format(
                model=row["model"],
                family=row["family"],
                input_shape="x".join(map(str, row["input_shape"])),
                output_shape="x".join(map(str, row["output_shape"])),
                accel_fps=f"{accel_fps:.2f}" if accel_fps else "failed",
                original_fps=f"{original_fps:.2f}" if original_fps else "failed",
                compiled_fps=f"{compiled_fps:.2f}" if compiled_fps else "failed",
                accel_eager=f"{accel_eager_ratio:.2f}x" if accel_eager_ratio else "-",
                accel_compile=f"{accel_compile_ratio:.2f}x" if accel_compile_ratio else "-",
                eager_compare=fmt_pair(eager_compare),
                compile_compare=fmt_pair(compile_compare),
                valid="yes" if valid else "no",
            )
        )
    report.extend(
        [
            "",
            "## Validation contract",
            "",
            "- `Input` is the upstream-aligned tensor shape after the shared bicubic preprocessor.",
            "- `Output` is the depth-map shape after the shared linear DIBR postprocessor.",
            "- `Valid=yes` requires shape equality for every available path, GPU-only execution, and finite, nonzero depth on each path.",
            "- Timing includes preprocessing, model execution, synchronization, and DIBR postprocessing.",
            "- The original column is eager upstream PyTorch FP16, never TensorRT or MIGraphX.",
            "",
            "## Files",
            "",
            "- `results.json`: full provider metadata, per-path timing, shapes, errors, and comparisons",
            "- `visuals/`: accelerated, upstream-eager, and torch.compile depth maps",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def _requested_models(value: str) -> list[str]:
    if value.strip().casefold() == "all":
        return list(GUI_MODEL_CATALOG)
    return [name.strip() for name in value.split(",") if name.strip()]


def _validate_platform(platform: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU-only comparison requires a CUDA/ROCm device")
    if platform == "nvidia" and torch.version.hip is not None:
        raise RuntimeError("NVIDIA comparison requires the CUDA PyTorch environment")
    if platform == "amd" and torch.version.hip is None:
        raise RuntimeError("AMD comparison requires the ROCm PyTorch environment")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("nvidia", "amd"), required=True)
    parser.add_argument("--models", default="all", help="'all' or comma-separated GUI model names")
    parser.add_argument("--cache-dir", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample", default=str(ROOT / "samples" / "house.jpg"))
    parser.add_argument("--long-edge", type=int, default=518)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--force-rebuild-accelerated", action="store_true")
    args = parser.parse_args()

    _validate_platform(args.platform)
    cache_dirs = [Path(item) for item in args.cache_dir]
    out_dir = Path(args.out_dir)
    visuals = out_dir / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    requested_h, requested_w = _requested_size(args.long_edge)
    rgb = _read_rgb(Path(args.sample), args.long_edge)
    rows: list[dict[str, Any]] = []
    results_path = out_dir / "results.json"

    for model_name in _requested_models(args.models):
        print(f"[{model_name}] resolving upstream input contract", flush=True)
        registry = ModelRegistry.default()
        try:
            spec = registry.get(model_name)
            input_h, input_w = _resolve_model_contract(
                spec.model_id,
                args.long_edge,
                device=torch.device("cuda"),
                dtype=torch.float16,
            )
            paths, cache_dir = _find_paths(model_name, cache_dirs, input_h, input_w)
        except Exception as exc:  # noqa: BLE001 - keep the model inventory complete
            row = {
                "platform": args.platform,
                "model": model_name,
                "family": None,
                "long_edge": args.long_edge,
                "requested_source_shape": [requested_h, requested_w],
                "input_shape": None,
                "output_shape": [requested_h, requested_w],
                "accelerated": {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                "pytorch": {},
                "comparisons": {},
                "shape_consistent": False,
            }
            rows.append(row)
            results_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"[{model_name}] setup failed: {type(exc).__name__}: {exc}", flush=True)
            continue

        row: dict[str, Any] = {
            "platform": args.platform,
            "model": paths.model_name,
            "model_id": paths.model_id,
            "family": spec.family,
            "long_edge": args.long_edge,
            "requested_source_shape": [requested_h, requested_w],
            "input_shape": [input_h, input_w],
            "output_shape": [requested_h, requested_w],
        }
        accelerated_depth: torch.Tensor | None = None
        try:
            print(f"[{model_name}] accelerated {args.platform} {input_h}x{input_w}", flush=True)
            accelerated_provider = _make_accelerated_provider(
                args.platform,
                paths,
                cache_dir,
                long_edge=args.long_edge,
                input_h=input_h,
                input_w=input_w,
                force_rebuild=bool(args.force_rebuild_accelerated),
            )
            accelerated = _run_provider(accelerated_provider, rgb, args.warmup, args.iters)
            accelerated_depth = accelerated.pop("depth")
            row["accelerated"] = accelerated
            accelerated_provider.close()
        except Exception as exc:  # noqa: BLE001 - report per-backend failure
            row["accelerated"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[{model_name}] accelerated failed: {type(exc).__name__}: {exc}", flush=True)

        print(f"[{model_name}] upstream eager + torch.compile", flush=True)
        try:
            pytorch = _run_pytorch_paths(
                paths,
                cache_dir,
                rgb,
                input_h=input_h,
                input_w=input_w,
                long_edge=args.long_edge,
                warmup=args.warmup,
                iters=args.iters,
            )
        except Exception as exc:  # noqa: BLE001 - preserve accelerated result
            pytorch = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "original": {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                "compiled": {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
            }
            print(f"[{model_name}] PyTorch paths failed: {type(exc).__name__}: {exc}", flush=True)

        original_depth = pytorch.get("original", {}).pop("depth", None)
        compiled_depth = pytorch.get("compiled", {}).pop("depth", None)
        row["pytorch"] = pytorch
        row["comparisons"] = {
            "accelerated_vs_original": (
                _compare(original_depth, accelerated_depth)
                if original_depth is not None and accelerated_depth is not None
                else None
            ),
            "accelerated_vs_compiled": (
                _compare(compiled_depth, accelerated_depth)
                if compiled_depth is not None and accelerated_depth is not None
                else None
            ),
            "original_vs_compiled": (
                _compare(original_depth, compiled_depth)
                if original_depth is not None and compiled_depth is not None
                else None
            ),
        }
        row["shape_consistent"] = _shape_consistent(row["accelerated"], pytorch)
        rows.append(row)
        results_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

        if accelerated_depth is not None:
            _save_depth_png(accelerated_depth, visuals / f"{model_name}-accelerated.png")
        if original_depth is not None:
            _save_depth_png(original_depth, visuals / f"{model_name}-upstream-eager.png")
        if compiled_depth is not None:
            _save_depth_png(compiled_depth, visuals / f"{model_name}-torch-compile.png")
        if accelerated_depth is not None:
            del accelerated_depth
        if original_depth is not None:
            del original_depth
        if compiled_depth is not None:
            del compiled_depth
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{model_name}] recorded", flush=True)

    results_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_report(out_dir, rows, args.platform, args.long_edge, requested_h, requested_w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
