#!/usr/bin/env python3
"""Benchmark FP32 and INT8 depth providers on NVIDIA TensorRT and AMD MIGraphX."""

from __future__ import annotations

import argparse
import csv
import gc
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

DEFAULT_OUT_DIR = ROOT / "docs" / "evidence" / "20261210-depth-int8"
DEFAULT_CACHE_DIR = ROOT / "outputs" / "depth-int8-cache"
DEFAULT_LONG_EDGES = (512, 508)
BACKENDS = {"nvidia": "tensorrt_native", "amd": "migraphx_rocm"}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def summarize_ms(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    mean = float(statistics.mean(values))
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": float(statistics.median(values)),
        "p90_ms": float(percentile(values, 0.9)),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
        "fps": float(1000.0 / mean) if mean > 0 else 0.0,
    }


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def requested_size(long_edge: int) -> tuple[int, int]:
    width = max(1, int(long_edge))
    height = max(1, round(width * 294.0 / 518.0))
    return height, width


def actual_input_size(provider: Any) -> list[int] | None:
    candidates = [
        getattr(provider, "onnx_path", None),
        getattr(provider, "engine_path", None),
        getattr(provider, "graph_path", None),
    ]
    pattern = re.compile(r"(\d+)x(\d+)")
    for candidate in candidates:
        if candidate is None:
            continue
        match = pattern.search(Path(candidate).name)
        if match:
            height, width = int(match.group(1)), int(match.group(2))
            return [height, width]
    preprocessor = getattr(provider, "preprocessor", None)
    fixed = getattr(preprocessor, "fixed_input_size", None)
    if fixed:
        return [int(fixed[0]), int(fixed[1])]
    return None


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def environment_report(platform: str) -> dict[str, Any]:
    import torch

    report: dict[str, Any] = {
        "platform": platform,
        "python": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if platform == "nvidia":
        try:
            import tensorrt as trt

            report["tensorrt"] = trt.__version__
        except Exception as exc:  # noqa: BLE001 - report optional accelerator packages
            report["tensorrt"] = f"unavailable: {type(exc).__name__}: {exc}"
    else:
        try:
            import migraphx as mx

            report["migraphx"] = getattr(mx, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001 - report optional accelerator packages
            report["migraphx"] = f"unavailable: {type(exc).__name__}: {exc}"
    return report


def _provider_for(
    *,
    platform: str,
    model_name: str,
    precision: str,
    long_edge: int,
    cache_dir: Path,
    samples_dir: Path,
):
    from stereo_runtime.depth_provider import DepthProviderConfig, create_depth_provider
    from stereo_runtime.model_artifacts import artifact_paths_for_model
    from stereo_runtime.model_registry import ModelRegistry

    spec = ModelRegistry.default().get(model_name)
    patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
    explicit_paths: dict[str, Path] = {}
    if platform == "nvidia" and precision in {"fp16", "fp8"}:
        height, width = requested_size(long_edge)
        paths = artifact_paths_for_model(
            spec.name,
            cache_dir=cache_dir,
            export_height=height,
            export_width=width,
        )
        # select_existing_trt() can fall back to another cached dtype. Quantized
        # benchmarks must pin the requested engine filename.
        onnx_path = paths.onnx_fp32_path if paths.onnx_fp32_path.is_file() else paths.onnx_fp16_path
        if onnx_path.is_file():
            explicit_paths = {
                "onnx_path": onnx_path,
                "engine_path": paths.trt_path_for_precision(precision),
            }
    return create_depth_provider(
        DepthProviderConfig(
            backend=BACKENDS[platform],
            model_id=spec.model_id,
            model_name=spec.name,
            device="cuda",
            cache_dir=cache_dir,
            onnx_dtype="fp16" if precision == "fp16" else "fp32",
            precision=precision,
            calibration_dir=samples_dir,
            build_engine=True,
            force_rebuild=False,
            local_files_only=False,
            allow_pytorch_fallback=False,
            allow_precision_fallback=False,
            depth_resolution=int(long_edge),
            patch_size=patch_size,
            prefer_native_tensorrt=platform == "nvidia",
            prefer_tensorrt=platform == "nvidia",
            **explicit_paths,
        )
    )


def _artifact_path(provider: Any) -> Path | None:
    candidate = getattr(provider, "engine_path", None) or getattr(provider, "graph_path", None)
    return Path(candidate) if candidate is not None else None


def _save_depth_png(depth, path: Path) -> None:
    from stereo_runtime.io import save_depth

    save_depth(depth.detach().float(), path)


def _save_diff_png(reference, candidate, path: Path) -> None:
    import torch
    from PIL import Image

    candidate = candidate.detach().float()
    reference = reference.detach().float()
    if tuple(reference.shape) != tuple(candidate.shape):
        candidate = torch.nn.functional.interpolate(
            candidate, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )
    diff = (reference - candidate).abs().squeeze().clamp(0.0, 1.0)
    pixels = (diff * 255.0).to(torch.uint8).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="L").save(path)


def _save_rgb_png(rgb, path: Path) -> None:
    from stereo_runtime.io import save_rgb

    save_rgb(rgb.detach().float(), path)


def _run_precision(
    *,
    platform: str,
    model_name: str,
    precision: str,
    long_edge: int,
    rgb,
    cache_dir: Path,
    samples_dir: Path,
    warmup: int,
    iters: int,
):
    from stereo_runtime.depth_quantization import depth_image_stats

    provider = _provider_for(
        platform=platform,
        model_name=model_name,
        precision=precision,
        long_edge=long_edge,
        cache_dir=cache_dir,
        samples_dir=samples_dir,
    )
    run: dict[str, Any] = {
        "model": model_name,
        "backend": BACKENDS[platform],
        "precision": precision,
        "requested_long_edge": long_edge,
        "requested_height_width": list(requested_size(long_edge)),
        "status": "ok",
        "error": None,
    }
    setup_start = time.perf_counter()
    try:
        result = provider.predict_profile(rgb)
        _sync()
        run["setup_ms"] = (time.perf_counter() - setup_start) * 1000.0
        run["actual_input_size"] = actual_input_size(provider)
        run["output_shape"] = [int(value) for value in result.depth.shape]
        run["stats"] = depth_image_stats(result.depth).__dict__
        provider_report = getattr(provider, "info", None)
        run["provider"] = provider_report.to_report() if hasattr(provider_report, "to_report") else None
        run["artifact"] = str(_artifact_path(provider)) if _artifact_path(provider) else None
        for _ in range(max(0, warmup)):
            provider.predict_profile(rgb)
        _sync()
    except Exception as exc:  # noqa: BLE001 - benchmark records provider failures
        run["status"] = "failed"
        run["error"] = f"{type(exc).__name__}: {exc}"
        run["setup_ms"] = (time.perf_counter() - setup_start) * 1000.0
        return run, None, provider

    wall: list[float] = []
    model: list[float] = []
    preprocess: list[float] = []
    postprocess: list[float] = []
    last = None
    for _ in range(max(1, iters)):
        _sync()
        start = time.perf_counter()
        last = provider.predict_profile(rgb)
        _sync()
        wall.append((time.perf_counter() - start) * 1000.0)
        profile = last.to_report()
        model.append(float(profile["model_ms"]))
        preprocess.append(float(profile["preprocess_ms"]))
        postprocess.append(float(profile["postprocess_ms"]))
    run["timings"] = summarize_ms(wall)
    run["profile"] = {
        "model": summarize_ms(model),
        "preprocess": summarize_ms(preprocess),
        "postprocess": summarize_ms(postprocess),
    }
    run["stats"] = depth_image_stats(last.depth).__dict__
    return run, last.depth.detach(), provider


def _validation_for_output(
    *,
    label: str,
    quantized_run: dict[str, Any],
    reference_depth: Any,
    quantized_depth: Any,
    fp32_run: dict[str, Any],
):
    from stereo_runtime.depth_quantization import (
        DepthImageStats,
        compare_depth_maps,
        validation_report,
    )

    comparison = None
    if reference_depth is not None and quantized_depth is not None:
        comparison = compare_depth_maps(reference_depth, quantized_depth)
    fp32_fps = (fp32_run.get("timings") or {}).get("fps")
    quantized_fps = (quantized_run.get("timings") or {}).get("fps")
    stats_payload = quantized_run.get("stats") or {
        "finite": False,
        "nonfinite_count": 0,
        "zero_count": 0,
        "min_value": None,
        "max_value": None,
        "mean_value": None,
    }
    validation = validation_report(
        stats=DepthImageStats(**stats_payload),
        comparison=comparison,
        fp32_fps=fp32_fps,
        quantized_fps=quantized_fps,
    )
    validation["reason"] = (
        None
        if validation["accepted"]
        else f"{label} failed validity, quality, or performance gate"
    )
    return comparison, validation


def _cleanup_if_needed(cache_dir: Path, minimum_free_gb: float) -> None:
    if not cache_dir.is_dir() or minimum_free_gb <= 0:
        return
    free_gb = shutil.disk_usage(cache_dir).free / (1024 ** 3)
    if free_gb >= minimum_free_gb:
        return
    for child in cache_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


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


def run_platform(args) -> int:
    import torch
    from PIL import Image
    from stereo_runtime.depth_quantization import save_validation_sidecar
    from stereo_runtime.model_registry import ModelRegistry

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) / args.platform
    cache_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = Path(args.samples_dir)
    state_path = _state_path(out_dir, args.platform)
    state = _load_state(state_path)
    state["environment"] = environment_report(args.platform)
    state.setdefault("runs", {})

    specs = ModelRegistry.default().list()
    if args.models.strip().lower() != "all":
        wanted = {name.strip() for name in args.models.split(",") if name.strip()}
        specs = [spec for spec in specs if spec.name in wanted]
    requested_models = [spec.name for spec in specs]
    previous_models = list(state.get("planned_models", ())) if args.resume else []
    state["planned_models"] = list(dict.fromkeys([*previous_models, *requested_models]))
    requested_edges = [int(item) for item in args.long_edges.split(",") if item.strip()]
    previous_edges = list(state.get("long_edges", ())) if args.resume else []
    state["long_edges"] = list(dict.fromkeys([*previous_edges, *requested_edges]))
    _write_state(state_path, state)

    for spec in specs:
        for long_edge in requested_edges:
            key = f"{spec.name}|{long_edge}"
            previous = state["runs"].get(key, {})
            if args.resume and previous.get("status") == "ok":
                continue
            height, width = requested_size(long_edge)
            rgb = None
            source_path = out_dir / "visuals" / args.platform / "source_rgb.png"
            try:
                image = Image.open(samples_dir / "desktop.png").convert("RGB")
            except (OSError, ValueError):
                image = Image.open(samples_dir / "4K.jpg").convert("RGB")
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            rgb = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8)
            rgb = rgb.view(height, width, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
            _save_rgb_png(rgb, source_path)
            print(f"[quant] platform={args.platform} model={spec.name} long_edge={long_edge}", flush=True)

            fp32_run, fp32_depth, fp32_provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision="fp32",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            fp16_run, fp16_depth, fp16_provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision="fp16",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            fp8_run, fp8_depth, fp8_provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision="fp8",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            int8_run, int8_depth, int8_provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision="int8",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            _fp8_comparison, fp8_validation = _validation_for_output(
                label="FP8",
                quantized_run=fp8_run,
                reference_depth=fp32_depth,
                quantized_depth=fp8_depth,
                fp32_run=fp32_run,
            )
            _int8_comparison, validation = _validation_for_output(
                label="INT8",
                quantized_run=int8_run,
                reference_depth=fp32_depth,
                quantized_depth=int8_depth,
                fp32_run=fp32_run,
            )
            fp8_artifact = _artifact_path(fp8_provider) if fp8_provider is not None else None
            if fp8_artifact is not None:
                save_validation_sidecar(
                    Path(str(fp8_artifact) + ".validation.json"),
                    fp8_validation,
                )
            artifact = _artifact_path(int8_provider) if int8_provider is not None else None
            if artifact is not None:
                save_validation_sidecar(Path(str(artifact) + ".validation.json"), validation)
            model_visual_dir = out_dir / "visuals" / args.platform / slug(spec.name) / str(long_edge)
            if fp32_depth is not None:
                _save_depth_png(fp32_depth, model_visual_dir / "fp32_depth.png")
            if fp16_depth is not None:
                _save_depth_png(fp16_depth, model_visual_dir / "fp16_depth.png")
            if fp8_depth is not None:
                _save_depth_png(fp8_depth, model_visual_dir / "fp8_depth.png")
            if int8_depth is not None:
                _save_depth_png(int8_depth, model_visual_dir / "int8_depth.png")
            if fp32_depth is not None and fp8_depth is not None:
                _save_diff_png(fp32_depth, fp8_depth, model_visual_dir / "fp8_diff.png")
            if fp32_depth is not None and int8_depth is not None:
                _save_diff_png(fp32_depth, int8_depth, model_visual_dir / "int8_diff.png")

            state["runs"][key] = {
                "model": spec.name,
                "family": spec.family,
                "long_edge": long_edge,
                "fp32": fp32_run,
                "fp16": fp16_run,
                "fp8": fp8_run,
                "int8": int8_run,
                "fp8_validation": fp8_validation,
                "validation": validation,
            }
            _write_state(state_path, state)
            for provider in (fp32_provider, fp16_provider, fp8_provider, int8_provider):
                if provider is not None:
                    try:
                        provider.close()
                    except Exception:  # noqa: BLE001, S110 - preserve benchmark cleanup progress
                        pass
            del fp32_depth, fp16_depth, fp8_depth, int8_depth, rgb, image, resized
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _cleanup_if_needed(cache_dir, args.minimum_free_gb)
    _write_state(state_path, state)
    return 0


def backfill_fp16(args) -> int:
    """Add FP16 timing and validity evidence to existing FP32/INT8 runs."""
    import torch
    from PIL import Image

    out_dir = Path(args.out_dir)
    cache_dir_root = Path(args.cache_dir)
    samples_dir = Path(args.samples_dir)
    updated = 0
    platforms = (args.platform,) if args.platform else ("nvidia", "amd")
    for platform in platforms:
        state_path = _state_path(out_dir, platform)
        if not state_path.is_file():
            continue
        state = _load_state(state_path)
        state.setdefault("runs", {})
        state["environment"] = environment_report(platform)
        wanted = None if args.models.strip().lower() == "all" else {
            name.strip() for name in args.models.split(",") if name.strip()
        }
        for run in state["runs"].values():
            if wanted is not None and str(run.get("model")) not in wanted:
                continue
            if "fp16" in run:
                continue
            long_edge = int(run.get("long_edge") or 0)
            if long_edge <= 0:
                continue
            height, width = requested_size(long_edge)
            try:
                image = Image.open(samples_dir / "desktop.png").convert("RGB")
            except (OSError, ValueError):
                image = Image.open(samples_dir / "4K.jpg").convert("RGB")
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            rgb = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8)
            rgb = rgb.view(height, width, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
            print(f"[fp16] platform={platform} model={run.get('model')} long_edge={long_edge}", flush=True)
            fp16_run, fp16_depth, provider = _run_precision(
                platform=platform,
                model_name=str(run.get("model")),
                precision="fp16",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir_root / platform,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            run["fp16"] = fp16_run
            if fp16_depth is not None:
                _save_depth_png(
                    fp16_depth,
                    out_dir / "visuals" / platform / slug(str(run.get("model"))) / str(long_edge) / "fp16_depth.png",
                )
            _write_state(state_path, state)
            if provider is not None:
                try:
                    provider.close()
                except Exception:  # noqa: BLE001, S110 - preserve benchmark cleanup progress
                    pass
            del fp16_depth, rgb, image, resized
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _cleanup_if_needed(cache_dir_root / platform, args.minimum_free_gb)
            updated += 1
        _write_state(state_path, state)
    print(f"[fp16] updated {updated} existing runs", flush=True)
    return 0


def backfill_fp8(args) -> int:
    """Add FP8 timing, validation, and depth-map evidence to existing runs."""
    import torch
    from PIL import Image
    from stereo_runtime.depth_quantization import save_validation_sidecar

    out_dir = Path(args.out_dir)
    cache_dir_root = Path(args.cache_dir)
    samples_dir = Path(args.samples_dir)
    updated = 0
    platforms = (args.platform,) if args.platform else ("nvidia", "amd")
    for platform in platforms:
        state_path = _state_path(out_dir, platform)
        if not state_path.is_file():
            continue
        state = _load_state(state_path)
        state.setdefault("runs", {})
        state["environment"] = environment_report(platform)
        wanted = None if args.models.strip().lower() == "all" else {
            name.strip() for name in args.models.split(",") if name.strip()
        }
        for run in state["runs"].values():
            if wanted is not None and str(run.get("model")) not in wanted:
                continue
            if "fp8" in run:
                continue
            long_edge = int(run.get("long_edge") or 0)
            if long_edge <= 0:
                continue
            height, width = requested_size(long_edge)
            try:
                image = Image.open(samples_dir / "desktop.png").convert("RGB")
            except (OSError, ValueError):
                image = Image.open(samples_dir / "4K.jpg").convert("RGB")
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            rgb = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8)
            rgb = rgb.view(height, width, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
            print(f"[fp8] platform={platform} model={run.get('model')} long_edge={long_edge}", flush=True)
            fp32_run, fp32_depth, fp32_provider = _run_precision(
                platform=platform,
                model_name=str(run.get("model")),
                precision="fp32",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir_root / platform,
                samples_dir=samples_dir,
                warmup=0,
                iters=1,
            )
            fp8_run, fp8_depth, provider = _run_precision(
                platform=platform,
                model_name=str(run.get("model")),
                precision="fp8",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir_root / platform,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            _fp8_comparison, fp8_validation = _validation_for_output(
                label="FP8",
                quantized_run=fp8_run,
                reference_depth=fp32_depth,
                quantized_depth=fp8_depth,
                fp32_run=run.get("fp32") or fp32_run,
            )
            run["fp8"] = fp8_run
            run["fp8_validation"] = fp8_validation
            artifact = _artifact_path(provider) if provider is not None else None
            if artifact is not None:
                save_validation_sidecar(
                    Path(str(artifact) + ".validation.json"),
                    fp8_validation,
                )
            visual_dir = (
                out_dir
                / "visuals"
                / platform
                / slug(str(run.get("model")))
                / str(long_edge)
            )
            if fp8_depth is not None:
                _save_depth_png(fp8_depth, visual_dir / "fp8_depth.png")
            if fp32_depth is not None and fp8_depth is not None:
                _save_diff_png(fp32_depth, fp8_depth, visual_dir / "fp8_diff.png")
            _write_state(state_path, state)
            for active_provider in (fp32_provider, provider):
                if active_provider is not None:
                    try:
                        active_provider.close()
                    except Exception:  # noqa: BLE001, S110 - preserve benchmark cleanup progress
                        pass
            del fp32_depth, fp8_depth, rgb, image, resized
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _cleanup_if_needed(cache_dir_root / platform, args.minimum_free_gb)
            updated += 1
        _write_state(state_path, state)
    print(f"[fp8] updated {updated} existing runs", flush=True)
    return 0


def run_quantized_platform(args, precision: str) -> int:
    """Benchmark one quantized precision across the requested registry models."""
    import torch
    from PIL import Image
    from stereo_runtime.depth_quantization import save_validation_sidecar
    from stereo_runtime.model_registry import ModelRegistry

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) / args.platform
    cache_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = Path(args.samples_dir)
    state_path = _state_path(out_dir, args.platform)
    state = _load_state(state_path)
    state["environment"] = environment_report(args.platform)
    state.setdefault("runs", {})

    specs = ModelRegistry.default().list()
    if args.models.strip().lower() != "all":
        wanted = {name.strip() for name in args.models.split(",") if name.strip()}
        specs = [spec for spec in specs if spec.name in wanted]
    requested_models = [spec.name for spec in specs]
    state["planned_models"] = list(
        dict.fromkeys([*state.get("planned_models", ()), *requested_models])
    )
    requested_edges = [int(item) for item in args.long_edges.split(",") if item.strip()]
    state["long_edges"] = list(dict.fromkeys([*state.get("long_edges", ()), *requested_edges]))
    _write_state(state_path, state)

    for spec in specs:
        for long_edge in requested_edges:
            key = f"{spec.name}|{long_edge}"
            previous = state["runs"].get(key, {})
            if args.resume and previous.get(f"{precision}_validation") is not None:
                continue
            height, width = requested_size(long_edge)
            try:
                image = Image.open(samples_dir / "desktop.png").convert("RGB")
            except (OSError, ValueError):
                image = Image.open(samples_dir / "4K.jpg").convert("RGB")
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            rgb = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8)
            rgb = rgb.view(height, width, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
            print(
                f"[{precision}] platform={args.platform} model={spec.name} long_edge={long_edge}",
                flush=True,
            )
            fp32_run, fp32_depth, fp32_provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision="fp32",
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=0,
                iters=1,
            )
            quantized_run, quantized_depth, provider = _run_precision(
                platform=args.platform,
                model_name=spec.name,
                precision=precision,
                long_edge=long_edge,
                rgb=rgb,
                cache_dir=cache_dir,
                samples_dir=samples_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            _comparison, validation = _validation_for_output(
                label=precision.upper(),
                quantized_run=quantized_run,
                reference_depth=fp32_depth,
                quantized_depth=quantized_depth,
                fp32_run=previous.get("fp32") or fp32_run,
            )
            artifact = _artifact_path(provider) if provider is not None else None
            if artifact is not None:
                save_validation_sidecar(
                    Path(str(artifact) + ".validation.json"),
                    validation,
                )
            visual_dir = out_dir / "visuals" / args.platform / slug(spec.name) / str(long_edge)
            if fp32_depth is not None:
                _save_depth_png(fp32_depth, visual_dir / "fp32_depth.png")
            if quantized_depth is not None:
                _save_depth_png(quantized_depth, visual_dir / f"{precision}_depth.png")
            if fp32_depth is not None and quantized_depth is not None:
                _save_diff_png(fp32_depth, quantized_depth, visual_dir / f"{precision}_diff.png")

            entry = dict(previous)
            entry.update({
                "model": spec.name,
                "family": spec.family,
                "long_edge": long_edge,
                "fp32": previous.get("fp32") or fp32_run,
                precision: quantized_run,
                f"{precision}_validation": validation,
            })
            state["runs"][key] = entry
            _write_state(state_path, state)
            for active_provider in (fp32_provider, provider):
                if active_provider is not None:
                    try:
                        active_provider.close()
                    except Exception:  # noqa: BLE001, S110 - preserve benchmark cleanup progress
                        pass
            del fp32_depth, quantized_depth, rgb, image, resized
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _cleanup_if_needed(cache_dir, args.minimum_free_gb)
    _write_state(state_path, state)
    return 0


def _flatten_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in state.get("runs", {}).values():
        fp32 = run.get("fp32", {})
        fp16 = run.get("fp16", {})
        fp8 = run.get("fp8", {})
        int8 = run.get("int8", {})
        fp8_validation = run.get("fp8_validation", {})
        fp8_comparison = fp8_validation.get("comparison") or {}
        validation = run.get("int8_validation") or run.get("validation") or {}
        comparison = validation.get("comparison") or {}
        int8_stats = int8.get("stats") or {}
        fp8_stats = fp8.get("stats") or {}
        fp16_stats = fp16.get("stats") or {}
        fp32_stats = fp32.get("stats") or {}
        rows.append({
            "model": run.get("model"),
            "family": run.get("family"),
            "long_edge": run.get("long_edge"),
            "fp32_status": fp32.get("status"),
            "fp16_status": fp16.get("status"),
            "fp8_status": fp8.get("status"),
            "int8_status": int8.get("status"),
            "fp32_fps": (fp32.get("timings") or {}).get("fps"),
            "fp16_fps": (fp16.get("timings") or {}).get("fps"),
            "fp8_fps": (fp8.get("timings") or {}).get("fps"),
            "int8_fps": (int8.get("timings") or {}).get("fps"),
            "fp32_ms": (fp32.get("timings") or {}).get("mean_ms"),
            "fp16_ms": (fp16.get("timings") or {}).get("mean_ms"),
            "fp8_ms": (fp8.get("timings") or {}).get("mean_ms"),
            "int8_ms": (int8.get("timings") or {}).get("mean_ms"),
            "actual_input": int8.get("actual_input_size") or fp8.get("actual_input_size") or fp16.get("actual_input_size") or fp32.get("actual_input_size"),
            "spearman": comparison.get("spearman"),
            "normalized_mae": comparison.get("normalized_mae"),
            "fp8_spearman": fp8_comparison.get("spearman"),
            "fp8_normalized_mae": fp8_comparison.get("normalized_mae"),
            "fp32_nonfinite_count": fp32_stats.get("nonfinite_count"),
            "fp16_nonfinite_count": fp16_stats.get("nonfinite_count"),
            "fp16_zero_count": fp16_stats.get("zero_count"),
            "fp8_nonfinite_count": fp8_stats.get("nonfinite_count"),
            "fp8_zero_count": fp8_stats.get("zero_count"),
            "int8_nonfinite_count": int8_stats.get("nonfinite_count"),
            "int8_zero_count": int8_stats.get("zero_count"),
            "fp8_validity_pass": fp8_validation.get("validity_pass"),
            "fp8_performance_pass": fp8_validation.get("performance_pass"),
            "fp8_accepted": fp8_validation.get("accepted"),
            "validity_pass": validation.get("validity_pass"),
            "performance_pass": validation.get("performance_pass"),
            "accepted": validation.get("accepted"),
            "int8_error": int8.get("error"),
            "fp8_error": fp8.get("error"),
            "fp16_error": fp16.get("error"),
            "fp32_error": fp32.get("error"),
        })
    return rows


def _fmt(value: Any, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _speed_ratio(numerator: Any, denominator: Any) -> str:
    if numerator is None or denominator is None or float(denominator) <= 0.0:
        return "n/a"
    return f"{float(numerator) / float(denominator):.2f}x"


def merge_reports(args) -> int:
    from PIL import Image, ImageDraw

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
        for row in _flatten_state(state):
            row["platform"] = state["_platform"]
            rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"states": states, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    fieldnames = list(rows[0]) if rows else ["model", "platform"]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    accepted = sum(1 for row in rows if row.get("accepted"))
    accepted_fp8 = sum(1 for row in rows if row.get("fp8_accepted"))
    validity_passed = sum(1 for row in rows if row.get("validity_pass") is True)
    fp8_validity_passed = sum(1 for row in rows if row.get("fp8_validity_pass") is True)
    int8_evaluated = sum(1 for row in rows if row.get("int8_fps") is not None)
    fp8_evaluated = sum(1 for row in rows if row.get("fp8_fps") is not None)
    fp16_evaluated = sum(1 for row in rows if row.get("fp16_fps") is not None)
    fp16_validity_passed = sum(
        1
        for row in rows
        if row.get("fp16_nonfinite_count") == 0 and row.get("fp16_zero_count") == 0 and row.get("fp16_fps") is not None
    )
    max_nonfinite = max((int(row.get("int8_nonfinite_count") or 0) for row in rows), default=0)
    max_zeros = max((int(row.get("int8_zero_count") or 0) for row in rows), default=0)
    max_fp8_nonfinite = max((int(row.get("fp8_nonfinite_count") or 0) for row in rows), default=0)
    max_fp8_zeros = max((int(row.get("fp8_zero_count") or 0) for row in rows), default=0)
    max_fp16_nonfinite = max((int(row.get("fp16_nonfinite_count") or 0) for row in rows), default=0)
    max_fp16_zeros = max((int(row.get("fp16_zero_count") or 0) for row in rows), default=0)
    expected_pairs = sum(
        len(state.get("planned_models", ())) * len(state.get("long_edges", ()))
        if state.get("planned_models")
        else len(state.get("runs", {}))
        for state in states
    )
    platform_coverage: dict[str, dict[str, int]] = {}
    for state in states:
        platform = state["_platform"]
        planned = (
            len(state.get("planned_models", ())) * len(state.get("long_edges", ()))
            if state.get("planned_models")
            else len(state.get("runs", {}))
        )
        platform_rows = [row for row in rows if row["platform"] == platform]
        platform_coverage[platform] = {
            "planned": planned,
            "evaluated": len(platform_rows),
            "pending": max(0, planned - len(platform_rows)),
            "fp8_accepted": sum(1 for row in platform_rows if row.get("fp8_accepted")),
            "int8_accepted": sum(1 for row in platform_rows if row.get("accepted")),
        }
    complete = (
        expected_pairs > 0
        and len(rows) >= expected_pairs
        and not any(state.get("run_status") == "partial" for state in states)
    )
    row_by_key = {
        (row["platform"], slug(str(row["model"])), row["long_edge"]): row for row in rows
    }

    def build_comparison_sheet(precision: str, output_name: str, label: str) -> bool:
        cards = []
        for platform in ("nvidia", "amd"):
            visual_root = out_dir / "visuals" / platform
            for quantized_path in sorted(visual_root.glob(f"*/*/{precision}_depth.png")):
                fp32_path = quantized_path.with_name("fp32_depth.png")
                if not fp32_path.is_file():
                    continue
                try:
                    fp32_image = Image.open(fp32_path).convert("RGB")
                    quantized_image = Image.open(quantized_path).convert("RGB")
                except OSError:
                    continue
                fp32_image.thumbnail((240, 136))
                quantized_image.thumbnail((240, 136))
                card = Image.new("RGB", (520, 190), "white")
                draw = ImageDraw.Draw(card)
                model_name = quantized_path.parent.parent.name
                long_edge = quantized_path.parent.name
                draw.text((6, 3), f"{platform}/{model_name}/{long_edge}", fill="black")
                draw.text((8, 20), "FP32", fill="black")
                draw.text((264, 20), label, fill="black")
                card.paste(fp32_image, (8, 36))
                card.paste(quantized_image, (264, 36))
                row = row_by_key.get((platform, model_name, int(long_edge)))
                if row is not None:
                    draw.text(
                        (8, 176),
                        (
                            f"FP32 {_fmt(row.get('fp32_fps'), 2)} FPS | "
                            f"{label} {_fmt(row.get(f'{precision}_fps'), 2)} FPS | "
                            f"Spearman {_fmt(row.get(f'{precision}_spearman'))} | "
                            f"NMAE {_fmt(row.get(f'{precision}_normalized_mae'))} | "
                            f"zeros {row.get(f'{precision}_zero_count')}"
                        ),
                        fill="black",
                    )
                cards.append(card)
        if not cards:
            return False
        columns = 2
        rows_count = math.ceil(len(cards) / columns)
        sheet = Image.new("RGB", (520 * columns, 190 * rows_count), "#dddddd")
        for index, card in enumerate(cards):
            sheet.paste(card, ((index % columns) * 520, (index // columns) * 190))
        sheet.save(out_dir / output_name, quality=90)
        return True

    fp8_sheet_available = build_comparison_sheet(
        "fp8",
        "fp8_depth_comparison_contact_sheet.jpg",
        "FP8",
    )
    int8_sheet_available = build_comparison_sheet(
        "int8",
        "depth_comparison_contact_sheet.jpg",
        "INT8",
    )

    lines = [
        "# FP8 and INT8 Depth Quantization Report",
        "",
        "FP32, FP16, FP8, and INT8 depth inference were compared at requested 16:9 long edges 512 and 508.",
        "Actual patch-aligned input sizes may differ and are recorded per row.",
        "",
        f"- Evaluated pairs: {len(rows)}",
        f"- Planned pairs: {expected_pairs}",
        f"- Pending/unreported pairs: {max(0, expected_pairs - len(rows))}",
        f"- Run status: {'complete' if complete else 'partial'}",
        "- Platform coverage: "
        + "; ".join(
            f"{platform} {coverage['evaluated']}/{coverage['planned']} pairs"
            for platform, coverage in platform_coverage.items()
        )
        + ".",
        f"- Accepted FP8 results: {accepted_fp8}",
        f"- Accepted INT8 results: {accepted}",
        f"- FP8 structural validity: {fp8_validity_passed}/{fp8_evaluated} evaluated finite with no zero values.",
        f"- INT8 structural validity: {validity_passed}/{int8_evaluated} evaluated finite with no zero values.",
        f"- FP16 validity: {fp16_validity_passed}/{fp16_evaluated} evaluated finite with no zero values.",
        f"- Maximum FP8 nonfinite samples: {max_fp8_nonfinite}; maximum zero samples: {max_fp8_zeros}.",
        f"- Maximum INT8 nonfinite samples: {max_nonfinite}; maximum zero samples: {max_zeros}.",
        f"- Maximum FP16 nonfinite samples: {max_fp16_nonfinite}; maximum zero samples: {max_fp16_zeros}.",
        "- Acceptance gate: any FPS improvement, Spearman >= 0.90, normalized MAE <= 0.10, no NaN/Inf/zero depth.",
        "- AMD INT8 uses offline ONNX Runtime QLinearConv quantization on a true FP32 source; attention/MatMul layers stay float32 and are validated against FP32 before acceptance.",
        "- AMD FP8 uses MIGraphX `quantize_fp8` from the true FP32 source. Builds that fail the depth-quality gate are rejected rather than reported as valid.",
        "- TensorRT FP16 builds allow TF32 for layers that cannot remain safely in FP16.",
        "- Final normalized depth is finite and clamped to a strictly positive minimum, eliminating zero-valued far-plane samples.",
        "- Per-pair evidence: `visuals/<platform>/<model>/<long_edge>/fp32_depth.png`, `fp16_depth.png`, `fp8_depth.png`, `fp8_diff.png`, `int8_depth.png`, and `int8_diff.png`.",
        "",
        "## Coverage and limitations",
        "",
    ]
    for platform, coverage in platform_coverage.items():
        lines.append(
            f"- {platform}: {coverage['evaluated']}/{coverage['planned']} planned pairs evaluated; "
            f"{coverage['fp8_accepted']} FP8 and {coverage['int8_accepted']} INT8 results accepted."
        )
    lines.extend([
        (
            "- The AMD INT8 implementation is model-generic: every Conv-based registry model uses the "
            "same true-FP32 QLinearConv path, while attention and MatMul remain floating point."
        ),
    ])
    pending = max(0, expected_pairs - len(rows))
    if pending:
        lines.append(
            f"- Full registry validation is incomplete: {pending} planned pairs have no end-to-end "
            "quality result yet. Unlisted models must not be assumed correct until their builds pass the "
            "same finite/zero/quality/performance gate."
        )
    lines.extend([
        (
            "- The provider self-check compares the first accelerated result against true FP16, rejects "
            "nonfinite, zero-valued, or quality-regressing output, and permanently falls back to FP16."
        ),
        "",
        "## Environments",
        "",
        "| Platform | GPU | Torch | Accelerator runtime |",
        "|---|---|---|---|",
    ])
    for state in states:
        env = state.get("environment", {})
        runtime = env.get("tensorrt") if state["_platform"] == "nvidia" else env.get("migraphx")
        lines.append(f"| {state['_platform']} | {env.get('gpu')} | {env.get('torch')} | {runtime} |")
    lines.extend([
        "",
        "## Performance",
        "",
        "| Platform | Model | Long edge | Actual input | FP32 FPS | FP16 FPS | FP8 FPS | INT8 FPS | FP8/FP32 | FP8/FP16 | INT8/FP32 | INT8/FP16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['platform']} | {row['model']} | {row['long_edge']} | {row.get('actual_input')} | "
            f"{_fmt(row.get('fp32_fps'), 2)} | {_fmt(row.get('fp16_fps'), 2)} | "
            f"{_fmt(row.get('fp8_fps'), 2)} | {_fmt(row.get('int8_fps'), 2)} | "
            f"{_speed_ratio(row.get('fp8_fps'), row.get('fp32_fps'))} | "
            f"{_speed_ratio(row.get('fp8_fps'), row.get('fp16_fps'))} | "
            f"{_speed_ratio(row.get('int8_fps'), row.get('fp32_fps'))} | "
            f"{_speed_ratio(row.get('int8_fps'), row.get('fp16_fps'))} |"
        )
    lines.extend([
        "",
        "## Quality and validity",
        "",
        "| Platform | Model | Long edge | FP8 Spearman | FP8 NMAE | FP8 NaN/Inf | FP8 Zeros | FP8 Valid | FP8 Accepted | INT8 Spearman | INT8 NMAE | INT8 NaN/Inf | INT8 Zeros | INT8 Valid | INT8 Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|:---:|:---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['platform']} | {row['model']} | {row['long_edge']} | "
            f"{_fmt(row.get('fp8_spearman'))} | {_fmt(row.get('fp8_normalized_mae'))} | "
            f"{row.get('fp8_nonfinite_count')} | {row.get('fp8_zero_count')} | "
            f"{row.get('fp8_validity_pass')} | {row.get('fp8_accepted')} | "
            f"{_fmt(row.get('spearman'))} | {_fmt(row.get('normalized_mae'))} | "
            f"{row.get('int8_nonfinite_count')} | {row.get('int8_zero_count')} | "
            f"{row.get('validity_pass')} | {row.get('accepted')} |"
        )
    if fp8_sheet_available:
        lines.extend([
            "",
            "## FP8 depth map comparison",
            "",
            "![FP32 versus FP8 depth maps](fp8_depth_comparison_contact_sheet.jpg)",
        ])
    if int8_sheet_available:
        lines.extend([
            "",
            "## INT8 depth map comparison",
            "",
            "![FP32 versus INT8 depth maps](depth_comparison_contact_sheet.jpg)",
        ])
    gui_evidence = out_dir / "gui_precision_dropdown.png"
    if gui_evidence.is_file():
        lines.extend([
            "",
            "## GUI precision selector",
            "",
            "![Precision dropdown](gui_precision_dropdown.png)",
        ])
        gui_fp8_evidence = out_dir / "gui_precision_fp8_selected.png"
        if gui_fp8_evidence.is_file():
            lines.extend([
                "",
                "![FP8 selected with platform acceleration enabled](gui_precision_fp8_selected.png)",
            ])
    openxr_evidence = out_dir / "openxr_validation_live.json"
    if openxr_evidence.is_file():
        try:
            openxr = json.loads(openxr_evidence.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            openxr = None
        if isinstance(openxr, dict):
            summary = {
                "backend": openxr.get("backend"),
                "profile": openxr.get("profile"),
                "mode": openxr.get("mode"),
                "rc": openxr.get("rc"),
                "gpu": openxr.get("gpu"),
                "elapsed_seconds": openxr.get("elapsed"),
                "captures": len(openxr.get("captures", ())),
                "presents": len(openxr.get("presents", ())),
                "observations": len(openxr.get("observations", ())),
                "scenario_errors": len(openxr.get("scenario_errors", ())),
                "missing_media": len(openxr.get("missing_media_paths", ())),
            }
            (out_dir / "openxr_validation_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            lines.extend([
                "",
                "## OpenXR live validation",
                "",
                f"- Backend/profile: `{openxr.get('backend', 'unknown')}` / `{openxr.get('profile', 'unknown')}`.",
                f"- Return code: {openxr.get('rc', 'unknown')}.",
                (
                    f"- Captures/presents/observations: {len(openxr.get('captures', ()))} / "
                    f"{len(openxr.get('presents', ()))} / {len(openxr.get('observations', ()))}."
                ),
                (
                    f"- Scenario errors/missing media: {len(openxr.get('scenario_errors', ()))} / "
                    f"{len(openxr.get('missing_media_paths', ()))}."
                ),
                "- Sanitized evidence: `openxr_validation_summary.json`.",
            ])
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["nvidia", "amd"])
    parser.add_argument("--models", default="all", help="'all' or comma-separated registry model names")
    parser.add_argument("--long-edges", default="512,508")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--samples-dir", default=str(ROOT / "samples"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--backfill-fp16", action="store_true")
    parser.add_argument("--backfill-fp8", action="store_true")
    parser.add_argument("--quantized-only", choices=["fp8", "int8"])
    parser.add_argument("--minimum-free-gb", type=float, default=20.0)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        return merge_reports(args)
    if args.backfill_fp16:
        return backfill_fp16(args)
    if args.backfill_fp8:
        return backfill_fp8(args)
    if args.quantized_only:
        return run_quantized_platform(args, args.quantized_only)
    if not args.platform:
        parser.error("--platform is required unless --merge is used")
    return run_platform(args)


if __name__ == "__main__":
    raise SystemExit(main())
