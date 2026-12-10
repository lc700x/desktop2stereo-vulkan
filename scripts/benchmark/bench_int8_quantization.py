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
    from stereo_runtime.model_registry import ModelRegistry

    spec = ModelRegistry.default().get(model_name)
    patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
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
    from stereo_runtime.depth_quantization import compare_depth_maps, save_validation_sidecar, validation_report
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
    long_edges = [int(item) for item in args.long_edges.split(",") if item.strip()]
    state["planned_models"] = [spec.name for spec in specs]
    state["long_edges"] = long_edges
    _write_state(state_path, state)

    for spec in specs:
        for long_edge in long_edges:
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
            print(f"[int8] platform={args.platform} model={spec.name} long_edge={long_edge}", flush=True)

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
            comparison = None
            if fp32_depth is not None and int8_depth is not None:
                comparison = compare_depth_maps(fp32_depth, int8_depth)
            fp32_fps = (fp32_run.get("timings") or {}).get("fps")
            int8_fps = (int8_run.get("timings") or {}).get("fps")
            int8_stats = int8_run.get("stats")
            from stereo_runtime.depth_quantization import DepthImageStats

            stats = DepthImageStats(**(int8_stats or {"finite": False, "nonfinite_count": 0, "zero_count": 0, "min_value": None, "max_value": None, "mean_value": None}))
            validation = validation_report(
                stats=stats,
                comparison=comparison,
                fp32_fps=fp32_fps,
                int8_fps=int8_fps,
            )
            validation["reason"] = None if validation["accepted"] else "INT8 failed validity, quality, or performance gate"
            artifact = _artifact_path(int8_provider) if int8_provider is not None else None
            if artifact is not None:
                save_validation_sidecar(Path(str(artifact) + ".validation.json"), validation)
            model_visual_dir = out_dir / "visuals" / args.platform / slug(spec.name) / str(long_edge)
            if fp32_depth is not None:
                _save_depth_png(fp32_depth, model_visual_dir / "fp32_depth.png")
            if int8_depth is not None:
                _save_depth_png(int8_depth, model_visual_dir / "int8_depth.png")
            if fp32_depth is not None and int8_depth is not None:
                _save_diff_png(fp32_depth, int8_depth, model_visual_dir / "int8_diff.png")

            state["runs"][key] = {
                "model": spec.name,
                "family": spec.family,
                "long_edge": long_edge,
                "fp32": fp32_run,
                "int8": int8_run,
                "validation": validation,
            }
            _write_state(state_path, state)
            for provider in (fp32_provider, int8_provider):
                if provider is not None:
                    try:
                        provider.close()
                    except Exception:  # noqa: BLE001, S110 - preserve benchmark cleanup progress
                        pass
            del fp32_depth, int8_depth, rgb, image, resized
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
        int8 = run.get("int8", {})
        validation = run.get("validation", {})
        comparison = validation.get("comparison") or {}
        rows.append({
            "model": run.get("model"),
            "family": run.get("family"),
            "long_edge": run.get("long_edge"),
            "fp32_status": fp32.get("status"),
            "int8_status": int8.get("status"),
            "fp32_fps": (fp32.get("timings") or {}).get("fps"),
            "int8_fps": (int8.get("timings") or {}).get("fps"),
            "fp32_ms": (fp32.get("timings") or {}).get("mean_ms"),
            "int8_ms": (int8.get("timings") or {}).get("mean_ms"),
            "actual_input": int8.get("actual_input_size"),
            "spearman": comparison.get("spearman"),
            "normalized_mae": comparison.get("normalized_mae"),
            "validity_pass": validation.get("validity_pass"),
            "performance_pass": validation.get("performance_pass"),
            "accepted": validation.get("accepted"),
            "int8_error": int8.get("error"),
            "fp32_error": fp32.get("error"),
        })
    return rows


def _fmt(value: Any, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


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
    (out_dir / "results.json").write_text(json.dumps({"states": states, "rows": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fieldnames = list(rows[0]) if rows else ["model", "platform"]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    accepted = sum(1 for row in rows if row.get("accepted"))
    expected_pairs = sum(
        len(state.get("planned_models", ())) * len(state.get("long_edges", ()))
        if state.get("planned_models")
        else len(state.get("runs", {}))
        for state in states
    )
    lines = [
        "# INT8 Depth Quantization Report",
        "",
        "FP32 and INT8 depth inference were compared at requested 16:9 long edges 512 and 508.",
        "Actual patch-aligned input sizes may differ and are recorded per row.",
        "",
        f"- Evaluated pairs: {len(rows)}",
        f"- Planned pairs: {expected_pairs}",
        f"- Pending/unreported pairs: {max(0, expected_pairs - len(rows))}",
        f"- Accepted INT8 results: {accepted}",
        "- Acceptance gate: any FPS improvement, Spearman >= 0.90, normalized MAE <= 0.10, no NaN/Inf/zero depth.",
        "",
        "| Platform | Model | Long edge | Actual input | FP32 FPS | INT8 FPS | Spearman | NMAE | Valid | Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['platform']} | {row['model']} | {row['long_edge']} | {row.get('actual_input')} | "
            f"{_fmt(row.get('fp32_fps'), 2)} | {_fmt(row.get('int8_fps'), 2)} | "
            f"{_fmt(row.get('spearman'))} | {_fmt(row.get('normalized_mae'))} | "
            f"{row.get('validity_pass')} | {row.get('accepted')} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build one compact contact sheet from available INT8 maps.
    cards = []
    for platform in ("nvidia", "amd"):
        visual_root = out_dir / "visuals" / platform
        for path in sorted(visual_root.glob("*/*/int8_depth.png")):
            try:
                image = Image.open(path).convert("RGB")
            except OSError:
                continue
            image.thumbnail((256, 144))
            card = Image.new("RGB", (272, 184), "white")
            card.paste(image, ((272 - image.width) // 2, 18))
            ImageDraw.Draw(card).text((6, 2), f"{platform}/{path.parent.parent.name}/{path.parent.name}", fill="black")
            cards.append(card)
    if cards:
        columns = 4
        rows_count = math.ceil(len(cards) / columns)
        sheet = Image.new("RGB", (272 * columns, 184 * rows_count), "#dddddd")
        for index, card in enumerate(cards):
            sheet.paste(card, ((index % columns) * 272, (index // columns) * 184))
        sheet.save(out_dir / "int8_depth_contact_sheet.jpg", quality=90)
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
    parser.add_argument("--minimum-free-gb", type=float, default=20.0)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        return merge_reports(args)
    if not args.platform:
        parser.error("--platform is required unless --merge is used")
    return run_platform(args)


if __name__ == "__main__":
    raise SystemExit(main())
