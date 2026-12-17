"""Compare full-precision and quality-gated Core ML depth artifacts."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "desktop2stereo"))

DEFAULT_MODELS = [
    "DepthPro2-S",
    "DepthPro2-B",
    "DepthPro2-L",
    "DepthPro2-H",
    "MoGe3-L",
    "MoGe3-G",
    "FlashDepth-S",
    "FlashDepth-L",
    "FlashDepth-Full",
]
DEFAULT_CACHE_DIRS = [
    ROOT / "models",
    ROOT / "src" / "desktop2stereo" / "models",
]
MODEL_RESOLUTIONS = {
    "DepthPro2-S": 512,
    "DepthPro2-B": 512,
    "DepthPro2-L": 512,
    "DepthPro2-H": 512,
    "MoGe3-L": 518,
    "MoGe3-G": 518,
    "FlashDepth-S": 518,
    "FlashDepth-L": 518,
    "FlashDepth-Full": 518,
}


def _portable_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return resolved.name


def _artifact_name(model: str, resolution: int) -> str:
    height = 288 if model.startswith("DepthPro2-") else 294
    return f"model_fp32_{height}x{resolution}.mlpackage"


def _locate_package(model: str, resolution: int, cache_dirs: list[Path]) -> Path | None:
    artifact = _artifact_name(model, resolution)
    for cache_dir in cache_dirs:
        path = cache_dir / "coreml" / model / artifact
        if path.is_dir():
            return path
    return None


def _load_rgb(path: Path, width: int, height: int):
    import cv2

    if path.suffix.casefold() in {".mp4", ".mov", ".m4v", ".avi", ".mkv"}:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"could not open video: {path}")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"could not decode the first frame from {path}")
        finally:
            capture.release()
    else:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"could not read media: {path}")
    frame = cv2.resize(frame, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _model_input(rgb, model: str, resolution: int):
    import cv2
    import numpy as np
    from stereo_runtime.depth_provider import (
        _model_input_size_for_model,
        _normalization_tensors_for_model,
    )
    from stereo_runtime.model_registry import FAMILY_INPUT_MULTIPLE, ModelRegistry

    spec = ModelRegistry.default().get(model)
    height, width = rgb.shape[:2]
    input_height, input_width = _model_input_size_for_model(
        height,
        width,
        resolution,
        FAMILY_INPUT_MULTIPLE.get(spec.family, 14),
        spec.model_id,
    )
    resized = cv2.resize(
        rgb,
        (int(input_width), int(input_height)),
        interpolation=cv2.INTER_LINEAR,
    )
    value = resized.astype(np.float32) / 255.0
    value = np.ascontiguousarray(value.transpose(2, 0, 1)[None])
    mean, std = _normalization_tensors_for_model(
        spec.model_id,
        "cpu",
        __import__("torch").float32,
    )
    mean_np = mean.numpy().reshape(1, 3, 1, 1)
    std_np = std.numpy().reshape(1, 3, 1, 1)
    return np.ascontiguousarray((value - mean_np) / std_np, dtype=np.float32)


def _benchmark(model, value, *, warmup: int, iterations: int):
    from stereo_runtime.providers.apple.coreml_quantization import first_depth_output

    for _ in range(max(0, int(warmup))):
        model.predict({"pixel_values": value})
    timings = []
    output = None
    for _ in range(max(1, int(iterations))):
        started = time.perf_counter()
        output = first_depth_output(model.predict({"pixel_values": value}))
        timings.append((time.perf_counter() - started) * 1000.0)
    return output, {
        "median_ms": float(statistics.median(timings)),
        "p90_ms": float(sorted(timings)[max(0, round((len(timings) - 1) * 0.9))]),
        "fps": float(1000.0 / max(statistics.median(timings), 1e-9)),
        "samples": len(timings),
    }


def _write_depth(path: Path, value, image) -> None:
    import cv2
    import numpy as np

    depth = np.asarray(value, dtype=np.float32)
    while depth.ndim > 2:
        depth = depth[0]
    finite = np.isfinite(depth)
    if not finite.all():
        raise RuntimeError(f"depth contains {int((~finite).sum())} non-finite values")
    low = float(depth.min())
    high = float(depth.max())
    normalized = (depth - low) / max(high - low, 1e-9)
    image[:] = cv2.applyColorMap(
        np.clip(normalized * 255.0, 0.0, 255.0).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    cv2.imwrite(str(path), image)


def _write_comparison(path: Path, baseline, quantized) -> None:
    import cv2
    import numpy as np

    baseline_image = np.empty(baseline.shape[-2:] + (3,), dtype=np.uint8)
    quantized_image = np.empty_like(baseline_image)
    _write_depth(path.with_name("baseline_depth.png"), baseline, baseline_image)
    _write_depth(path.with_name("quantized_depth.png"), quantized, quantized_image)
    difference = np.abs(
        _normalized_depth(baseline) - _normalized_depth(quantized)
    )
    difference_image = cv2.applyColorMap(
        np.clip(difference * 255.0, 0.0, 255.0).astype(np.uint8),
        cv2.COLORMAP_MAGMA,
    )
    cv2.imwrite(str(path.with_name("depth_difference.png")), difference_image)
    cv2.imwrite(str(path), cv2.hconcat([baseline_image, quantized_image, difference_image]))


def _normalized_depth(value):
    import numpy as np

    depth = np.asarray(value, dtype=np.float32)
    while depth.ndim > 2:
        depth = depth[0]
    low = float(depth.min())
    high = float(depth.max())
    return (depth - low) / max(high - low, 1e-9)


def _gate_reason(metrics: dict | None) -> str:
    if not metrics:
        return "no candidate result"
    reasons = []
    if not metrics.get("finite", False):
        reasons.append("non-finite output")
    if float(metrics.get("nonzero_ratio", 0.0)) <= 0.0:
        reasons.append("all-zero output")
    if float(metrics.get("dynamic_range", 0.0)) <= 1e-6:
        reasons.append("constant output")
    if float(metrics.get("normalized_rmse", math.inf)) > 0.03:
        reasons.append("normalized RMSE > 0.03")
    if float(metrics.get("normalized_p95_abs_error", math.inf)) > 0.06:
        reasons.append("normalized P95 > 0.06")
    if float(metrics.get("correlation", 0.0)) < 0.995:
        reasons.append("correlation < 0.995")
    if float(metrics.get("temporal_delta_ratio", math.inf)) > 1.25:
        reasons.append("temporal delta ratio > 1.25")
    if float(metrics.get("median_ms", math.inf)) > float(
        metrics.get("reference_median_ms", 0.0)
    ) * 1.05:
        reasons.append("latency > 1.05x FP32")
    if metrics.get("profile", "").startswith("int8-w8a8") and not metrics.get(
        "w8a8_verified",
        False,
    ):
        reasons.append("W8A8 graph not verified")
    return ", ".join(reasons) if reasons else "pass"


def _report(output_root: Path, rows: list[dict]) -> None:
    (output_root / "report.json").write_text(
        json.dumps(
            {
                "environment": {
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "python": platform.python_version(),
                },
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# macOS Core ML Quantization",
        "",
        "Inputs use 288×512 for DepthPro2 and 294×518 for the 14-pixel aligned families.",
        "",
        (
            "| Model | Status | Profile | FP32 ms/FPS | Quantized ms/FPS | Speedup | "
            "Norm. RMSE | Norm. P95 | Correlation | A8 q/dq | W8 dequant | Finite | "
            "Nonzero | W8A8 trial | Selection gate |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for row in rows:
        reference = row.get("reference") or {}
        quantized = row.get("quantized") or {}
        quality = row.get("quality") or {}
        candidate = row.get("candidate_metrics") or {}
        w8a8_trial = next(
            (
                trial
                for trial in row.get("candidate_trials", [])
                if str(trial.get("profile", "")).startswith("int8-w8a8")
            ),
            None,
        )
        if str(row.get("profile", "")).startswith("int8-w8a8"):
            w8a8_status = "selected"
        elif w8a8_trial and w8a8_trial.get("quality_pass"):
            w8a8_status = "quality pass, slower"
        elif w8a8_trial and w8a8_trial.get("failure_reason"):
            failure_reason = str(w8a8_trial["failure_reason"])
            if len(failure_reason) > 90:
                failure_reason = failure_reason[:87] + "..."
            w8a8_status = f"rejected: {failure_reason}"
        elif w8a8_trial:
            w8a8_status = "rejected: quality/performance gate"
        else:
            w8a8_status = "safety skipped"
        lines.append(
            f"| {row['model']} | {row['status']} | {row.get('profile') or '-'} | "
            f"{reference.get('median_ms', 0):.1f}/{reference.get('fps', 0):.1f} | "
            f"{quantized.get('median_ms', 0):.1f}/{quantized.get('fps', 0):.1f} | "
            f"{row.get('speedup', 0):.3f}x | "
            f"{quality.get('normalized_rmse', 0):.4f} | "
            f"{quality.get('normalized_p95_abs_error', 0):.4f} | "
            f"{quality.get('correlation', 0):.5f} | "
            f"{candidate.get('activation_quantize_ops', 0)}/"
            f"{candidate.get('activation_dequantize_ops', 0)} | "
            f"{candidate.get('weight_dequantize_ops', 0)} | "
            f"{row.get('finite')} | {row.get('nonzero_ratio', 0):.4f} | "
            f"{w8a8_status} | {row.get('gate_reason') or '-'} |"
        )
    lines.extend(
        [
            "",
            (
                "A non-finite, all-zero, constant, or quality-gated candidate is rejected. "
                "A rejected row keeps the full-precision model active. The gate uses "
                "deterministic calibration samples; the numeric quality columns and "
                "depth maps use the media frame."
            ),
            (
                "W8A8 is attempted first. If Core ML cannot build a mixed-precision-safe "
                "activation graph, fails the depth/temporal/performance gates, or exceeds "
                "the bounded calibration budget, the selector uses verified INT8 "
                "weight-only compression instead."
            ),
            "",
            "## Depth Maps",
            "",
        ]
    )
    for row in rows:
        if row.get("comparison"):
            lines.append(f"- [{row['model']}]({row['comparison']})")
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--cache-dirs", nargs="+", type=Path, default=DEFAULT_CACHE_DIRS)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "macos_coreml_quantization")
    parser.add_argument("--compute-unit", choices=["gpu", "ane", "all"], default="gpu")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=[
            "int8-w8a8",
            "int8-w8a8-full",
            "int8-linear-per-channel",
            "pal8-uniform-group32",
            "pal6-uniform-group32",
            "pal4-uniform-group32",
        ],
        default=["int8-w8a8", "int8-linear-per-channel"],
    )
    parser.add_argument("--force-quantization", action="store_true")
    parser.add_argument("--keep-candidates", action="store_true")
    args = parser.parse_args()

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Core ML quantization validation requires Apple Silicon macOS")
    import numpy as np

    media = args.media.expanduser().resolve(strict=True)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rgb = _load_rgb(media, args.width, args.height)
    rows = []

    from stereo_runtime.providers.apple.coreml_quantization import (
        compare_depth_outputs,
        inspect_depth_output,
        load_coreml_model,
        load_quantization_report,
        quantized_output_root,
        select_quantized_coreml_model,
    )

    for model_name in args.models:
        resolution = MODEL_RESOLUTIONS.get(model_name, 518)
        row = {
            "model": model_name,
            "resolution": resolution,
            "status": "failed",
        }
        rows.append(row)
        quantized_root = None
        print(f"[quant] {model_name} {_artifact_name(model_name, resolution)}", flush=True)
        try:
            package = _locate_package(model_name, resolution, [path.resolve() for path in args.cache_dirs])
            if package is None:
                raise FileNotFoundError(
                    f"missing {_artifact_name(model_name, resolution)} in configured cache dirs"
                )
            row["reference_package"] = str(package.relative_to(ROOT))
            quantized_root = quantized_output_root(package)
            input_value = _model_input(rgb, model_name, resolution)
            temporal_probe = input_value.copy()
            temporal_probe[:, :, 1:, :] += 0.01
            selection_inputs = [
                {"pixel_values": input_value},
                {"pixel_values": np.ascontiguousarray(temporal_probe, dtype=np.float32)},
            ]
            selection = select_quantized_coreml_model(
                package,
                inputs=selection_inputs,
                compute_unit=args.compute_unit,
                target_fps=args.target_fps,
                profiles=args.profiles,
                force=args.force_quantization,
                keep_candidates=True,
            )
            reference_model = load_coreml_model(package, args.compute_unit)
            reference_output, reference_timing = _benchmark(
                reference_model,
                input_value,
                warmup=args.warmup,
                iterations=args.iterations,
            )
            del reference_model
            gc.collect()
            row["reference"] = reference_timing
            candidate_report = load_quantization_report(package)
            trials = (candidate_report or {}).get("trials") or []
            row["candidate_trials"] = []
            for trial in trials:
                trial_row = dict(trial)
                if trial_row.get("package_path"):
                    trial_row["package_path"] = _portable_path(
                        trial_row["package_path"]
                    )
                row["candidate_trials"].append(trial_row)
            candidate_metrics = (
                (candidate_report or {}).get("selected")
                if selection is not None
                else trials[0] if trials else None
            )
            if candidate_metrics:
                candidate_metrics = dict(candidate_metrics)
                raw_candidate_path = Path(candidate_metrics["package_path"])
                candidate_metrics["package_path"] = _portable_path(raw_candidate_path)
                row["profile"] = candidate_metrics["profile"]
                row["candidate_metrics"] = candidate_metrics
                row["gate_reason"] = _gate_reason(candidate_metrics)
            candidate_path = (
                Path(selection.package_path)
                if selection is not None
                else raw_candidate_path
                if candidate_metrics
                else None
            )
            if candidate_path is None or not candidate_path.is_dir():
                row["status"] = "rejected"
                validation = inspect_depth_output(reference_output)
                row.update(
                    {
                        "finite": validation.finite,
                        "nonzero_ratio": validation.nonzero_ratio,
                        "dynamic_range": validation.dynamic_range,
                    }
                )
                continue

            quantized_model = load_coreml_model(candidate_path, args.compute_unit)
            quantized_output, quantized_timing = _benchmark(
                quantized_model,
                input_value,
                warmup=args.warmup,
                iterations=args.iterations,
            )
            del quantized_model
            gc.collect()
            reference_validation = inspect_depth_output(reference_output)
            quantized_validation = inspect_depth_output(quantized_output)
            quality = compare_depth_outputs(reference_output, quantized_output)
            if (
                not reference_validation.finite
                or not quantized_validation.finite
                or reference_validation.nonzero_ratio <= 0.0
                or quantized_validation.nonzero_ratio <= 0.0
                or reference_validation.dynamic_range <= 1e-6
                or quantized_validation.dynamic_range <= 1e-6
            ):
                raise RuntimeError("actual-media output failed finite/nonzero/range validation")
            row.update(
                {
                    "status": "ok" if selection is not None else "rejected",
                    "quantized_package": str(candidate_path.relative_to(ROOT)),
                    "quantized": quantized_timing,
                    "speedup": quantized_timing["fps"] / max(reference_timing["fps"], 1e-9),
                    "quality": {
                        "rmse": quality.rmse,
                        "normalized_rmse": quality.normalized_rmse,
                        "p95_abs_error": quality.p95_abs_error,
                        "normalized_p95_abs_error": quality.normalized_p95_abs_error,
                        "correlation": quality.correlation,
                        "temporal_delta_ratio": (
                            selection.temporal_delta_ratio
                            if selection is not None
                            else candidate_metrics.get("temporal_delta_ratio")
                        ),
                    },
                    "finite": quantized_validation.finite,
                    "nonzero_ratio": quantized_validation.nonzero_ratio,
                    "dynamic_range": quantized_validation.dynamic_range,
                }
            )
            model_dir = output_root / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            comparison = model_dir / "depth_comparison.png"
            _write_comparison(comparison, reference_output, quantized_output)
            row["comparison"] = str(comparison.relative_to(output_root))
        except Exception as exc:  # noqa: BLE001 - matrix reports every model failure
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[quant] failed {model_name}: {row['error']}", flush=True)
        finally:
            if (
                not args.keep_candidates
                and row.get("status") != "ok"
                and quantized_root is not None
            ):
                for candidate in quantized_root.glob("candidate-*.mlpackage"):
                    shutil.rmtree(candidate, ignore_errors=True)

    _report(output_root, rows)
    print(f"[quant] wrote {output_root / 'report.md'}", flush=True)
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
