#!/usr/bin/env python3
"""Merge three-way FP16 backend results into one audited report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_rows(paths: list[Path]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload:
            key = (str(row.get("platform")), str(row.get("model")))
            merged[key] = row
    return sorted(merged.values(), key=lambda row: (str(row.get("platform")), str(row.get("model"))))


def _result_metric(result: dict[str, Any] | None, *, fallback_gpu_only: bool = False) -> dict[str, Any]:
    if not result or result.get("status") != "ok":
        return {}
    stats = result.get("stats") or {}
    minimum = stats.get("min_value")
    maximum = stats.get("max_value")
    gpu_only = bool(
        result.get("gpu_only")
        or (result.get("provider") or {}).get("gpu_only")
        or fallback_gpu_only
    )
    valid = (
        gpu_only
        and bool(stats.get("finite"))
        and int(stats.get("zero_count", 0)) == 0
        and minimum is not None
        and maximum is not None
        and float(maximum) - float(minimum) > 1e-6
    )
    return {
        "fps": float(result["timings"]["fps"]),
        "mean_ms": float(result["timings"]["mean_ms"]),
        "p95_ms": float(result["timings"]["p95_ms"]),
        "valid": valid,
    }


def _comparison_acceptable(value: dict[str, Any] | None) -> bool:
    if not value or not value.get("shape_match"):
        return False
    return float(value.get("cosine", 0.0)) >= 0.99 and float(
        value.get("mean_abs_diff", float("inf"))
    ) <= 0.05


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    accelerated = _result_metric(row.get("accelerated"))
    pytorch_provider = (row.get("pytorch") or {}).get("provider") or {}
    pytorch_gpu_only = bool(pytorch_provider.get("gpu_only"))
    original = _result_metric((row.get("pytorch") or {}).get("original"), fallback_gpu_only=pytorch_gpu_only)
    compiled = _result_metric((row.get("pytorch") or {}).get("compiled"), fallback_gpu_only=pytorch_gpu_only)
    comparisons = row.get("comparisons") or {}
    comparison_values = (
        comparisons.get("accelerated_vs_original"),
        comparisons.get("accelerated_vs_compiled"),
        comparisons.get("original_vs_compiled"),
    )
    valid = (
        bool(row.get("shape_consistent"))
        and all(metric.get("valid") for metric in (accelerated, original, compiled))
        and all(metric for metric in (accelerated, original, compiled))
        and all(_comparison_acceptable(value) for value in comparison_values)
    )
    return {
        "accelerated": accelerated,
        "original": original,
        "compiled": compiled,
        "accelerated_vs_original": comparisons.get("accelerated_vs_original"),
        "accelerated_vs_compiled": comparisons.get("accelerated_vs_compiled"),
        "valid": valid,
    }


def _fmt_shape(value: Any) -> str:
    if not value:
        return "-"
    return "x".join(str(int(dim)) for dim in value)


def _fmt_metric(metric: dict[str, Any], key: str, suffix: str = "") -> str:
    value = metric.get(key)
    if value is None:
        return "-"
    return f"{float(value):.2f}{suffix}"


def _fmt_comparison(value: dict[str, Any] | None) -> str:
    if not value or not value.get("shape_match"):
        return "shape mismatch"
    return (
        f"{float(value['mean_abs_diff']):.6f}/"
        f"{float(value['max_abs_diff']):.6f}/"
        f"{float(value['cosine']):.8f}"
    )


def _write_report(rows: list[dict[str, Any]], out_dir: Path, title: str) -> None:
    platforms = sorted({str(row.get("platform")) for row in rows})
    lines = [
        f"# {title}",
        "",
        (
            "All successful rows satisfy the same contract: upstream-aligned input shape, identical output depth shape, "
            "CUDA/ROCm execution only, no CPU fallback, finite values, no zero-valued depth, and non-constant dynamic range."
        ),
        "",
    ]
    for platform in platforms:
        platform_rows = [row for row in rows if row.get("platform") == platform]
        valid_count = sum(1 for row in platform_rows if _row_metrics(row)["valid"])
        lines.extend(
            [
                f"## {platform.upper()}",
                "",
                f"Valid models: `{valid_count}/{len(platform_rows)}`",
                "",
                "| Model | Family | Input | Output | Accel FPS | Eager FPS | Compile FPS | Accel ms/p95 | Accel vs Eager mean/max/cos | Accel vs Compile mean/max/cos | Valid |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
            ]
        )
        for row in platform_rows:
            metrics = _row_metrics(row)
            accelerated = metrics["accelerated"]
            original = metrics["original"]
            compiled = metrics["compiled"]
            latency = (
                f"{accelerated['mean_ms']:.3f}/{accelerated['p95_ms']:.3f}" if accelerated else "-"
            )
            lines.append(
                f"| {row.get('model')} | {row.get('family')} | {_fmt_shape(row.get('input_shape'))} | "
                f"{_fmt_shape(row.get('output_shape'))} | {_fmt_metric(accelerated, 'fps')} | "
                f"{_fmt_metric(original, 'fps')} | {_fmt_metric(compiled, 'fps')} | {latency} | "
                f"{_fmt_comparison(metrics['accelerated_vs_original'])} | "
                f"{_fmt_comparison(metrics['accelerated_vs_compiled'])} | "
                f"{'yes' if metrics['valid'] else 'no'} |"
            )
        blocked = [row for row in platform_rows if not _row_metrics(row)["valid"]]
        if blocked:
            lines.extend(["", "### Blocked rows", ""])
            for row in blocked:
                failures = []
                for key, label in (
                    ("accelerated", "accelerated"),
                    ("original", "upstream eager"),
                    ("compiled", "torch.compile"),
                ):
                    value = row.get("accelerated") if key == "accelerated" else (row.get("pytorch") or {}).get(key)
                    if not value or value.get("status") != "ok":
                        failures.append(f"{label}: {(value or {}).get('error', 'missing')}")
                if not failures:
                    failures.append("validity gate rejected finite/zero/constant or shape mismatch")
                lines.append(f"- `{row.get('model')}`: " + "; ".join(failures))
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "- `Input` is the upstream-aligned tensor shape after the shared bicubic preprocessor.",
            "- `Output` is the DIBR depth-map shape; all reported rows must agree across TRT/MIGraphX, eager, and compiled paths.",
            "- Timing includes preprocessing, synchronized model execution, and DIBR postprocessing.",
            "- `Accel vs Eager` and `Accel vs Compile` are `mean_abs_diff/max_abs_diff/cosine`.",
            "- The upstream-eager path uses the bundled official model code in eager FP16 mode; it is never TensorRT or MIGraphX.",
            "",
            "## Files",
            "",
            "- `results.json`: merged full timing, provider metadata, shape, finite/zero statistics, errors, and comparisons",
            "- `results.csv`: compact per-model summary",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(rows: list[dict[str, Any]], out_dir: Path) -> None:
    fieldnames = [
        "platform",
        "model",
        "family",
        "input_shape",
        "output_shape",
        "accelerated_fps",
        "accelerated_mean_ms",
        "accelerated_p95_ms",
        "original_fps",
        "compiled_fps",
        "accelerated_vs_original_mean_abs",
        "accelerated_vs_original_max_abs",
        "accelerated_vs_original_cosine",
        "accelerated_vs_compiled_mean_abs",
        "accelerated_vs_compiled_max_abs",
        "accelerated_vs_compiled_cosine",
        "valid",
    ]
    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            metrics = _row_metrics(row)
            accelerated = metrics["accelerated"]
            original = metrics["original"]
            compiled = metrics["compiled"]
            versus_original = metrics["accelerated_vs_original"] or {}
            versus_compiled = metrics["accelerated_vs_compiled"] or {}
            writer.writerow(
                {
                    "platform": row.get("platform"),
                    "model": row.get("model"),
                    "family": row.get("family"),
                    "input_shape": _fmt_shape(row.get("input_shape")),
                    "output_shape": _fmt_shape(row.get("output_shape")),
                    "accelerated_fps": accelerated.get("fps"),
                    "accelerated_mean_ms": accelerated.get("mean_ms"),
                    "accelerated_p95_ms": accelerated.get("p95_ms"),
                    "original_fps": original.get("fps"),
                    "compiled_fps": compiled.get("fps"),
                    "accelerated_vs_original_mean_abs": versus_original.get("mean_abs_diff"),
                    "accelerated_vs_original_max_abs": versus_original.get("max_abs_diff"),
                    "accelerated_vs_original_cosine": versus_original.get("cosine"),
                    "accelerated_vs_compiled_mean_abs": versus_compiled.get("mean_abs_diff"),
                    "accelerated_vs_compiled_max_abs": versus_compiled.get("max_abs_diff"),
                    "accelerated_vs_compiled_cosine": versus_compiled.get("cosine"),
                    "valid": metrics["valid"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--title", default="FP16 three-way depth backend report")
    args = parser.parse_args()

    result_paths = [Path(path) / "results.json" for path in args.result_dir]
    missing = [str(path) for path in result_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing result files: {missing}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(result_paths)
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    _write_csv(rows, out_dir)
    _write_report(rows, out_dir, args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
