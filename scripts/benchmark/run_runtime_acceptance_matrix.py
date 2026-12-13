#!/usr/bin/env python3
"""Run the GPU precision and runtime acceptance matrix.

This orchestrator is intentionally separate from the low-level depth benchmark
and the media clock listener.  It:

* qualifies FP16 plus the hardware-supported quantized modes on TensorRT or
  MIGraphX, using FP16 as the baseline;
* selects the fastest production-qualified mode per model, or FP16 when no
  accelerated mode passes;
* runs the selected FP16/winner pair through Local Viewer, OpenXR Simulator,
  Moonlight loopback, and RTMP loopback;
* writes a sanitized JSON/Markdown evidence bundle and rejects silent CPU,
  precision, or resolution fallbacks.

The script is fail-closed.  A failed cell is retained in the report rather than
being replaced by an unrequested backend or precision.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "scripts" / "benchmark" / "bench_depth_precision_matrix.py"
MEDIA = ROOT / "scripts" / "benchmark" / "run_media_acceptance.py"
ANALYZE = ROOT / "scripts" / "benchmark" / "analyze_media_acceptance.py"
DEFAULT_OUT = ROOT / "docs" / "evidence" / "20261213-runtime-quantization-acceptance"
DEFAULT_MODELS = (
    "DepthPro2-L",
    "Distill-Any-Depth-Large",
    "FlashDepth-L",
    "DA3MONO-LARGE",
    "DA3-LARGE",
)
MODEL_RESOLUTIONS = {
    "DepthPro2-L": 512,
    "Distill-Any-Depth-Large": 512,
    "FlashDepth-L": 512,
    "DA3MONO-LARGE": 504,
    "DA3-LARGE": 504,
}
PLATFORM_BACKENDS = {"nvidia": "cuda", "amd": "rocm"}
PLATFORM_PRECISIONS = {
    "nvidia": ("fp16", "fp8", "int8", "nvfp4", "int4"),
    # MXFP4 is deliberately excluded for both vendors.  The measured runtime
    # does not provide a validated execution path for it.
    "amd": ("fp16", "fp8", "int8", "int4"),
}
MODES = ("local", "openxr", "moonlight", "rtmp")
PYTHON_ENV_KEYS = {
    "nvidia": "D2S_NVIDIA_PYTHON",
    "amd": "D2S_AMD_PYTHON",
}


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BENCH_MODULE = _load_module(BENCH, "d2s_acceptance_bench")
ANALYZE_MODULE = _load_module(ANALYZE, "d2s_acceptance_analyze")


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _default_python(platform: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    override = str(os.environ.get(PYTHON_ENV_KEYS[platform], "") or "").strip()
    if override:
        return Path(override).resolve()
    candidate = ROOT / ("src/python3_cuda/python.exe" if platform == "nvidia" else "src/python3/python.exe")
    if candidate.is_file():
        return candidate
    # A developer may launch the matrix from a provisioned GPU environment;
    # reuse that interpreter only for the platform that is clearly current.
    if platform == "nvidia" and "python3_cuda" in str(Path(sys.executable)).casefold():
        return Path(sys.executable)
    return candidate


def _run(
    command: list[str],
    *,
    log_path: Path,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one subprocess and return only bounded, path-free status evidence."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return_code = int(result.returncode)
        except subprocess.TimeoutExpired:
            return_code = 124
        except OSError as exc:
            return_code = 127
            log.write(f"launch error: {type(exc).__name__}: {exc}\n")
    return {
        "returncode": return_code,
        "elapsed_s": time.perf_counter() - started,
        "log": log_path.name,
    }


def _ensure_media(args: argparse.Namespace) -> Path:
    if args.media is not None:
        media = Path(args.media).resolve()
        if not media.is_file():
            raise FileNotFoundError(media)
        return media
    ffmpeg = ROOT / "src" / "desktop2stereo" / "streaming" / "rtmp" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if not ffmpeg.is_file():
        raise FileNotFoundError("no --media supplied and bundled ffmpeg is unavailable")
    target = Path(args.out_dir) / ".work" / "acceptance-testsrc-30fps.mp4"
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        str(max(60.0, float(args.seconds) + 45.0)),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        target.name,
    ]
    result = _run(command, log_path=target.with_suffix(".ffmpeg.log"))
    if result["returncode"] != 0 or not target.is_file():
        raise RuntimeError(
            f"could not generate deterministic acceptance media (ffmpeg rc={result['returncode']})"
        )
    return target


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _clean_selection(data: dict[str, Any]) -> list[dict[str, Any]]:
    selections = data.get("selections", data.get("precision_selection", []))
    if not isinstance(selections, list):
        return []
    return [item for item in selections if isinstance(item, dict)]


def _selection_key(platform: str, model: str) -> tuple[str, str]:
    return platform, model


def _selection_for(
    selections: list[dict[str, Any]], platform: str, model: str
) -> dict[str, Any]:
    for item in selections:
        if item.get("platform") == platform and item.get("model") == model:
            return item
    return {
        "platform": platform,
        "model": model,
        "winner": "fp16",
        "qualified_precisions": [],
        "long_edge": MODEL_RESOLUTIONS.get(model, 518),
        "reason": "benchmark selection unavailable; retained FP16 baseline",
    }


def _benchmark_platform(
    *,
    platform: str,
    args: argparse.Namespace,
    python: Path,
    work_dir: Path,
) -> dict[str, Any]:
    out_dir = work_dir / platform
    command = [
        str(python),
        str(BENCH),
        "--platform",
        platform,
        "--models",
        ",".join(args.models),
        "--precisions",
        ",".join(PLATFORM_PRECISIONS[platform]),
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        str(Path(args.cache_dir) / platform),
        "--samples-dir",
        str(ROOT / "samples"),
        "--warmup-seconds",
        str(args.benchmark_warmup_seconds),
        "--duration-seconds",
        str(args.benchmark_duration_seconds),
        "--repeats",
        str(args.benchmark_repeats),
    ]
    if args.download:
        command.append("--download")
    if args.resume:
        command.append("--resume")
    if args.force_rebuild_quantized:
        command.append("--force-rebuild-quantized")
    result = _run(
        command,
        log_path=work_dir / "logs" / f"benchmark-{platform}.log",
        timeout=args.benchmark_timeout,
    )
    result.update(
        {
            "platform": platform,
            "python": python.name,
            "out_dir": out_dir,
            "command_result": result.pop("returncode"),
        }
    )
    return result


def _merge_benchmarks(*, args: argparse.Namespace, work_dir: Path, platform_dirs: list[Path]) -> dict[str, Any]:
    merged_dir = work_dir / "precision"
    merged_dir.mkdir(parents=True, exist_ok=True)
    for platform in ("nvidia", "amd"):
        source = work_dir / platform / f"state-{platform}.json"
        if source.is_file():
            shutil.copy2(source, merged_dir / source.name)
    command = [
        sys.executable,
        str(BENCH),
        "--merge",
        "--out-dir",
        str(merged_dir),
    ]
    result = _run(command, log_path=work_dir / "logs" / "merge.log", timeout=args.benchmark_timeout)
    selection = _load_json(merged_dir / "precision_selection.json", {})
    return {
        "result": {
            "returncode": result["returncode"],
            "elapsed_s": result["elapsed_s"],
            "log": result["log"],
        },
        "selections": _clean_selection(selection),
        "precision_dir": merged_dir,
    }


def _runtime_command(
    *,
    args: argparse.Namespace,
    python: Path,
    platform: str,
    model: str,
    resolution: int,
    precision: str,
    mode: str,
    media: Path,
    output: Path,
    stream_port: int,
) -> list[str]:
    command = [
        str(python),
        str(MEDIA),
        "--backend",
        PLATFORM_BACKENDS[platform],
        "--mode",
        mode,
        "--gui-reset-defaults",
        "--model",
        model,
        "--resolution",
        str(resolution),
        "--precision",
        precision.upper(),
        "--seconds",
        str(args.runtime_seconds),
        "--media",
        str(media),
        "--start-position",
        str(args.start_position),
        "--output",
        str(output),
    ]
    if mode == "local":
        command.extend(["--pause-at", "10", "--pause-seconds", "2"])
    elif mode == "openxr":
        if args.openxr_runtime:
            command.extend(["--xr-runtime", str(args.openxr_runtime)])
        command.extend(["--environment-model", args.openxr_environment, "--isolate-tools"])
    elif mode == "moonlight":
        command.append("--synthetic-moonlight-client")
    elif mode == "rtmp":
        command.extend(
            [
                "--stream-port",
                str(stream_port),
                "--stream-key",
                f"acceptance-{_slug(platform)}-{_slug(model)}-{precision}",
            ]
        )
    return command


def _summarize_runtime(result_path: Path, mode: str, warmup_s: float) -> dict[str, Any]:
    data = _load_json(result_path, {})
    if str(mode).casefold() == "rtmp":
        return ANALYZE_MODULE.summarize_stream_run(data, warmup_s=warmup_s)
    if str(mode).casefold() == "moonlight":
        return ANALYZE_MODULE.summarize_moonlight_run(data, warmup_s=warmup_s)
    return ANALYZE_MODULE.summarize_run(data, warmup_s=warmup_s)


def _run_runtime_cells(
    *,
    args: argparse.Namespace,
    work_dir: Path,
    media: Path,
    selections: list[dict[str, Any]],
    python_by_platform: dict[str, Path],
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    cell_index = 0
    for platform in args.platforms:
        python = python_by_platform[platform]
        for model in args.models:
            selection = _selection_for(selections, platform, model)
            resolution = int(
                selection.get("long_edge") or MODEL_RESOLUTIONS.get(model, 518)
            )
            winner = str(selection.get("winner") or "fp16").casefold()
            precisions = ["fp16"]
            if winner != "fp16":
                precisions.append(winner)
            for precision in precisions:
                for mode in args.modes:
                    cell_index += 1
                    stream_port = args.rtmp_port + cell_index
                    output = (
                        work_dir
                        / "runtime"
                        / platform
                        / _slug(model)
                        / str(resolution)
                        / mode
                        / precision
                        / "result.json"
                    )
                    output.parent.mkdir(parents=True, exist_ok=True)
                    command = _runtime_command(
                        args=args,
                        python=python,
                        platform=platform,
                        model=model,
                        resolution=resolution,
                        precision=precision,
                        mode=mode,
                        media=media,
                        output=output,
                        stream_port=stream_port,
                    )
                    run_result = _run(
                        command,
                        log_path=work_dir / "logs" / f"runtime-{platform}-{cell_index}.log",
                        timeout=args.runtime_timeout,
                    )
                    summary: dict[str, Any] = {
                        "platform": platform,
                        "backend": PLATFORM_BACKENDS[platform],
                        "model": model,
                        "resolution": resolution,
                        "precision": precision,
                        "mode": mode,
                        "returncode": run_result["returncode"],
                        "elapsed_s": run_result["elapsed_s"],
                        "result_json": output.relative_to(work_dir).as_posix(),
                        "status": "launch_failed" if run_result["returncode"] != 0 else "measured",
                    }
                    if output.is_file():
                        try:
                            analysis = _summarize_runtime(output, mode, args.runtime_warmup_seconds)
                            summary["analysis"] = analysis
                            summary["status"] = analysis.get("status", summary["status"])
                        except Exception as exc:  # noqa: BLE001 - retain failed evidence
                            summary["status"] = "analysis_failed"
                            summary["error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        summary["error"] = "runtime did not write its result JSON"
                    if run_result["returncode"] != 0:
                        summary["status"] = "failed"
                    cells.append(summary)
                    print(
                        f"[{platform} {model} {precision} {mode}] "
                        f"{summary['status']} rc={summary['returncode']}",
                        flush=True,
                    )
    return cells


def _run_openxr_control_sweep(
    *, args: argparse.Namespace, work_dir: Path, python_by_platform: dict[str, Path]
) -> list[dict[str, Any]]:
    """Exercise the shipped OpenXR menu and screen interaction routes."""

    if "openxr" not in args.modes or args.skip_openxr_control_sweep:
        return []
    runtime = args.openxr_runtime
    if runtime is None:
        configured = str(os.environ.get("XR_RUNTIME_JSON", "") or "").strip()
        runtime = Path(configured) if configured else None
    if runtime is None:
        return [
            {
                "platform": platform,
                "model": "OpenXR-controls",
                "resolution": 0,
                "precision": "fp16",
                "mode": "openxr_control_sweep",
                "returncode": 2,
                "status": "failed",
                "error": "XR_RUNTIME_JSON/local OpenXR Simulator runtime was not supplied",
            }
            for platform in args.platforms
        ]
    cells: list[dict[str, Any]] = []
    script = ROOT / "src" / "tools" / "openxr_interaction_functional.py"
    for platform in args.platforms:
        env = os.environ.copy()
        env["XR_RUNTIME_JSON"] = str(runtime.resolve())
        result = _run(
            [str(python_by_platform[platform]), str(script)],
            log_path=work_dir / "logs" / f"openxr-controls-{platform}.log",
            timeout=args.runtime_timeout,
            env=env,
        )
        cells.append(
            {
                "platform": platform,
                "model": "OpenXR-controls",
                "resolution": 0,
                "precision": "fp16",
                "mode": "openxr_control_sweep",
                "returncode": result["returncode"],
                "elapsed_s": result["elapsed_s"],
                "status": "measured" if result["returncode"] == 0 else "failed",
                "error": None if result["returncode"] == 0 else "OpenXR interaction functional checks failed",
            }
        )
    return cells


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _write_reports(
    *,
    args: argparse.Namespace,
    work_dir: Path,
    out_dir: Path,
    selections: list[dict[str, Any]],
    runtime_cells: list[dict[str, Any]],
) -> dict[str, Any]:
    selection_rows = []
    for platform in args.platforms:
        for model in args.models:
            item = _selection_for(selections, platform, model)
            selection_rows.append(item)
    failures = [cell for cell in runtime_cells if cell.get("status") != "measured"]
    summary = {
        "schema_version": 1,
        "source": "Desktop2Stereo runtime and quantization acceptance matrix",
        "protocol": {
            "baseline": "fp16",
            "models": list(args.models),
            "model_resolutions": {model: MODEL_RESOLUTIONS[model] for model in args.models},
            "platforms": list(args.platforms),
            "modes": list(args.modes),
            "nvidia_precisions": list(PLATFORM_PRECISIONS["nvidia"]),
            "amd_precisions": list(PLATFORM_PRECISIONS["amd"]),
            "mxfp4": "excluded",
            "benchmark_warmup_seconds": args.benchmark_warmup_seconds,
            "benchmark_duration_seconds": args.benchmark_duration_seconds,
            "benchmark_repeats": args.benchmark_repeats,
            "runtime_warmup_seconds": args.runtime_warmup_seconds,
            "runtime_seconds": args.runtime_seconds,
            "cpu_fallback": "rejected",
            "resolution_fallback": "rejected",
        },
        "selection": selection_rows,
        "runtime_cells": runtime_cells,
        "failures": failures,
        "all_runtime_cells_passed": bool(runtime_cells) and not failures,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "acceptance_matrix.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Runtime and Quantization Acceptance Matrix",
        "",
        (
            "This matrix qualifies depth inference on the selected GPU runtime, then exercises "
            "the same model through Local Viewer, local OpenXR Simulator, Moonlight loopback, "
            "and RTMP loopback. FP16 is the baseline. A quantized mode is production-selected "
            "only when it is finite, nonzero, GPU-only, precision-verified, quality-gated, "
            "faster than FP16, and no worse than the P95 latency gate."
        ),
        "",
        "## Protocol",
        "",
        f"- Models: {', '.join(args.models)}.",
        f"- Resolutions: {', '.join(f'{model}={MODEL_RESOLUTIONS[model]}' for model in args.models)}.",
        f"- Platforms: {', '.join(args.platforms)}.",
        f"- Runtime modes: {', '.join(args.modes)}.",
        f"- NVIDIA precision candidates: {', '.join(mode.upper() for mode in PLATFORM_PRECISIONS['nvidia'])}.",
        f"- AMD precision candidates: {', '.join(mode.upper() for mode in PLATFORM_PRECISIONS['amd'])}.",
        "- MXFP4 is excluded on both vendors.",
        (
            f"- Benchmark protocol: {args.benchmark_warmup_seconds:g}s warmup, "
            f"{args.benchmark_duration_seconds:g}s steady state, {args.benchmark_repeats} repeats."
        ),
        "- CPU inference, silent precision fallback, and silent resolution reduction fail the cell.",
        "",
        "## Production precision selection",
        "",
        "| Platform | Model | Resolution | Winner | Qualified modes | FPS | P95 ms | Spearman | NMAE |",
        "|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for item in selection_rows:
        lines.append(
            f"| {item.get('platform')} | {item.get('model')} | "
            f"{item.get('long_edge') or MODEL_RESOLUTIONS.get(item.get('model'), 518)} | "
            f"{str(item.get('winner') or 'fp16').upper()} | "
            f"{', '.join(str(mode).upper() for mode in item.get('qualified_precisions', [])) or 'none'} | "
            f"{_format_number(item.get('winner_fps'))} | "
            f"{_format_number(item.get('winner_p95_ms'))} | "
            f"{_format_number(item.get('winner_spearman'), 4)} | "
            f"{_format_number(item.get('winner_normalized_mae'), 4)} |"
        )
    lines.extend(
        [
            "",
            "## Runtime cells",
            "",
            "| Platform | Model | Precision | Mode | Resolution | Status | FPS | P95 / interval ms | Decoded frames |",
            "|---|---|---|---|---:|---|---:|---:|---:|",
        ]
    )
    for cell in runtime_cells:
        analysis = cell.get("analysis") or {}
        if cell.get("mode") in {"rtmp", "moonlight"}:
            fps = analysis.get("host_submission_fps")
            p95 = (analysis.get("submission_interval_ms") or {}).get("p95")
            decoded = analysis.get("decoded_frame_count")
        else:
            segments = analysis.get("segments") or []
            fps = segments[0].get("fresh_fps") if segments else None
            p95 = (
                (segments[0].get("presentation_interval_ms") or {}).get("p95")
                if segments
                else None
            )
            decoded = None
        lines.append(
            f"| {cell.get('platform')} | {cell.get('model')} | {str(cell.get('precision')).upper()} | "
            f"{cell.get('mode')} | {cell.get('resolution')} | {cell.get('status')} | "
            f"{_format_number(fps)} | {_format_number(p95)} | {decoded if decoded is not None else 'n/a'} |"
        )
    if failures:
        lines.extend(["", "## Fail-closed findings", ""])
        for cell in failures:
            lines.append(
                f"- `{cell.get('platform')}/{cell.get('model')}/{cell.get('precision')}/{cell.get('mode')}`: "
                f"{cell.get('error') or cell.get('status')}"
            )
    precision_dir = _display_path(out_dir / "precision")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Precision matrix: `{precision_dir}/report.md`.",
            f"- Precision selection: `{precision_dir}/precision_selection.json`.",
            f"- Runtime machine-readable results: `{_display_path(out_dir / 'acceptance_matrix.json')}`.",
            "- Depth maps are retained under `visuals/<platform>/<model>/<resolution>/`.",
            "- Loopback RTMP evidence is a local decoder frame count, not a remote network or acoustic test.",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _cleanup_work(work_dir: Path) -> None:
    shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platforms", default="nvidia,amd")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "gpu-precision-matrix-cache")
    parser.add_argument("--media", type=Path)
    parser.add_argument("--nvidia-python", type=Path)
    parser.add_argument("--amd-python", type=Path)
    parser.add_argument("--openxr-runtime", type=Path)
    parser.add_argument("--openxr-environment", default="Default")
    parser.add_argument("--benchmark-warmup-seconds", type=float, default=10.0)
    parser.add_argument("--benchmark-duration-seconds", type=float, default=90.0)
    parser.add_argument("--benchmark-repeats", type=int, default=2)
    parser.add_argument("--benchmark-timeout", type=float, default=6 * 60 * 60)
    parser.add_argument("--runtime-seconds", type=float, default=90.0)
    parser.add_argument("--runtime-warmup-seconds", type=float, default=10.0)
    parser.add_argument("--runtime-timeout", type=float, default=15 * 60)
    parser.add_argument("--start-position", type=float, default=15.0)
    parser.add_argument("--rtmp-port", type=int, default=19350)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-rebuild-quantized", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--skip-openxr-control-sweep", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)

    args.platforms = [item.strip().casefold() for item in args.platforms.split(",") if item.strip()]
    if any(platform not in PLATFORM_PRECISIONS for platform in args.platforms):
        parser.error("--platforms must be nvidia and/or amd")
    args.models = [item.strip() for item in args.models.split(",") if item.strip()]
    unknown = [model for model in args.models if model not in MODEL_RESOLUTIONS]
    if unknown:
        parser.error("unknown acceptance model(s): " + ", ".join(unknown))
    args.modes = [item.strip().casefold() for item in args.modes.split(",") if item.strip()]
    if any(mode not in MODES for mode in args.modes):
        parser.error("--modes must contain local, openxr, moonlight, and/or rtmp")
    if args.benchmark_warmup_seconds < 0 or args.benchmark_duration_seconds <= 0:
        parser.error("benchmark warmup must be nonnegative and duration positive")
    if args.benchmark_repeats < 2:
        parser.error("the acceptance protocol requires at least two benchmark repeats")
    if args.runtime_seconds <= args.runtime_warmup_seconds:
        parser.error("runtime seconds must exceed the runtime warmup")

    out_dir = args.out_dir.resolve()
    work_dir = out_dir / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    python_by_platform = {
        platform: _default_python(
            platform,
            args.nvidia_python if platform == "nvidia" else args.amd_python,
        )
        for platform in args.platforms
    }
    if not (args.skip_benchmark and args.skip_runtime):
        for platform, python in python_by_platform.items():
            if not python.is_file():
                raise FileNotFoundError(
                    f"{platform} Python interpreter not found: {python}; "
                    f"set {PYTHON_ENV_KEYS[platform]} or pass --{platform}-python"
                )

    benchmark_runs: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    precision_dir = work_dir / "precision"
    try:
        if not args.skip_benchmark:
            platform_dirs: list[Path] = []
            for platform in args.platforms:
                print(f"[benchmark] {platform}", flush=True)
                benchmark_runs.append(
                    _benchmark_platform(
                        platform=platform,
                        args=args,
                        python=python_by_platform[platform],
                        work_dir=work_dir,
                    )
                )
                platform_dirs.append(work_dir / platform)
            merged = _merge_benchmarks(args=args, work_dir=work_dir, platform_dirs=platform_dirs)
            selections = merged["selections"]
            precision_dir = merged["precision_dir"]
        else:
            existing = _load_json(work_dir / "precision" / "precision_selection.json", {})
            selections = _clean_selection(existing)
            precision_dir = work_dir / "precision"

        if not args.skip_runtime:
            media = _ensure_media(args)
            runtime_cells = _run_runtime_cells(
                args=args,
                work_dir=work_dir,
                media=media,
                selections=selections,
                python_by_platform=python_by_platform,
            )
        else:
            runtime_cells = []
        control_cells = _run_openxr_control_sweep(
            args=args,
            work_dir=work_dir,
            python_by_platform=python_by_platform,
        )
        runtime_cells = [*runtime_cells, *control_cells]

        summary = _write_reports(
            args=args,
            work_dir=work_dir,
            out_dir=out_dir,
            selections=selections,
            runtime_cells=runtime_cells,
        )
        # The selected precision matrix is kept as a compact sub-bundle.  Raw
        # per-cell logs and generated media stay in .work and are removable.
        if precision_dir.is_dir():
            destination = out_dir / "precision"
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(precision_dir, destination)
            for raw_name in ("state-nvidia.json", "state-amd.json"):
                raw_path = destination / raw_name
                if raw_path.is_file():
                    raw_path.unlink()
        if not args.keep_work:
            _cleanup_work(work_dir)
        return 0 if (args.skip_runtime or summary["all_runtime_cells_passed"]) else 1
    except Exception as exc:
        out_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "schema_version": 1,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "platforms": args.platforms,
            "models": args.models,
            "modes": args.modes,
        }
        (out_dir / "acceptance_matrix.json").write_text(
            json.dumps(failure, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "report.md").write_text(
            "# Runtime and Quantization Acceptance Matrix\n\n"
            f"FAILED: {failure['error']}\n",
            encoding="utf-8",
        )
        if not args.keep_work:
            _cleanup_work(work_dir)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
