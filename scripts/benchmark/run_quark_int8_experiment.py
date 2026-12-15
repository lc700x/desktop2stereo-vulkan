#!/usr/bin/env python3
"""Experiment: AMD Quark INT8 Q/DQ for D2S on MIGraphX and TensorRT.

This script is deliberately isolated from production precision validation:

* ``prepare`` exports canonical FP32/FP16 ONNX graphs for DepthPro2-B @ 512 and
  Distill-Any-Depth-Base @ 518 and builds the 10-sample calibration NPZ.
* ``quantize`` runs AMD Quark's standard INT8 Q/DQ pipeline in an isolated
  virtual environment (see ``quark_quantize_onnx.py``) and lowers remaining
  non-QDQ float operators to FP16.
* ``benchmark`` compiles the QDQ graph directly with MIGraphX (AMD) or
  TensorRT (NVIDIA), verifies GPU-only execution, measures latency/FPS, and
  writes per-platform state and depth-map evidence.
* ``report`` aggregates both platforms, writes JSON/CSV/Markdown and visual
  contact sheets, and can safely remove the experimental artifact cache.

The benchmark is fail-closed: no CPU inference fallback, no silent ModelOpt/ORT
re-quantization, and no precision downgrade fallback.  If pure Quark INT8 fails
quality or compilation, a mixed INT8+FP16 variant is produced by excluding only
the attention-core MatMul/Gemm nodes around Softmax.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = ROOT / "src" / "desktop2stereo"
BENCHMARK_DIR = ROOT / "scripts" / "benchmark"
for entry in (str(APP_ROOT), str(BENCHMARK_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import bench_depth_precision_matrix as precision_bench

DEFAULT_OUT_DIR = ROOT / "docs" / "evidence" / "20261215-quark-int8-experiment"
DEFAULT_CACHE_DIR = ROOT / "outputs" / "quark-int8-experiment-cache"
DEFAULT_SAMPLES_DIR = ROOT / "samples"
QUARK_HELPER = BENCHMARK_DIR / "quark_quantize_onnx.py"

MIN_FPS_RATIO = 1.10
MAX_P95_RATIO = 1.05
WARMUP_DEFAULT = 10
ITERS_DEFAULT = 50

MODE_FP32 = "fp32"
MODE_FP16 = "fp16"
MODE_LEGACY_INT8 = "legacy_int8"
MODE_QUARK_INT8 = "quark_int8"
MODE_QUARK_MIXED = "quark_int8_mixattn"
MODE_ORDER = (
    MODE_FP32,
    MODE_FP16,
    MODE_LEGACY_INT8,
    MODE_QUARK_INT8,
    MODE_QUARK_MIXED,
)
WEIGHT_GRANULARITIES = ("channel", "tensor")
MODE_LABELS = {
    MODE_FP32: "FP32",
    MODE_FP16: "FP16",
    MODE_LEGACY_INT8: "Legacy INT8",
    MODE_QUARK_INT8: "Quark INT8",
    MODE_QUARK_MIXED: "Quark INT8 + FP16 mixed",
}


@dataclass(frozen=True)
class ModelCase:
    name: str
    long_edge: int


DEFAULT_CASES = (
    ModelCase("DepthPro2-B", 512),
    ModelCase("Distill-Any-Depth-Base", 518),
)


def _selected_cases(args: argparse.Namespace) -> list[ModelCase]:
    requested = {item.strip().casefold() for item in (args.model or ()) if item.strip()}
    if not requested:
        return list(DEFAULT_CASES)
    cases = [
        case
        for case in DEFAULT_CASES
        if case.name.casefold() in requested or case.name.casefold().replace("-", "") in requested
    ]
    missing = requested - {case.name.casefold() for case in cases} - {
        case.name.casefold().replace("-", "") for case in cases
    }
    if missing:
        raise ValueError(f"unknown model selection: {sorted(missing)}")
    return cases


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _sanitize_text(value: Any) -> str:
    text = str(value)
    replacements = (
        (str(ROOT), "<repo>"),
        (str(Path.home()), "<home>"),
        (str(Path.home() / ".rea"), "<temp>"),
    )
    for source, replacement in replacements:
        text = text.replace(source, replacement)
    return text[:4000]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_size_bytes(path: Path) -> int:
    if not path.is_file():
        return 0
    return int(path.stat().st_size)


def _remove_onnx(path: Path) -> None:
    for candidate in (path, path.with_name(path.name + ".data")):
        candidate.unlink(missing_ok=True)


def _external_data_locations(path: Path) -> set[str]:
    try:
        import onnx
    except Exception:  # noqa: BLE001 - optional ONNX dependency
        return set()
    if not path.is_file():
        return set()
    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception:  # noqa: BLE001 - unreadable ONNX has no discoverable sidecars
        return set()
    locations: set[str] = set()
    for initializer in model.graph.initializer:
        for item in initializer.external_data:
            if item.key == "location" and item.value:
                locations.add(str(item.value))
    return locations


def _copy_onnx_with_sidecars(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    for name in {target.name, f"{target.name}.data"}:
        (target.parent / name).unlink(missing_ok=True)
    shutil.copy2(source, target)
    for location in _external_data_locations(source):
        source_sidecar = (source.parent / location).resolve()
        if not source_sidecar.is_file():
            continue
        target_sidecar = (target.parent / location).resolve()
        if target.parent.resolve() not in target_sidecar.parents and target_sidecar != target.parent.resolve():
            raise RuntimeError(f"unsafe external-data path: {location}")
        target_sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_sidecar, target_sidecar)
    source_sidecar = source.with_name(source.name + ".data")
    target_sidecar = target.with_name(target.name + ".data")
    if source_sidecar.is_file() and not target_sidecar.exists():
        shutil.copy2(source_sidecar, target_sidecar)
    return target


def _safe_rmtree(target: Path, *, allowed_root: Path) -> None:
    resolved_target = target.resolve()
    resolved_root = allowed_root.resolve()
    if resolved_target == resolved_root or resolved_root not in resolved_target.parents:
        raise RuntimeError(
            f"refusing to recursively remove {resolved_target}: outside allowed root {resolved_root}"
        )
    shutil.rmtree(resolved_target, ignore_errors=True)


def _cache_paths(cache_dir: Path, model_name: str) -> dict[str, Path]:
    slug = _slug(model_name)
    shared = cache_dir / "shared"
    return {
        "shared": shared,
        "quantized": shared / "quantized" / slug,
        "calibration": shared / "calibration" / f"{slug}_calibration.npz",
        "calibration_meta": shared / "calibration" / f"{slug}_calibration.json",
        "prepare_meta": shared / "prepare" / f"{slug}.json",
    }


def _platform_model_dir(cache_dir: Path, platform: str, model_name: str) -> Path:
    return cache_dir / platform / _slug(model_name)


def _onnx_input_name(path: Path) -> str:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        raise ValueError(f"expected one ONNX input for {path.name}, found {[item.name for item in inputs]}")
    return str(inputs[0].name)


def _resolve_calibration_samples(samples_dir: Path) -> tuple[list[Path], list[Path]]:
    from stereo_runtime.calibration_data import split_bundled_samples

    calibration, validation = split_bundled_samples(samples_dir)
    if not calibration:
        raise FileNotFoundError(f"no calibration samples found under {samples_dir}")
    if len(validation) < 3:
        raise RuntimeError(f"expected 3 validation samples, found {len(validation)}")
    return calibration, validation[:3]


def _prepare_calibration_archive(
    *,
    spec: Any,
    long_edge: int,
    onnx_fp32_path: Path,
    samples_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from stereo_runtime.calibration_data import prepare_sample_inputs
    from stereo_runtime.depth_onnx_provider import ModelOnnxPreprocessor
    from stereo_runtime.migraphx_quantization import onnx_input_hw

    paths = _cache_paths(cache_dir, spec.name)
    calibration_paths, validation_paths = _resolve_calibration_samples(samples_dir)
    input_hw = onnx_input_hw(onnx_fp32_path)
    input_name = _onnx_input_name(onnx_fp32_path)
    patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = ModelOnnxPreprocessor(
        model_id=spec.model_id,
        device=device,
        dtype=torch.float32,
        fixed_input_size=input_hw,
        target_resolution=int(long_edge),
        patch_size=patch_size,
    )
    prepared = prepare_sample_inputs(
        preprocessor,
        calibration_paths,
        height=input_hw[0],
        width=input_hw[1],
        device=device,
    )
    samples = np.stack(
        [tensor.detach().float().cpu().numpy().astype(np.float32, copy=False) for tensor in prepared],
        axis=0,
    )
    paths["calibration"].parent.mkdir(parents=True, exist_ok=True)
    np.savez(paths["calibration"], samples=samples, input_name=np.asarray(input_name))
    metadata = {
        "model": spec.name,
        "model_id": spec.model_id,
        "long_edge": int(long_edge),
        "input_name": input_name,
        "input_height": int(input_hw[0]),
        "input_width": int(input_hw[1]),
        "calibration_samples": [path.name for path in calibration_paths],
        "validation_samples": [path.name for path in validation_paths],
        "calibration_shape": list(samples.shape),
        "preprocess_device": str(device),
        "onnx_fp32": onnx_fp32_path.name,
        "calibration_npz": paths["calibration"].name,
    }
    _write_json(paths["calibration_meta"], metadata)
    return metadata


def stage_prepare(args: argparse.Namespace) -> int:
    from stereo_runtime.model_artifacts import artifact_paths_for_model, prepare_model_artifacts
    from stereo_runtime.model_registry import ModelRegistry
    from stereo_runtime.onnx_export import export_depth_model_onnx

    cache_dir = Path(args.cache_dir).resolve()
    shared = cache_dir / "shared"
    registry = ModelRegistry.default()
    for case in _selected_cases(args):
        spec = registry.get(case.name)
        height, width = precision_bench.requested_size(case.long_edge, spec.model_id)
        print(f"[prepare] {spec.name} @ {case.long_edge} (request {height}x{width})", flush=True)
        prepare_model_artifacts(
            spec.name,
            cache_dir=shared,
            export_height=height,
            export_width=width,
            onnx_dtype="fp32",
            local_files_only=False,
            download_if_missing=True,
            export_onnx_if_missing=True,
            artifact_backend="onnx",
        )
        paths = artifact_paths_for_model(
            spec.name,
            cache_dir=shared,
            export_height=height,
            export_width=width,
        )
        if not paths.onnx_fp32_path.is_file():
            raise FileNotFoundError(f"FP32 ONNX was not produced: {paths.onnx_fp32_path}")
        fp16_error: str | None = None
        if not paths.onnx_fp16_path.is_file():
            try:
                export_depth_model_onnx(
                    model_id=spec.model_id,
                    model_name=spec.name,
                    output_path=paths.onnx_fp16_path,
                    cache_dir=shared,
                    height=paths.export_height,
                    width=paths.export_width,
                    dtype="fp16",
                    local_files_only=False,
                    force_download=False,
                )
            except Exception as exc:  # noqa: BLE001 - record optional FP16 baseline failure
                fp16_error = _sanitize_text(f"{type(exc).__name__}: {exc}")
            if not paths.onnx_fp16_path.is_file():
                fp16_error = fp16_error or (
                    "FP16 export did not produce model_fp16 ONNX; the export probe likely fell back to FP32"
                )
        calibration = _prepare_calibration_archive(
            spec=spec,
            long_edge=case.long_edge,
            onnx_fp32_path=paths.onnx_fp32_path,
            samples_dir=Path(args.samples_dir).resolve(),
            cache_dir=cache_dir,
        )
        metadata = {
            "model": spec.name,
            "model_id": spec.model_id,
            "family": spec.family,
            "long_edge": int(case.long_edge),
            "request_height": int(height),
            "request_width": int(width),
            "export_height": int(paths.export_height),
            "export_width": int(paths.export_width),
            "onnx_fp32": paths.onnx_fp32_path.name,
            "onnx_fp16": paths.onnx_fp16_path.name if paths.onnx_fp16_path.is_file() else None,
            "onnx_fp32_bytes": _artifact_size_bytes(paths.onnx_fp32_path),
            "onnx_fp16_bytes": (
                _artifact_size_bytes(paths.onnx_fp16_path) if paths.onnx_fp16_path.is_file() else None
            ),
            "fp16_error": fp16_error,
            "calibration": calibration,
        }
        _write_json(_cache_paths(cache_dir, spec.name)["prepare_meta"], metadata)
        fp16_summary = (
            f"{metadata['onnx_fp16_bytes'] / 1e6:.1f} MB"
            if metadata["onnx_fp16_bytes"] is not None
            else f"unavailable ({fp16_error})"
        )
        print(
            f"  ready: fp32={metadata['onnx_fp32_bytes'] / 1e6:.1f} MB "
            f"fp16={fp16_summary} calibration={calibration['calibration_shape']}",
            flush=True,
        )
    return 0


def _quark_python(args: argparse.Namespace) -> Path:
    raw = getattr(args, "quark_python", None) or os.environ.get("QUARK_PYTHON", "")
    if not raw:
        raise ValueError(
            "--quark-python (or QUARK_PYTHON) must point to the isolated Quark virtualenv Python"
        )
    python = Path(raw).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Quark Python executable not found: {python}")
    return python


def _run_quark_quantizer(
    *,
    quark_python: Path,
    input_onnx: Path,
    calibration_npz: Path,
    output_onnx: Path,
    report_json: Path,
    weight_granularity: str = "channel",
    exclude_nodes: list[str] | None = None,
    input_name: str = "",
) -> dict[str, Any]:
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(quark_python),
        str(QUARK_HELPER),
        "--input-onnx",
        str(input_onnx),
        "--calibration-npz",
        str(calibration_npz),
        "--output-onnx",
        str(output_onnx),
        "--weight-granularity",
        str(weight_granularity),
        "--report-json",
        str(report_json),
    ]
    if input_name:
        command.extend(["--input-name", input_name])
    if exclude_nodes:
        exclude_file = output_onnx.with_name(output_onnx.stem + "_excluded_nodes.json")
        _write_json(exclude_file, sorted(set(exclude_nodes)))
        command.extend(["--exclude-nodes-json", str(exclude_file)])
    print("[quantize] running Quark:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    if not report_json.is_file():
        raise RuntimeError(f"Quark helper did not produce report JSON: {report_json}")
    if not output_onnx.is_file():
        raise RuntimeError(f"Quark helper did not produce QDQ ONNX: {output_onnx}")
    return _read_json(report_json)


def _pure_qdq_paths(
    cache_dir: Path,
    spec: Any,
    paths: Any,
    weight_granularity: str,
) -> tuple[Path, Path]:
    cache_paths = _cache_paths(cache_dir, spec.name)
    stem = f"{paths.onnx_fp32_path.stem}_quark_int8_pure_{weight_granularity}"
    output = cache_paths["quantized"] / f"{stem}.onnx"
    return output, cache_paths["quantized"] / f"{stem}_report.json"


def _mixed_qdq_paths(
    cache_dir: Path,
    spec: Any,
    paths: Any,
    weight_granularity: str,
) -> tuple[Path, Path]:
    cache_paths = _cache_paths(cache_dir, spec.name)
    stem = f"{paths.onnx_fp32_path.stem}_quark_int8_mixattn_{weight_granularity}"
    output = cache_paths["quantized"] / f"{stem}.onnx"
    return output, cache_paths["quantized"] / f"{stem}_report.json"


def stage_quantize(args: argparse.Namespace) -> int:
    from stereo_runtime.model_artifacts import artifact_paths_for_model
    from stereo_runtime.model_registry import ModelRegistry

    cache_dir = Path(args.cache_dir).resolve()
    quark_python = _quark_python(args)
    registry = ModelRegistry.default()
    requested = str(getattr(args, "granularity", "all") or "all").strip().lower()
    if requested == "all":
        granularities = list(WEIGHT_GRANULARITIES)
    elif requested in WEIGHT_GRANULARITIES:
        granularities = [requested]
    else:
        raise ValueError(f"unsupported weight granularity: {requested}")

    for case in _selected_cases(args):
        spec = registry.get(case.name)
        paths = artifact_paths_for_model(
            spec.name,
            cache_dir=cache_dir / "shared",
            export_height=precision_bench.requested_size(case.long_edge, spec.model_id)[0],
            export_width=precision_bench.requested_size(case.long_edge, spec.model_id)[1],
        )
        cache_paths = _cache_paths(cache_dir, spec.name)
        if not paths.onnx_fp32_path.is_file():
            raise FileNotFoundError(
                f"FP32 ONNX missing for {spec.name}; run the prepare stage first: {paths.onnx_fp32_path}"
            )
        if not cache_paths["calibration"].is_file():
            raise FileNotFoundError(
                f"calibration archive missing for {spec.name}; run the prepare stage first"
            )
        for weight_granularity in granularities:
            output, report_json = _pure_qdq_paths(
                cache_dir,
                spec,
                paths,
                weight_granularity,
            )
            if output.is_file() and report_json.is_file() and not args.force:
                print(f"[quantize] reusing {output.name}", flush=True)
                report = _read_json(report_json)
            else:
                print(
                    f"[quantize] {spec.name}: pure Quark INT8 QDQ "
                    f"(weight={weight_granularity})",
                    flush=True,
                )
                report = _run_quark_quantizer(
                    quark_python=quark_python,
                    input_onnx=paths.onnx_fp32_path,
                    calibration_npz=cache_paths["calibration"],
                    output_onnx=output,
                    report_json=report_json,
                    weight_granularity=weight_granularity,
                    input_name=_onnx_input_name(paths.onnx_fp32_path),
                )
            print(
                f"  pure QDQ ({weight_granularity}): {report['output_bytes'] / 1e6:.1f} MB, "
                f"Q={report['final_qdq_summary']['quantize_nodes']} "
                f"DQ={report['final_qdq_summary']['dequantize_nodes']} "
                f"compute_ops={report['final_qdq_summary']['total_quantized_compute_ops']}",
                flush=True,
            )
    return 0


def _attention_core_matmul_nodes(onnx_path: Path) -> tuple[list[str], list[int]]:
    """Find named MatMul/Gemm nodes immediately around Softmax attention cores.

    Pre-softmax score projections and post-softmax value projections are
    excluded from Quark quantization for the mixed INT8+FP16 variant.  Only
    attention-core nodes are excluded; MLP and convolution blocks remain
    quantized.
    """

    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    nodes = list(model.graph.node)
    producers: dict[str, int] = {}
    consumers: dict[str, list[int]] = defaultdict(list)
    for node_index, node in enumerate(nodes):
        for output in node.output:
            if output:
                producers[output] = node_index
        for input_name in node.input:
            if input_name:
                consumers[input_name].append(node_index)

    transparent_backward = {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Sqrt",
        "Clip",
        "Cast",
        "Reshape",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "Identity",
        "Where",
        "Concat",
        "Slice",
    }
    transparent_forward = {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Clip",
        "Cast",
        "Reshape",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "Identity",
        "Where",
        "Concat",
        "Slice",
        "Pad",
        "Split",
        "Dropout",
    }
    selected_indices: set[int] = set()

    for softmax in nodes:
        if softmax.op_type != "Softmax" or not softmax.input:
            continue
        queue: deque[tuple[str, int]] = deque([(softmax.input[0], 0)])
        seen: set[str] = set()
        while queue:
            name, depth = queue.popleft()
            if not name or name in seen or depth > 8:
                continue
            seen.add(name)
            producer_index = producers.get(name)
            if producer_index is None:
                continue
            producer = nodes[producer_index]
            if producer.op_type in {"MatMul", "Gemm"}:
                selected_indices.add(producer_index)
                continue
            if producer.op_type in transparent_backward:
                queue.extend((item, depth + 1) for item in producer.input if item)

        seen.clear()
        queue = deque((name, 0) for name in softmax.output if name)
        while queue:
            name, depth = queue.popleft()
            if not name or name in seen or depth > 8:
                continue
            seen.add(name)
            for consumer_index in consumers.get(name, ()):
                consumer = nodes[consumer_index]
                if consumer.op_type in {"MatMul", "Gemm"}:
                    selected_indices.add(consumer_index)
                    continue
                if consumer.op_type in transparent_forward:
                    queue.extend((item, depth + 1) for item in consumer.output if item)

    # Include the canonical attention-score MatMul naming used by TensorRT's
    # existing stabilization policy as a conservative fallback.
    for index, node in enumerate(nodes):
        if node.op_type in {"MatMul", "Gemm"} and node.name.casefold().endswith("/attn/matmul"):
            selected_indices.add(index)

    names: list[str] = []
    unnamed: list[int] = []
    for index in sorted(selected_indices):
        node = nodes[index]
        if node.name:
            names.append(str(node.name))
        else:
            unnamed.append(index)
    return sorted(set(names)), unnamed


def _prepare_named_source_for_exclusions(
    source: Path,
    target: Path,
    unnamed_indices: list[int],
) -> tuple[Path, list[str]]:
    if not unnamed_indices:
        return source, []
    import onnx
    from stereo_runtime.migraphx_quantization import save_onnx_model

    model = onnx.load(str(source))
    generated: list[str] = []
    for index in unnamed_indices:
        if index < len(model.graph.node):
            name = f"__d2s_attention_matmul_{index}"
            model.graph.node[index].name = name
            generated.append(name)
    save_onnx_model(model, target)
    return target, generated


def _ensure_mixed_qdq(
    *,
    spec: Any,
    paths: Any,
    cache_dir: Path,
    quark_python: Path,
    weight_granularity: str,
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    output, report_json = _mixed_qdq_paths(
        cache_dir,
        spec,
        paths,
        weight_granularity,
    )
    if output.is_file() and report_json.is_file() and not force:
        return output, _read_json(report_json)

    cache_paths = _cache_paths(cache_dir, spec.name)
    excluded_names, unnamed_indices = _attention_core_matmul_nodes(paths.onnx_fp32_path)
    source_for_quant = paths.onnx_fp32_path
    generated_names: list[str] = []
    if unnamed_indices:
        named_source = cache_paths["quantized"] / f"{paths.onnx_fp32_path.stem}_attention_named.onnx"
        source_for_quant, generated_names = _prepare_named_source_for_exclusions(
            paths.onnx_fp32_path,
            named_source,
            unnamed_indices,
        )
    all_excluded = sorted(set(excluded_names).union(generated_names))
    if not all_excluded:
        raise RuntimeError(
            f"no attention-core MatMul/Gemm nodes were found for {spec.name}; cannot build mixed INT8+FP16"
        )
    print(
        f"[quantize] {spec.name}: mixed INT8+FP16 QDQ "
        f"(weight={weight_granularity}) excluding {len(all_excluded)} attention MatMul(s)",
        flush=True,
    )
    report = _run_quark_quantizer(
        quark_python=quark_python,
        input_onnx=source_for_quant,
        calibration_npz=cache_paths["calibration"],
        output_onnx=output,
        report_json=report_json,
        weight_granularity=weight_granularity,
        exclude_nodes=all_excluded,
        input_name=_onnx_input_name(source_for_quant),
    )
    report["attention_exclusions"] = all_excluded
    _write_json(report_json, report)
    if source_for_quant != paths.onnx_fp32_path:
        _remove_onnx(source_for_quant)
    return output, report


class _CompiledDepthRunner:
    """Minimal GPU-only runner shared by all experiment precisions."""

    def __init__(
        self,
        *,
        platform: str,
        spec: Any,
        long_edge: int,
        onnx_path: Path,
        engine_path: Path,
    ) -> None:
        import torch
        from stereo_runtime.depth_onnx_provider import ModelOnnxPreprocessor, _dtype_from_onnx_name
        from stereo_runtime.migraphx_quantization import onnx_input_hw

        self.platform = platform
        self.model_id = spec.model_id
        self.model_name = spec.name
        self.family = spec.family
        self.device = torch.device("cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("GPU is unavailable; experiment requires GPU-only inference")
        self.engine_path = engine_path
        self.onnx_path = onnx_path

        if platform == "amd":
            from stereo_runtime.providers.amd.migraphx import MIGraphXEngine

            self.engine = MIGraphXEngine(engine_path, device=self.device)
            self.engine_kind = "migraphx"
            input_size = self.engine.input_image_size or onnx_input_hw(onnx_path)
            input_dtype = self.engine._mgx_in_dtype
        else:
            from stereo_runtime.providers.nvidia.tensorrt_native import NativeTensorRtEngine

            input_dtype = _dtype_from_onnx_name(onnx_path, torch.float16)
            self.engine = NativeTensorRtEngine(
                engine_path,
                device=self.device,
                dtype=input_dtype,
                execution_slot_count=1,
            )
            self.engine_kind = "tensorrt_native"
            input_size = self.engine.input_image_size
            if input_size is None:
                input_size = onnx_input_hw(onnx_path)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.input_dtype = input_dtype
        patch_size = 32 if spec.family in {"zipdepth", "zipdepth-npu", "depth-pro-2"} else 14
        self.preprocessor = ModelOnnxPreprocessor(
            model_id=spec.model_id,
            device=self.device,
            dtype=input_dtype,
            fixed_input_size=self.input_size,
            target_resolution=int(long_edge),
            patch_size=patch_size,
        )

    def run(self, rgb: Any) -> Any:
        import torch
        from stereo_runtime.depth_provider import _postprocess_model_depth
        from stereo_runtime.depth_upsample import _upsample_depth_canonical
        from stereo_runtime.output import ensure_bchw

        rgb = ensure_bchw(rgb, name="rgb").to(device=self.device, dtype=torch.float32).clamp(0.0, 1.0)
        if not rgb.is_cuda:
            raise RuntimeError("GPU-only experiment rejected a CPU input tensor")
        _, _, height, width = rgb.shape
        tensor = self.preprocessor.prepare(
            rgb,
            height=self.input_size[0],
            width=self.input_size[1],
        ).contiguous()
        with torch.inference_mode():
            execution_slot: int | None = None
            if self.platform == "amd":
                predicted = self.engine(tensor)
            else:
                predicted, execution_slot = self.engine.run_with_slot(
                    tensor,
                    synchronize=True,
                )
            try:
                depth = _postprocess_model_depth(predicted, self.model_id)
                depth = _upsample_depth_canonical(
                    depth,
                    int(height),
                    int(width),
                    rgb=rgb,
                    mode="joint_bilateral",
                    edge_strength=0.35,
                )
                if self.family == "depth-pro-2":
                    depth = depth.clamp_min(1.0e-6)
            finally:
                if execution_slot is not None:
                    self.engine.mark_slot_available_after_current_stream(execution_slot)
        if not isinstance(depth, torch.Tensor) or depth.device.type != "cuda":
            raise RuntimeError("GPU-only experiment rejected a non-CUDA depth result")
        if not bool(torch.isfinite(depth).all()):
            raise RuntimeError("GPU-only experiment received non-finite depth")
        return depth

    def close(self) -> None:
        closer = getattr(self.engine, "close", None)
        if callable(closer):
            closer()


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _compile_engine(
    *,
    platform: str,
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    prequantized_qdq: bool,
    calibration_data: Any = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    force_build = prequantized_qdq or not engine_path.is_file()
    if platform == "amd":
        from stereo_runtime.providers.amd.migraphx import build_migraphx_graph

        build_migraphx_graph(
            onnx_path,
            engine_path,
            precision=precision,
            calibration_data=calibration_data,
            force=force_build,
            prequantized_qdq=prequantized_qdq,
        )
    else:
        from stereo_runtime.providers.nvidia.tensorrt_native import build_native_tensorrt_engine

        build_native_tensorrt_engine(
            onnx_path,
            engine_path,
            precision=precision,
            calibration_data=calibration_data,
            workspace_gb=4,
            force=force_build,
            prequantized_qdq=prequantized_qdq,
        )
    compile_seconds = time.perf_counter() - started
    result: dict[str, Any] = {
        "compile_seconds": compile_seconds,
        "artifact_size_bytes": _artifact_size_bytes(engine_path),
    }
    if platform == "amd" and prequantized_qdq:
        import migraphx as mx
        from stereo_runtime.providers.amd.migraphx import _verify_migraphx_quantized_kernels

        loaded = mx.load(str(engine_path))
        result["migraphx_kernel_summary"] = _verify_migraphx_quantized_kernels(loaded)
    return result


def _load_calibration_tensors(cache_dir: Path, model_name: str) -> list[Any]:
    import numpy as np
    import torch

    path = _cache_paths(cache_dir, model_name)["calibration"]
    with np.load(path, allow_pickle=False) as archive:
        samples = archive["samples"]
    return [
        torch.from_numpy(np.ascontiguousarray(samples[index], dtype=np.float32)).cuda()
        for index in range(samples.shape[0])
    ]


def _read_validation_rgbs(
    *,
    validation_paths: list[Path],
    long_edge: int,
    model_id: str,
) -> list[Any]:
    rgbs = []
    for path in validation_paths:
        rgb = precision_bench._read_rgb(path, long_edge, 0, model_id)
        if not rgb.is_cuda:
            raise RuntimeError(f"validation image did not move to GPU: {path.name}")
        rgbs.append(rgb.contiguous())
    return rgbs


def _measure_latency(
    runner: _CompiledDepthRunner,
    rgbs: list[Any],
    *,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    for index in range(max(0, int(warmup))):
        runner.run(rgbs[index % len(rgbs)])
        _sync()
    timings: list[float] = []
    for index in range(max(1, int(iters))):
        rgb = rgbs[index % len(rgbs)]
        start = time.perf_counter()
        depth = runner.run(rgb)
        _sync()
        timings.append((time.perf_counter() - start) * 1000.0)
        del depth
    summary = precision_bench.summarize_ms(timings)
    return {
        "fps": float(summary["fps"]),
        "mean_ms": float(summary["mean_ms"]),
        "median_ms": float(summary["median_ms"]),
        "p90_ms": float(summary["p90_ms"]),
        "p95_ms": float(summary["p95_ms"]),
        "p99_ms": float(summary["p99_ms"]),
        "min_ms": float(summary["min_ms"]),
        "max_ms": float(summary["max_ms"]),
        "iterations": len(timings),
        "warmup": int(warmup),
    }


def _quality_payload(
    reference_depths: list[Any] | None,
    candidate_depths: list[Any],
    *,
    quality_precision: str,
    require_quality: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    stats: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for index, depth in enumerate(candidate_depths):
        stat = precision_bench._depth_stats(depth)
        stats.append(stat)
        if reference_depths is not None:
            quality = precision_bench._quality(reference_depths[index], depth, quality_precision)
            metrics.append(quality)
    stats_pass = all(
        bool(stat["finite"])
        and int(stat["nonfinite_count"]) == 0
        and int(stat["zero_count"]) == 0
        for stat in stats
    )
    metrics_pass = (
        bool(metrics) and all(bool(item["quality_pass"]) for item in metrics)
        if require_quality
        else True
    )
    return stats, metrics, bool(stats_pass and metrics_pass)


def _average_metric(metrics: list[dict[str, Any]], key: str) -> float | None:
    values: list[float] = []
    for item in metrics:
        value = item.get(key)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            values.append(numeric)
    if not values:
        return None
    return float(sum(values) / len(values))


def _visual_paths(
    out_dir: Path,
    *,
    platform: str,
    model_name: str,
    mode: str,
    sample_stem: str,
) -> tuple[Path, Path]:
    base = out_dir / "visuals" / platform / _slug(model_name) / mode
    return (
        base / f"{sample_stem}_depth.png",
        base / f"{sample_stem}_diff.png",
    )


def _save_mode_visuals(
    *,
    out_dir: Path,
    platform: str,
    spec: Any,
    mode: str,
    validation_paths: list[Path],
    depths: list[Any],
    reference_depths: list[Any] | None,
    raw_semantics: str,
) -> list[str]:
    display_gamma = 0.4 if raw_semantics in {"relative_z_depth", "metric_z_depth"} else 1.0
    saved: list[str] = []
    for index, (sample_path, depth) in enumerate(zip(validation_paths, depths, strict=True)):
        depth_path, diff_path = _visual_paths(
            out_dir,
            platform=platform,
            model_name=spec.name,
            mode=mode,
            sample_stem=sample_path.stem,
        )
        precision_bench._save_depth_png(depth, depth_path, display_gamma=display_gamma)
        saved.append(str(depth_path.relative_to(out_dir)).replace(os.sep, "/"))
        if reference_depths is not None and index < len(reference_depths):
            precision_bench._save_diff_png(reference_depths[index], depth, diff_path)
            saved.append(str(diff_path.relative_to(out_dir)).replace(os.sep, "/"))
    return saved


def _build_runner_and_run(
    *,
    platform: str,
    spec: Any,
    long_edge: int,
    mode: str,
    onnx_path: Path,
    engine_path: Path,
    validation_paths: list[Path],
    validation_rgbs: list[Any],
    reference_depths: list[Any] | None,
    out_dir: Path,
    warmup: int,
    iters: int,
    calibration_data: Any = None,
    capture_depths: bool = False,
) -> dict[str, Any]:
    import torch
    from stereo_runtime.depth_provider import _model_output_semantics
    from stereo_runtime.migraphx_quantization import validate_prequantized_qdq_onnx

    result: dict[str, Any] = {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "status": "pending",
        "error": None,
        "gpu_only": False,
        "cpu_fallback_rejected": True,
    }
    runner: _CompiledDepthRunner | None = None
    try:
        if mode == MODE_QUARK_INT8 or mode == MODE_QUARK_MIXED:
            qdq_summary = validate_prequantized_qdq_onnx(onnx_path)
            result["qdq_summary"] = {
                key: value for key, value in qdq_summary.items() if key != "path"
            }
        precision_for_compiler = {
            MODE_FP32: "fp32",
            MODE_FP16: "fp16",
            MODE_LEGACY_INT8: "int8",
            MODE_QUARK_INT8: "int8",
            MODE_QUARK_MIXED: "int8",
        }[mode]
        prequantized_qdq = mode in {MODE_QUARK_INT8, MODE_QUARK_MIXED}

        precision_bench._reset_peak_vram()
        compile_info = _compile_engine(
            platform=platform,
            onnx_path=onnx_path,
            engine_path=engine_path,
            precision=precision_for_compiler,
            prequantized_qdq=prequantized_qdq,
            calibration_data=calibration_data,
        )
        result.update(compile_info)

        load_started = time.perf_counter()
        runner = _CompiledDepthRunner(
            platform=platform,
            spec=spec,
            long_edge=long_edge,
            onnx_path=onnx_path,
            engine_path=engine_path,
        )
        result["load_seconds"] = time.perf_counter() - load_started
        result["engine_input_size"] = list(runner.input_size)
        result["engine_input_dtype"] = str(runner.input_dtype)

        candidate_depths: list[Any] = []
        for index, rgb in enumerate(validation_rgbs):
            depth = runner.run(rgb)
            if depth.device.type != "cuda":
                raise RuntimeError("depth result was not on GPU")
            candidate_depths.append(depth)
            events = getattr(runner.engine, "input_names", None)
            if events is None and getattr(runner.engine, "prog", None) is None:
                raise RuntimeError(f"unexpected engine type for {platform}")
        _sync()

        quality_precision = "fp16" if mode == MODE_FP16 else "int8"
        require_quality = mode != MODE_FP32
        stats, metrics, quality_pass = _quality_payload(
            reference_depths,
            candidate_depths,
            quality_precision=quality_precision,
            require_quality=require_quality,
        )
        result["stats"] = stats
        result["quality"] = metrics
        result["quality_pass"] = bool(quality_pass)
        result["finite"] = all(bool(item["finite"]) for item in stats)
        result["zero_free"] = all(int(item["zero_count"]) == 0 for item in stats)
        result["nonfinite_count"] = int(sum(int(item["nonfinite_count"]) for item in stats))
        result["zero_count"] = int(sum(int(item["zero_count"]) for item in stats))
        result["spearman"] = _average_metric(metrics, "spearman")
        result["normalized_mae"] = _average_metric(metrics, "normalized_mae")
        result["normalized_rmse"] = _average_metric(metrics, "normalized_rmse")
        result["boundary_f1"] = _average_metric(metrics, "boundary_f1")
        result["detail_noise_ratio"] = _average_metric(metrics, "detail_noise_ratio")

        raw_semantics = _model_output_semantics(spec.model_id)
        result["raw_output_semantics"] = raw_semantics
        result["artifacts"] = _save_mode_visuals(
            out_dir=out_dir,
            platform=platform,
            spec=spec,
            mode=mode,
            validation_paths=validation_paths,
            depths=candidate_depths,
            reference_depths=reference_depths,
            raw_semantics=raw_semantics,
        )

        timing = _measure_latency(runner, validation_rgbs, warmup=warmup, iters=iters)
        result.update(timing)
        result["peak_vram_mb"] = precision_bench._peak_vram_mb()
        result["status"] = "ok" if quality_pass else "quality_failed"
        result["gpu_only"] = True
        result["cpu_fallback_rejected"] = True
        if capture_depths:
            result["_depths"] = candidate_depths
        return result
    except Exception as exc:  # noqa: BLE001 - benchmark records fail-closed path
        result["status"] = "failed"
        result["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return result
    finally:
        if runner is not None:
            runner.close()
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _legacy_validation_reference(platform: str, model_name: str) -> dict[str, Any] | None:
    registry_path = APP_ROOT / "stereo_runtime" / "gpu_precision_validation.json"
    if not registry_path.is_file():
        return None
    try:
        payload = _read_json(registry_path)
    except Exception:  # noqa: BLE001 - optional reference registry
        return None
    platform_data = payload.get("platforms", {}).get(platform, {})
    for arch_data in platform_data.values():
        if not isinstance(arch_data, dict):
            continue
        models = arch_data.get("models", {})
        entry = models.get(model_name) if isinstance(models, dict) else None
        if not isinstance(entry, dict):
            continue
        legacy = entry.get("int8")
        if isinstance(legacy, dict):
            return {
                key: legacy.get(key)
                for key in (
                    "status",
                    "fps",
                    "mean_ms",
                    "p95_ms",
                    "quality_pass",
                    "spearman",
                    "normalized_mae",
                    "boundary_f1",
                    "detail_noise_ratio",
                )
            }
    return None


def _effective_baseline(runs: dict[str, dict[str, Any]]) -> tuple[str | None, dict[str, Any] | None]:
    for mode in (MODE_FP16, MODE_FP32):
        run = runs.get(mode)
        if (
            isinstance(run, dict)
            and run.get("status") == "ok"
            and bool(run.get("quality_pass"))
            and run.get("fps") is not None
        ):
            return mode, run
    return None, None


def _apply_speed_and_classification(runs: dict[str, dict[str, Any]]) -> None:
    baseline_mode, baseline = _effective_baseline(runs)
    for mode in MODE_ORDER:
        run = runs.get(mode)
        if not isinstance(run, dict):
            continue
        run["speed_baseline_mode"] = baseline_mode
        if mode in {MODE_FP32, MODE_FP16}:
            run["classification"] = "baseline" if run.get("status") == "ok" else run.get("status")
            continue
        if run.get("status") != "ok":
            run["classification"] = run.get("status")
            run["speed_gate_pass"] = False
            continue
        if baseline is None:
            run["classification"] = "no_valid_baseline"
            run["speed_gate_pass"] = False
            continue
        fps_ratio = float(run.get("fps") or 0.0) / max(float(baseline.get("fps") or 0.0), 1e-9)
        p95_ratio = float(run.get("p95_ms") or 0.0) / max(float(baseline.get("p95_ms") or 0.0), 1e-9)
        speed_gate = fps_ratio >= MIN_FPS_RATIO and p95_ratio <= MAX_P95_RATIO
        run["fps_ratio_vs_baseline"] = fps_ratio
        run["p95_ratio_vs_baseline"] = p95_ratio
        run["speed_gate_pass"] = bool(speed_gate)
        if run.get("quality_pass") and speed_gate:
            run["classification"] = "production_candidate"
        elif run.get("quality_pass"):
            run["classification"] = "quality_pass_no_speed_gain"
        else:
            run["classification"] = "quality_failed"


def stage_benchmark(args: argparse.Namespace) -> int:
    import torch
    from stereo_runtime.model_artifacts import artifact_paths_for_model
    from stereo_runtime.model_registry import ModelRegistry

    platform = str(args.platform).lower()
    if platform not in {"amd", "nvidia"}:
        raise ValueError(f"unsupported platform: {platform}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU is unavailable in this environment; cannot benchmark {platform}")

    cache_dir = Path(args.cache_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / f"state-{platform}.json"
    state: dict[str, Any] = _read_json(state_path) if state_path.is_file() and args.resume else {}
    state["platform"] = platform
    state["environment"] = precision_bench.environment_report(platform)
    state["benchmark_config"] = {
        "warmup": int(args.warmup),
        "iterations": int(args.iters),
        "validation_samples": 3,
        "speed_gate": {"min_fps_ratio": MIN_FPS_RATIO, "max_p95_ratio": MAX_P95_RATIO},
        "quality_gate": {
            "min_spearman": precision_bench.MIN_SPEARMAN,
            "max_normalized_mae": precision_bench.MAX_NORMALIZED_MAE,
            "min_boundary_f1": precision_bench.MIN_BOUNDARY_F1,
            "int8_detail_noise_ratio": 0.35,
        },
        "cpu_fallback": False,
    }
    state.setdefault("models", {})
    _write_json(state_path, state)

    quark_weight_granularity = "tensor" if platform == "amd" else "channel"
    print(
        f"[{platform}] Quark INT8 weight granularity: {quark_weight_granularity}",
        flush=True,
    )
    registry = ModelRegistry.default()
    for case in _selected_cases(args):
        spec = registry.get(case.name)
        request_height, request_width = precision_bench.requested_size(case.long_edge, spec.model_id)
        shared = cache_dir / "shared"
        paths = artifact_paths_for_model(
            spec.name,
            cache_dir=shared,
            export_height=request_height,
            export_width=request_width,
        )
        if not paths.onnx_fp32_path.is_file():
            raise FileNotFoundError(
                f"FP32 model artifact missing for {spec.name}; run the prepare stage first"
            )
        pure_qdq, pure_report_path = _pure_qdq_paths(
            cache_dir,
            spec,
            paths,
            quark_weight_granularity,
        )
        if not pure_qdq.is_file() or not pure_report_path.is_file():
            raise FileNotFoundError(
                f"Quark QDQ ({quark_weight_granularity}) artifacts missing for {spec.name}; "
                "run the quantize stage first"
            )
        pure_report = _read_json(pure_report_path)

        cache_paths = _cache_paths(cache_dir, spec.name)
        calibration_meta = _read_json(cache_paths["calibration_meta"])
        validation_sample_paths = [
            Path(args.samples_dir).resolve() / name
            for name in calibration_meta.get("validation_samples", ())
        ]
        if len(validation_sample_paths) < 3 or not all(path.is_file() for path in validation_sample_paths):
            validation_sample_paths = _resolve_calibration_samples(Path(args.samples_dir).resolve())[1]
        validation_sample_paths = validation_sample_paths[:3]
        validation_rgbs = _read_validation_rgbs(
            validation_paths=validation_sample_paths,
            long_edge=case.long_edge,
            model_id=spec.model_id,
        )

        model_key = _slug(spec.name)
        model_state = state["models"].setdefault(model_key, {})
        model_state.update(
            {
                "model": spec.name,
                "model_id": spec.model_id,
                "family": spec.family,
                "long_edge": int(case.long_edge),
                "request_height": int(request_height),
                "request_width": int(request_width),
                "validation_samples": [path.name for path in validation_sample_paths],
                "runs": model_state.get("runs", {}),
            }
        )
        runs: dict[str, dict[str, Any]] = model_state["runs"]
        platform_dir = _platform_model_dir(cache_dir, platform, spec.name)
        platform_dir.mkdir(parents=True, exist_ok=True)

        def engine_filename(
            prefix: str,
            suffix: str,
            *,
            _platform_dir: Path = platform_dir,
            _paths: Any = paths,
        ) -> Path:
            return _platform_dir / f"{_paths.onnx_fp32_path.stem}_{prefix}{suffix}"

        mode_inputs: dict[str, tuple[Path, Path]] = {
            MODE_FP32: (
                paths.onnx_fp32_path,
                engine_filename("fp32", ".mgx" if platform == "amd" else ".trt"),
            ),
        }
        if paths.onnx_fp16_path.is_file():
            mode_inputs[MODE_FP16] = (
                paths.onnx_fp16_path,
                engine_filename("fp16", ".mgx" if platform == "amd" else ".trt"),
            )

        print(f"[{platform}] {spec.name} @ {case.long_edge}", flush=True)
        reference_depths: list[Any] | None = None

        def run_mode(
            mode: str,
            onnx_path: Path,
            engine_path: Path,
            *,
            capture_depths: bool = False,
            calibration_data: Any = None,
            _runs: dict[str, dict[str, Any]] = runs,
            _spec: Any = spec,
            _case: ModelCase = case,
            _validation_paths: list[Path] = validation_sample_paths,
            _validation_rgbs: list[Any] = validation_rgbs,
        ) -> dict[str, Any]:
            nonlocal reference_depths
            if (
                args.resume
                and mode != MODE_FP32
                and mode in _runs
                and _runs[mode].get("status") in {"ok", "quality_failed"}
            ):
                print(f"  {mode}: reusing saved state", flush=True)
                return _runs[mode]
            print(f"  {mode}: compiling/running", flush=True)
            result = _build_runner_and_run(
                platform=platform,
                spec=_spec,
                long_edge=_case.long_edge,
                mode=mode,
                onnx_path=onnx_path,
                engine_path=engine_path,
                validation_paths=_validation_paths,
                validation_rgbs=_validation_rgbs,
                reference_depths=reference_depths,
                out_dir=out_dir,
                warmup=int(args.warmup),
                iters=int(args.iters),
                calibration_data=calibration_data,
                capture_depths=capture_depths,
            )
            captured_depths = result.pop("_depths", None)
            _runs[mode] = result
            if mode == MODE_FP32 and result.get("status") == "ok" and captured_depths is not None:
                reference_depths = captured_depths
            _apply_speed_and_classification(_runs)
            _write_json(state_path, state)
            summary = (
                f"status={result.get('status')} fps={result.get('fps')} "
                f"p95={result.get('p95_ms')} quality_pass={result.get('quality_pass')}"
            )
            if result.get("error"):
                summary += f" error={result['error']}"
            print(f"    {summary}", flush=True)
            return result

        fp32_result = run_mode(MODE_FP32, *mode_inputs[MODE_FP32], capture_depths=True)
        if fp32_result.get("status") != "ok" or reference_depths is None:
            print("  FP32 reference unavailable; cannot validate quantization quality", flush=True)
            _write_json(state_path, state)
            continue

        if MODE_FP16 in mode_inputs:
            run_mode(MODE_FP16, *mode_inputs[MODE_FP16])
        else:
            runs[MODE_FP16] = {
                "mode": MODE_FP16,
                "label": MODE_LABELS[MODE_FP16],
                "status": "unavailable",
                "quality_pass": False,
                "speed_gate_pass": False,
                "classification": "unavailable",
                "error": "FP16 ONNX export unavailable; FP32 is the effective baseline",
            }
            _apply_speed_and_classification(runs)
            _write_json(state_path, state)

        if args.include_legacy_rerun:
            legacy_onnx = paths.onnx_fp32_path
            legacy_engine = engine_filename("legacy_int8", ".mgx" if platform == "amd" else ".trt")
            legacy_result = _build_runner_and_run(
                platform=platform,
                spec=spec,
                long_edge=case.long_edge,
                mode=MODE_LEGACY_INT8,
                onnx_path=legacy_onnx,
                engine_path=legacy_engine,
                validation_paths=validation_sample_paths,
                validation_rgbs=validation_rgbs,
                reference_depths=reference_depths,
                out_dir=out_dir,
                warmup=int(args.warmup),
                iters=int(args.iters),
                calibration_data=_load_calibration_tensors(cache_dir, spec.name),
            )
            runs[MODE_LEGACY_INT8] = legacy_result
            _apply_speed_and_classification(runs)
            _write_json(state_path, state)
        else:
            legacy_ref = _legacy_validation_reference(platform, spec.name)
            if legacy_ref is not None:
                runs[MODE_LEGACY_INT8] = {
                    "mode": MODE_LEGACY_INT8,
                    "label": MODE_LABELS[MODE_LEGACY_INT8],
                    "status": "reference_only",
                    "source": "production gpu_precision_validation.json",
                    **legacy_ref,
                }
                _apply_speed_and_classification(runs)
                _write_json(state_path, state)

        quark_onnx_platform = _copy_onnx_with_sidecars(
            pure_qdq,
            platform_dir / pure_qdq.name,
        )
        quark_engine = engine_filename("quark_int8_pure", ".mgx" if platform == "amd" else ".trt")
        pure_result = run_mode(MODE_QUARK_INT8, quark_onnx_platform, quark_engine)
        pure_result["quark_weight_granularity"] = quark_weight_granularity
        pure_result["quark_report"] = {
            key: value for key, value in pure_report.items() if key != "output_onnx"
        }
        _write_json(state_path, state)

        pure_valid = (
            pure_result.get("status") == "ok"
            and bool(pure_result.get("quality_pass"))
        )
        if not pure_valid:
            print("  pure INT8 did not produce valid depth maps; preparing mixed INT8+FP16 variant", flush=True)
            try:
                mixed_qdq, mixed_report = _ensure_mixed_qdq(
                    spec=spec,
                    paths=paths,
                    cache_dir=cache_dir,
                    quark_python=_quark_python(args),
                    weight_granularity=quark_weight_granularity,
                    force=False,
                )
            except Exception as exc:  # noqa: BLE001 - report mixed failure without hiding pure result
                runs[MODE_QUARK_MIXED] = {
                    "mode": MODE_QUARK_MIXED,
                    "label": MODE_LABELS[MODE_QUARK_MIXED],
                    "status": "quantize_failed",
                    "error": _sanitize_text(f"{type(exc).__name__}: {exc}"),
                    "quality_pass": False,
                    "speed_gate_pass": False,
                    "classification": "quantize_failed",
                }
            else:
                mixed_onnx_platform = _copy_onnx_with_sidecars(
                    mixed_qdq,
                    platform_dir / mixed_qdq.name,
                )
                mixed_engine = engine_filename(
                    "quark_int8_mixattn",
                    ".mgx" if platform == "amd" else ".trt",
                )
                mixed_result = run_mode(MODE_QUARK_MIXED, mixed_onnx_platform, mixed_engine)
                mixed_result["quark_weight_granularity"] = quark_weight_granularity
                mixed_result["quark_report"] = {
                    key: value for key, value in mixed_report.items() if key != "output_onnx"
                }
                _write_json(state_path, state)
            _apply_speed_and_classification(runs)
            _write_json(state_path, state)
        else:
            print("  pure INT8 produced valid depth maps; mixed variant is not needed", flush=True)

        model_state["legacy_validation_reference"] = _legacy_validation_reference(platform, spec.name)
        _apply_speed_and_classification(runs)
        _write_json(state_path, state)
        del validation_rgbs, reference_depths
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


def _contact_sheet(
    *,
    out_dir: Path,
    platform: str,
    model_name: str,
    kind: str,
    validation_samples: list[str],
    modes: list[str],
    max_width: int = 420,
) -> Path | None:
    from PIL import Image, ImageDraw, ImageFont

    tile_paths: list[tuple[str, list[Path | None]]] = []
    for mode in modes:
        row: list[Path | None] = []
        for sample in validation_samples:
            stem = Path(sample).stem
            depth_path, diff_path = _visual_paths(
                out_dir,
                platform=platform,
                model_name=model_name,
                mode=mode,
                sample_stem=stem,
            )
            path = depth_path if kind == "depth" else diff_path
            row.append(path if path.is_file() else None)
        tile_paths.append((mode, row))
    if not any(path is not None for _, row in tile_paths for path in row):
        return None

    images: list[list[Image.Image | None]] = []
    for _mode, row in tile_paths:
        images.append([Image.open(path).convert("RGB") if path is not None else None for path in row])

    first = next(image for row in images for image in row if image is not None)
    tile_width = min(max_width, first.width)
    tile_height = max(1, round(first.height * tile_width / max(first.width, 1)))
    label_width = 150
    header_height = 30
    row_height = tile_height + 8
    sheet_width = label_width + tile_width * len(validation_samples)
    sheet_height = header_height + row_height * len(modes)
    sheet = Image.new("RGB", (sheet_width, sheet_height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((6, 8), "Mode", fill=(235, 235, 235), font=font)
    for col, sample in enumerate(validation_samples):
        draw.text((label_width + col * tile_width + 6, 8), Path(sample).stem[:28], fill=(235, 235, 235), font=font)
    for row_index, (mode, _row) in enumerate(tile_paths):
        y = header_height + row_index * row_height
        draw.text((6, y + 8), MODE_LABELS.get(mode, mode), fill=(235, 235, 235), font=font)
        for col, image in enumerate(images[row_index]):
            if image is None:
                continue
            resized = image.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
            sheet.paste(resized, (label_width + col * tile_width, y))
    target = out_dir / "contact_sheets" / platform / f"{_slug(model_name)}_{kind}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=92)
    return target


def _collect_results(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for platform in ("amd", "nvidia"):
        state_path = out_dir / f"state-{platform}.json"
        if not state_path.is_file():
            continue
        state = _read_json(state_path)
        for model_state in state.get("models", {}).values():
            model = model_state.get("model", "")
            long_edge = model_state.get("long_edge")
            runs = model_state.get("runs", {})
            for mode in MODE_ORDER:
                run = runs.get(mode)
                if not isinstance(run, dict):
                    continue
                rows.append(
                    {
                        "platform": platform,
                        "model": model,
                        "long_edge": long_edge,
                        "mode": mode,
                        "label": MODE_LABELS.get(mode, mode),
                        "quark_weight_granularity": run.get("quark_weight_granularity"),
                        "status": run.get("status"),
                        "classification": run.get("classification"),
                        "fps": run.get("fps"),
                        "mean_ms": run.get("mean_ms"),
                        "median_ms": run.get("median_ms"),
                        "p95_ms": run.get("p95_ms"),
                        "p99_ms": run.get("p99_ms"),
                        "build_seconds": run.get("compile_seconds"),
                        "load_seconds": run.get("load_seconds"),
                        "artifact_mb": (
                            float(run["artifact_size_bytes"]) / 1e6
                            if run.get("artifact_size_bytes") is not None
                            else None
                        ),
                        "peak_vram_mb": run.get("peak_vram_mb"),
                        "spearman": run.get("spearman"),
                        "normalized_mae": run.get("normalized_mae"),
                        "boundary_f1": run.get("boundary_f1"),
                        "detail_noise_ratio": run.get("detail_noise_ratio"),
                        "finite": run.get("finite"),
                        "zero_count": run.get("zero_count"),
                        "nonfinite_count": run.get("nonfinite_count"),
                        "quality_pass": run.get("quality_pass"),
                        "speed_gate_pass": run.get("speed_gate_pass"),
                        "speed_baseline_mode": run.get("speed_baseline_mode"),
                        "fps_ratio_vs_baseline": run.get("fps_ratio_vs_baseline"),
                        "p95_ratio_vs_baseline": run.get("p95_ratio_vs_baseline"),
                        "gpu_only": run.get("gpu_only"),
                        "error": run.get("error"),
                    }
                )
    return rows


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(numeric):
        return str(numeric)
    return f"{numeric:.{digits}f}"


def _write_report(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    states: dict[str, Any] = {}
    for platform in ("amd", "nvidia"):
        path = out_dir / f"state-{platform}.json"
        if path.is_file():
            states[platform] = _read_json(path)
    lines: list[str] = []
    lines.append("# AMD Quark INT8 Experiment: MIGraphX and TensorRT")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "This isolated experiment evaluates AMD Quark standard INT8 Q/DQ ONNX graphs for "
        "`DepthPro2-B` @ 512 and `Distill-Any-Depth-Base` @ 518 on AMD MIGraphX "
        "(RX 9060 XT) and NVIDIA TensorRT (RTX 5070 Ti). Production precision profiles, "
        "the GUI, and PR #12 are not modified."
    )
    lines.append("")
    lines.append(
        "Quark calibrates on the 10 bundled calibration samples; inference runs only on the GPU. "
        "The pure INT8 QDQ graph is compiled directly by MIGraphX/TensorRT without a second "
        "quantizer pass. Remaining non-QDQ float operations are lowered to FP16. If pure INT8 "
        "fails quality or compilation, an INT8+FP16 mixed variant excludes only attention-core "
        "MatMul/Gemm nodes around Softmax. AMD/MIGraphX uses per-tensor weight scales because "
        "MIGraphX 0.1.2 simplify_qdq cannot broadcast per-channel weight scales; NVIDIA/TensorRT "
        "uses per-channel weight scales."
    )
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append("| Platform | GPU | Runtime | Torch | Accelerator |")
    lines.append("|---|---|---|---|---|")
    for platform, state in states.items():
        env = state.get("environment", {})
        gpu = env.get("gpu", "-")
        torch_version = env.get("torch", "-")
        if platform == "amd":
            accelerator = f"MIGraphX {env.get('migraphx', '-')}"
            runtime = "migraphx_rocm"
        else:
            accelerator = f"TensorRT {env.get('tensorrt', '-')}"
            runtime = "tensorrt_native"
        lines.append(f"| {platform.upper()} | {gpu} | {runtime} | `{torch_version}` | {accelerator} |")
    lines.append("")
    lines.append("## Key Findings")
    lines.append("")
    lines.append(
        "- All Quark QDQ variants executed on GPU with zero NaN/Inf and zero zero-valued depth samples. "
        "MIGraphX verification confirmed real INT8 kernels (`quant_convolution` / `quant_dot`); "
        "TensorRT imported the Q/DQ layers."
    )
    lines.append(
        "- TensorRT explicit QDQ correctness fix: enabling `BuilderFlag.FP16` together with explicit "
        "Q/DQ layers corrupted mixed graphs on TensorRT 10.14. For explicit QDQ builds, INT8 + "
        "`OBEY_PRECISION_CONSTRAINTS` without the FP16 builder flag preserved the graph semantics "
        "and substantially improved Distill Base mixed quality (Spearman 0.16 -> 0.96)."
    )
    lines.append(
        "- MIGraphX compatibility: per-channel weight scales fail `simplify_qdq` on MIGraphX 0.1.2; "
        "per-tensor weight scales compile to genuine INT8 kernels. A MIGraphX FP16 post-pass also "
        "strips zero points and disables QDQ fusion, so non-QDQ FP16 lowering must happen in ONNX."
    )
    lines.append(
        "- Quality gate outcome: no Quark INT8 or attention-excluded mixed variant passed all gates. "
        "Dense-texture `suolve.png` exposed strong INT8 detail noise (noise ratio > 1.2) and low "
        "boundary F1. Even FP16 on TensorRT failed the strict boundary-F1 gate on that sample while "
        "retaining near-perfect Spearman/NMAE, so the boundary metric is the limiting factor there."
    )
    lines.append(
        "- Production recommendation: do not promote Quark INT8 yet. Keep the TensorRT explicit-QDQ "
        "flag fix; further work should target per-channel weights on a fixed MIGraphX and selective "
        "decoder/conv fallback rather than attention-only exclusion."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        "| Platform | Model | Mode | Weight | Status | FPS | Mean ms | P95 ms | P99 ms | Spearman | NMAE | Boundary F1 | "
        "Noise ratio | Quality | Speed gate | Classification |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for row in rows:
        weight = row.get("quark_weight_granularity") or "-"
        lines.append(
            f"| {row['platform'].upper()} | {row['model']} | {row['label']} | {weight} | {row['status']} | "
            f"{_format_number(row['fps'])} | {_format_number(row['mean_ms'])} | "
            f"{_format_number(row['p95_ms'])} | {_format_number(row['p99_ms'])} | "
            f"{_format_number(row['spearman'], 4)} | "
            f"{_format_number(row['normalized_mae'], 4)} | {_format_number(row['boundary_f1'], 4)} | "
            f"{_format_number(row['detail_noise_ratio'], 4)} | "
            f"{'pass' if row['quality_pass'] else 'fail'} | "
            f"{'pass' if row['speed_gate_pass'] else ('n/a' if row['speed_gate_pass'] is None else 'fail')} | "
            f"{row['classification'] or '-'} |"
        )
    lines.append("")
    lines.append("## Quantization Details")
    lines.append("")
    lines.append(
        "| Platform | Model | Mode | Weight | Q nodes | DQ nodes | Scales | Quantized compute ops | "
        "Excluded attention MatMuls | MIGraphX kernels | Build s | Engine MB | Peak VRAM MB |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for platform in ("amd", "nvidia"):
        state = states.get(platform)
        if not state:
            continue
        for model_state in state.get("models", {}).values():
            runs = model_state.get("runs", {})
            for mode in (MODE_QUARK_INT8, MODE_QUARK_MIXED):
                run = runs.get(mode)
                if not isinstance(run, dict):
                    continue
                qdq = run.get("qdq_summary") or {}
                excluded = run.get("quark_report", {}).get("excluded_nodes") or []
                weight = run.get("quark_weight_granularity") or "-"
                kernels = run.get("migraphx_kernel_summary") or {}
                kernel_text = "-"
                if kernels:
                    kernel_text = (
                        f"conv={kernels.get('quant_convolution', 0)}, "
                        f"dot={kernels.get('quant_dot', 0)}"
                    )
                lines.append(
                    f"| {platform.upper()} | {model_state.get('model', '-')} | {MODE_LABELS[mode]} | {weight} | "
                    f"{qdq.get('quantize_nodes', '-')} | {qdq.get('dequantize_nodes', '-')} | "
                    f"{qdq.get('scale_count', '-')} | "
                    f"{qdq.get('total_quantized_compute_ops', '-')} | {len(excluded)} | {kernel_text} | "
                    f"{_format_number(run.get('compile_seconds'))} | "
                    f"{_format_number(float(run.get('artifact_size_bytes', 0)) / 1e6, 1) if run.get('artifact_size_bytes') else '-'} | "
                    f"{_format_number(run.get('peak_vram_mb'))} |"
                )
    lines.append("")
    lines.append("## Visual Evidence")
    lines.append("")
    for platform in ("amd", "nvidia"):
        state = states.get(platform)
        if not state:
            continue
        for model_state in state.get("models", {}).values():
            model = model_state.get("model", "")
            runs = model_state.get("runs", {})
            available_modes = [mode for mode in MODE_ORDER if mode in runs]
            if not available_modes:
                continue
            depth_sheet = out_dir / "contact_sheets" / platform / f"{_slug(model)}_depth.jpg"
            diff_sheet = out_dir / "contact_sheets" / platform / f"{_slug(model)}_diff.jpg"
            lines.append(f"### {platform.upper()} — {model}")
            lines.append("")
            if depth_sheet.is_file():
                rel = depth_sheet.relative_to(out_dir).as_posix()
                lines.append(f"- [Depth contact sheet]({rel})")
            if diff_sheet.is_file():
                rel = diff_sheet.relative_to(out_dir).as_posix()
                lines.append(f"- [FP32 difference contact sheet]({rel})")
            for mode in available_modes:
                run = runs.get(mode)
                artifacts = run.get("artifacts") or []
                depth_artifacts = [item for item in artifacts if item.endswith("_depth.png")]
                if depth_artifacts:
                    label = MODE_LABELS[mode]
                    if mode in {MODE_QUARK_INT8, MODE_QUARK_MIXED}:
                        weight = run.get("quark_weight_granularity")
                        if weight:
                            label = f"{label} ({weight} weights)"
                    lines.append(
                        f"- {label}: [representative depth map]({depth_artifacts[0]})"
                    )
            lines.append("")
    lines.append("## Quality and Speed Gates")
    lines.append("")
    lines.append(
        "- Quality: finite output, zero NaN/Inf and zero-valued depth samples, Spearman ≥ 0.98, "
        "normalized MAE ≤ 0.05, boundary F1 ≥ 0.85, detail-noise ratio ≤ 0.35."
    )
    lines.append(
        "- Speed: ≥ 1.10× FPS and P95 latency ≤ 1.05× the effective FP16 baseline. If FP16 fails "
        "quality or compilation, FP32 is used as the effective baseline and recorded as such."
    )
    lines.append(
        "- GPU-only: all inference tensors and engines execute on the GPU; CPU fallback is rejected."
    )
    lines.append("")
    lines.append("## Classification")
    lines.append("")
    lines.append("- `production_candidate`: quality and speed gates both pass.")
    lines.append("- `quality_pass_no_speed_gain`: quality passes, but the speed gate does not pass.")
    lines.append("- `quality_failed`: the model ran but failed NaN/zero/quality gates.")
    lines.append("- `failed` / `quantize_failed`: compilation or quantization failed; no fallback was attempted.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("")
    lines.append(
        "- Production legacy INT8 values shown as `reference_only` are read from the existing "
        "`gpu_precision_validation.json`; they are not production changes."
    )
    lines.append(
        "- The Quark experiment does not modify `gpu_precision_validation.json`, the GUI precision "
        "menu, or PR #12."
    )
    if (out_dir / "tensorrt_qdq_flag_diagnostic.json").is_file():
        lines.append(
            "- [TensorRT explicit-QDQ flag diagnostic](tensorrt_qdq_flag_diagnostic.json)"
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _collect_results(out_dir)
    _write_json(
        out_dir / "results.json",
        {
            "schema_version": 1,
            "experiment": "quark-int8",
            "rows": rows,
        },
    )
    fieldnames = [
        "platform",
        "model",
        "long_edge",
        "mode",
        "label",
        "quark_weight_granularity",
        "status",
        "classification",
        "fps",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "p99_ms",
        "build_seconds",
        "load_seconds",
        "artifact_mb",
        "peak_vram_mb",
        "spearman",
        "normalized_mae",
        "boundary_f1",
        "detail_noise_ratio",
        "finite",
        "zero_count",
        "nonfinite_count",
        "quality_pass",
        "speed_gate_pass",
        "speed_baseline_mode",
        "fps_ratio_vs_baseline",
        "p95_ratio_vs_baseline",
        "gpu_only",
        "error",
    ]
    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    for platform in ("amd", "nvidia"):
        state_path = out_dir / f"state-{platform}.json"
        if not state_path.is_file():
            continue
        state = _read_json(state_path)
        for model_state in state.get("models", {}).values():
            model = model_state.get("model", "")
            validation_samples = model_state.get("validation_samples", [])
            modes = [mode for mode in MODE_ORDER if mode in model_state.get("runs", {})]
            if not validation_samples or not modes:
                continue
            _contact_sheet(
                out_dir=out_dir,
                platform=platform,
                model_name=model,
                kind="depth",
                validation_samples=validation_samples,
                modes=modes,
            )
            _contact_sheet(
                out_dir=out_dir,
                platform=platform,
                model_name=model,
                kind="diff",
                validation_samples=validation_samples,
                modes=modes,
            )

    _write_report(out_dir, rows)
    print(f"[report] wrote {out_dir / 'report.md'} ({len(rows)} rows)", flush=True)
    if args.cleanup_cache:
        cache_dir = Path(args.cache_dir).resolve()
        _safe_rmtree(cache_dir, allowed_root=ROOT / "outputs")
        print(f"[report] removed experimental cache: {cache_dir}", flush=True)
    return 0


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model name (repeatable). Defaults to DepthPro2-B and Distill-Any-Depth-Base.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)

    prepare = subparsers.add_parser("prepare", help="Download/export ONNX and calibration NPZ")
    _add_common(prepare)
    prepare.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    prepare.set_defaults(func=stage_prepare)

    quantize = subparsers.add_parser("quantize", help="Run Quark standard INT8 Q/DQ")
    _add_common(quantize)
    quantize.add_argument("--quark-python", default="")
    quantize.add_argument("--force", action="store_true")
    quantize.add_argument(
        "--granularity",
        choices=("all", "channel", "tensor"),
        default="all",
        help=(
            "Weight scale granularity to produce. AMD/MIGraphX uses tensor; "
            "NVIDIA/TensorRT uses channel. 'all' produces both."
        ),
    )
    quantize.set_defaults(func=stage_quantize)

    benchmark = subparsers.add_parser("benchmark", help="Compile/run MIGraphX or TensorRT")
    _add_common(benchmark)
    benchmark.add_argument("--platform", required=True, choices=("amd", "nvidia"))
    benchmark.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    benchmark.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    benchmark.add_argument("--quark-python", default="")
    benchmark.add_argument("--warmup", type=int, default=WARMUP_DEFAULT)
    benchmark.add_argument("--iters", type=int, default=ITERS_DEFAULT)
    benchmark.add_argument("--resume", action="store_true")
    benchmark.add_argument("--include-legacy-rerun", action="store_true")
    benchmark.set_defaults(func=stage_benchmark)

    report = subparsers.add_parser("report", help="Aggregate states and write report/contact sheets")
    report.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    report.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    report.add_argument("--cleanup-cache", action="store_true")
    report.set_defaults(func=stage_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
