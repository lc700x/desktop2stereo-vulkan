#!/usr/bin/env python3
"""Run AMD Quark standard INT8 Q/DQ quantization for the D2S experiment.

This helper is executed with an isolated Quark virtual environment.  It uses
Quark's standard ONNX Q/DQ pipeline (no vendor-specific MX/BFP custom ops),
validates the result, and lowers the remaining non-quantized float operators to
FP16. Per-tensor weights are required for MIGraphX 0.1.2; per-channel weights are
used for TensorRT.

Example:
    quark-venv/bin/python scripts/benchmark/quark_quantize_onnx.py \
        --input-onnx model_fp32.onnx \
        --calibration-npz calibration.npz \
        --output-onnx model_fp32_quark_int8.onnx
"""

from __future__ import annotations

import argparse
import importlib.abc
import importlib.machinery
import json
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = ROOT / "src" / "desktop2stereo"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


class _QuarkCustomOpsLoader(importlib.abc.Loader):
    """Minimal stand-in for Quark's optional MX/BFP custom-op extension.

    ``quark.onnx`` initializes a JIT-compiled native custom-ops extension at
    import time even when only standard INT8 Q/DQ is requested.  That extension
    is not needed for standard QuantizeLinear/DequantizeLinear graphs and its
    JIT build requires a GPU toolchain (CUDA or ROCm).  The experiment runs
    standard QDQ only, so this loader prevents unrelated native compilation
    while leaving the rest of Quark unmodified.
    """

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        module = types.ModuleType(spec.name)
        module._COP_DOMAIN = "com.amd.quark"
        module._COP_VERSION = 1
        module._COP_QUANT_OP_NAME = "ExtendedQuantizeLinear"
        module._COP_DEQUANT_OP_NAME = "ExtendedDequantizeLinear"
        module._COP_IN_OP_NAME = "ExtendedInstanceNormalization"
        module._COP_LSTM_OP_NAME = "ExtendedLSTM"
        module._COP_BFP_OP_NAME = "BFPQuantizeDequantize"
        module._COP_MX_OP_NAME = "MXQuantizeDequantize"

        def _disabled(*_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError(
                "Quark custom ops are disabled for standard INT8 QDQ quantization"
            )

        module.get_library_path = _disabled
        module.get_legacy_torch_library_path = _disabled
        return module

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class _QuarkCustomOpsFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        del path, target
        if fullname == "quark.onnx.operators.custom_ops":
            return importlib.machinery.ModuleSpec(
                fullname,
                _QuarkCustomOpsLoader(),
                is_package=True,
            )
        return None


def _install_quark_standard_qdq_environment() -> None:
    finder = _QuarkCustomOpsFinder()
    sys.meta_path.insert(0, finder)


def _onnx_input_name(path: Path) -> str:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        names = [item.name for item in inputs]
        raise ValueError(f"expected one ONNX input, found {names}")
    return str(inputs[0].name)


def _load_calibration_samples(
    npz_path: Path,
    *,
    input_name: str,
) -> list[Any]:
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as archive:
        keys = list(archive.files)
        if "samples" in keys:
            samples = archive["samples"]
        elif input_name in keys:
            samples = archive[input_name]
        elif len(keys) == 1:
            samples = archive[keys[0]]
        else:
            raise ValueError(
                f"calibration archive must contain 'samples' or {input_name!r}; found {keys}"
            )
    if samples.ndim < 2 or samples.shape[0] < 1:
        raise ValueError(f"calibration samples have invalid shape {samples.shape}")
    return [np.ascontiguousarray(samples[index], dtype=np.float32) for index in range(samples.shape[0])]


def _make_calibration_reader(input_name: str, samples: list[Any]) -> Any:
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    class _NumpyCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._index = 0

        def get_next(self) -> dict[str, Any] | None:
            if self._index >= len(samples):
                return None
            sample = samples[self._index]
            self._index += 1
            return {input_name: sample}

        def rewind(self) -> None:
            self._index = 0

    return _NumpyCalibrationReader()


def _excluded_nodes(args: argparse.Namespace) -> list[str]:
    excluded = [str(item) for item in (args.exclude_node or ()) if str(item)]
    if args.exclude_nodes_json:
        payload = json.loads(Path(args.exclude_nodes_json).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("excluded_nodes", payload.get("exclude", []))
        if not isinstance(payload, list):
            raise ValueError("--exclude-nodes-json must contain a JSON list")
        excluded.extend(str(item) for item in payload if str(item))
    return sorted(set(excluded))


def _remove_onnx(path: Path) -> None:
    for candidate in (path, path.with_name(path.name + ".data")):
        candidate.unlink(missing_ok=True)


def _output_bytes(path: Path) -> int:
    total = path.stat().st_size if path.is_file() else 0
    sidecar = path.with_name(path.name + ".data")
    if sidecar.is_file():
        total += sidecar.stat().st_size
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-onnx", required=True, type=Path)
    parser.add_argument("--output-onnx", required=True, type=Path)
    parser.add_argument(
        "--migraphx-output-onnx",
        type=Path,
        help="Optional diagnostic copy of the raw Quark graph before FP16 lowering.",
    )
    parser.add_argument("--calibration-npz", required=True, type=Path)
    parser.add_argument("--input-name", default="")
    parser.add_argument("--exclude-node", action="append", default=[])
    parser.add_argument("--exclude-nodes-json", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument(
        "--weight-granularity",
        choices=("channel", "tensor"),
        default="channel",
        help=(
            "INT8 weight scale granularity. TensorRT supports per-channel; "
            "MIGraphX 0.1.2 simplify_qdq requires per-tensor weight scales."
        ),
    )
    parser.add_argument(
        "--skip-fp16-lowering",
        action="store_true",
        help="Keep the raw Quark graph (debug only; production experiment always lowers non-QDQ ops).",
    )
    args = parser.parse_args(argv)

    if not args.input_onnx.is_file():
        raise FileNotFoundError(f"input ONNX not found: {args.input_onnx}")
    if not args.calibration_npz.is_file():
        raise FileNotFoundError(f"calibration archive not found: {args.calibration_npz}")

    _install_quark_standard_qdq_environment()

    import numpy as np  # noqa: F401 - ensure the calibration runtime is present
    import onnx
    import quark
    import quark.onnx as quark_onnx
    from stereo_runtime.migraphx_quantization import (
        _restore_qdq_conv_biases,
        lower_onnx_float_ops_to_fp16,
        remove_onnx_with_external_data,
        save_onnx_model,
        validate_prequantized_qdq_onnx,
    )

    output = args.output_onnx.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_output = output.with_name(f"{output.stem}.quark_raw{output.suffix}")
    _remove_onnx(raw_output)
    remove_onnx_with_external_data(output)
    if args.migraphx_output_onnx is not None:
        remove_onnx_with_external_data(args.migraphx_output_onnx)

    input_name = args.input_name.strip() or _onnx_input_name(args.input_onnx)
    samples = _load_calibration_samples(args.calibration_npz, input_name=input_name)
    reader = _make_calibration_reader(input_name, samples)
    excluded_nodes = _excluded_nodes(args)

    config = quark_onnx.QConfig(
        global_config=quark_onnx.QLayerConfig(
            input_tensors=quark_onnx.Int8Spec(
                symmetric=True,
                scale_type=quark_onnx.ScaleType.Float32,
                calibration_method=quark_onnx.CalibMethod.LayerwisePercentile,
                quant_granularity=quark_onnx.QuantGranularity.Tensor,
            ),
            weight=quark_onnx.Int8Spec(
                symmetric=True,
                scale_type=quark_onnx.ScaleType.Float32,
                calibration_method=quark_onnx.CalibMethod.LayerwisePercentile,
                quant_granularity=(
                    quark_onnx.QuantGranularity.Channel
                    if args.weight_granularity == "channel"
                    else quark_onnx.QuantGranularity.Tensor
                ),
            ),
        ),
        exclude=excluded_nodes,
        use_external_data_format=True,
        extra_options={
            "ForceQuantizeNoInputCheck": True,
            "OpTypesToQuantize": ["Conv", "MatMul", "Gemm"],
            "ExtraOpTypesToQuantize": [],
            "ExecutionProviders": ["CPUExecutionProvider"],
            "OptimizeModel": True,
            "QuantizeBias": False,
            "PrintSummary": True,
            "IgnoreWarnings": True,
        },
    )

    started = time.perf_counter()
    try:
        quantizer = quark_onnx.ModelQuantizer(config)
        quantizer.quantize_model(
            model_input=str(args.input_onnx),
            model_output=str(raw_output),
            calibration_data_reader=reader,
        )
        quantize_seconds = time.perf_counter() - started
        if not raw_output.is_file():
            raise RuntimeError(f"Quark did not create output ONNX: {raw_output}")

        # TensorRT and MIGraphX accept standard INT8 Q/DQ layers, but Conv bias
        # is required to be floating point.  Quark can emit an INT32 bias DQ
        # pair even when bias quantization is disabled; restore those small
        # tensors exactly as the production QDQ normalizer does.
        quantized_model = onnx.load(str(raw_output))
        _restore_qdq_conv_biases(quantized_model, external_data_dir=raw_output.parent)
        save_onnx_model(quantized_model, raw_output)

        raw_summary = validate_prequantized_qdq_onnx(raw_output)
        raw_summary.pop("path", None)
        migraphx_output = args.migraphx_output_onnx.resolve() if args.migraphx_output_onnx else None
        if migraphx_output is not None:
            save_onnx_model(quantized_model, migraphx_output)
            validate_prequantized_qdq_onnx(migraphx_output)
        if args.skip_fp16_lowering:
            shutil.copy2(raw_output, output)
            raw_sidecar = raw_output.with_name(raw_output.name + ".data")
            if raw_sidecar.is_file():
                shutil.copy2(raw_sidecar, output.with_name(output.name + ".data"))
        else:
            lower_onnx_float_ops_to_fp16(raw_output, output)
        final_summary = validate_prequantized_qdq_onnx(output)
        final_summary.pop("path", None)
    finally:
        _remove_onnx(raw_output)

    report = {
        "quark_version": getattr(quark, "__version__", "unknown"),
        "onnx_version": getattr(onnx, "__version__", "unknown"),
        "input_onnx": args.input_onnx.name,
        "output_onnx": output.name,
        "calibration_samples": len(samples),
        "excluded_nodes": excluded_nodes,
        "quantize_seconds": quantize_seconds,
        "output_bytes": _output_bytes(output),
        "migraphx_output_onnx": migraphx_output.name if migraphx_output is not None else None,
        "migraphx_output_bytes": (
            _output_bytes(migraphx_output) if migraphx_output is not None else None
        ),
        "raw_qdq_summary": raw_summary,
        "final_qdq_summary": final_summary,
        "fp16_lowering": not args.skip_fp16_lowering,
        "config": {
            "activation": "per-tensor symmetric INT8",
            "weight": f"per-{args.weight_granularity} symmetric INT8",
            "calibration": "LayerwisePercentile",
            "ops": ["Conv", "MatMul", "Gemm"],
            "force_quantize_no_input_check": True,
        },
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
