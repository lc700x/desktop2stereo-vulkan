"""Explicit FP8 Q/DQ quantization for the NVIDIA TensorRT path.

The TensorRT FP8 builder flag alone is not enough to turn a floating-point
ONNX graph into an FP8 graph. TensorRT needs explicit QuantizeLinear and
DequantizeLinear nodes so it can fuse FP8 kernels. This module produces that
graph with ModelOpt and keeps quantization calibration on the GPU. The runtime
still fails closed if the optional ModelOpt/ONNX support is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .progress import activity_progress


class FP8QuantizationUnavailableError(RuntimeError):
    """Raised when explicit FP8 Q/DQ generation cannot run."""


_FP8_PRECISION = "fp8"


def quantization_available(precision: str = _FP8_PRECISION) -> tuple[bool, str]:
    """Return whether explicit FP8 ONNX quantization is available."""

    if precision != _FP8_PRECISION:
        return False, f"{precision.upper()} is not an FP8 quantization mode."
    try:
        import importlib.util

        if importlib.util.find_spec("modelopt") is None:
            return False, "FP8 requires nvidia-modelopt with ONNX quantization extras."
        from modelopt.onnx.quantization import quantize  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - optional ModelOpt runtime probe
        return False, f"FP8 ModelOpt ONNX quantization is unavailable: {type(exc).__name__}: {exc}"
    return True, "ModelOpt FP8 Q/DQ generation is available."


def _sanitize_qdq_axes(model: object) -> int:
    """Force an explicit axis 0 on per-tensor Q/DQ nodes.

    ModelOpt can emit ``axis=1`` on a scalar scale for DA3 graphs. ONNX treats
    a scalar scale as per-tensor quantization, but TensorRT validates the
    scalar as rank 0 and rejects the node because axis 1 is out of range.
    Removing the attribute is not sufficient: opset 19 defaults axis to 1.
    Per-channel scales keep their axis unchanged.
    """

    import onnx

    scale_dims: dict[str, tuple[int, ...]] = {}
    for initializer in model.graph.initializer:
        scale_dims[str(initializer.name)] = tuple(int(value) for value in initializer.dims)
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name == "value" and attribute.HasField("t"):
                scale_dims[str(node.output[0])] = tuple(int(value) for value in attribute.t.dims)

    changed = 0
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"} or len(node.input) < 2:
            continue
        dims = scale_dims.get(str(node.input[1]))
        if dims is None or int(np.prod(dims, dtype=np.int64)) != 1:
            continue
        current_axis = next(
            (int(onnx.helper.get_attribute_value(attribute)) for attribute in node.attribute if attribute.name == "axis"),
            None,
        )
        if current_axis == 0:
            continue
        kept = [attribute for attribute in node.attribute if attribute.name != "axis"]
        del node.attribute[:]
        node.attribute.extend(kept)
        node.attribute.extend([onnx.helper.make_attribute("axis", 0)])
        changed += 1
    return changed


def _sanitize_quantized_qdq_axes(path: Path, *, use_external_data: bool) -> None:
    """Rewrite invalid scalar Q/DQ axes in a quantized ONNX artifact."""

    import onnx

    model = onnx.load(str(path), load_external_data=use_external_data)
    if not _sanitize_qdq_axes(model):
        return
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=use_external_data,
        all_tensors_to_one_file=True,
        location=f"{path.name}.data",
        size_threshold=1024,
    )


def _calibration_payload(
    source: Path,
    calibration_data: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> tuple[str, dict[str, np.ndarray]]:
    if not calibration_data:
        raise FP8QuantizationUnavailableError(
            "FP8 TensorRT builds require calibration data so Q/DQ ranges are GPU-valid."
        )
    try:
        import onnx

        model = onnx.load(str(source), load_external_data=False)
    except Exception as exc:
        raise FP8QuantizationUnavailableError(
            f"Unable to load FP8 ONNX source: {type(exc).__name__}: {exc}"
        ) from exc
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        names = [str(getattr(item, "name", "")) for item in inputs]
        raise FP8QuantizationUnavailableError(
            "FP8 quantization currently requires one ONNX image input; "
            f"found {names}"
        )
    input_name = str(inputs[0].name)
    arrays = [
        sample.detach().cpu().numpy().astype("float32", copy=False)
        for sample in calibration_data
    ]
    if not arrays:
        raise FP8QuantizationUnavailableError("FP8 calibration produced no input samples.")
    return input_name, {input_name: np.concatenate(arrays, axis=0)}


def quantize_onnx_fp8(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> Path:
    """Create a TensorRT-compatible FP8 Q/DQ ONNX graph."""
    available, reason = quantization_available()
    if not available:
        raise FP8QuantizationUnavailableError(reason)

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")

    _input_name, calibration = _calibration_payload(source, calibration_data)
    from modelopt.onnx.quantization import quantize

    from .migraphx_quantization import remove_onnx_with_external_data

    target.parent.mkdir(parents=True, exist_ok=True)
    remove_onnx_with_external_data(target)
    use_external_data = source.stat().st_size >= 1_800_000_000
    with activity_progress(f"Generating FP8 Q/DQ graph: {target.name}"):
        quantize(
            str(source),
            quantize_mode="fp8",
            calibration_data=calibration,
            calibration_method="max",
            calibration_eps=["cuda:0"],
            output_path=str(target),
            high_precision_dtype="fp16",
            dq_only=False,
            simplify=False,
            keep_intermediate_files=False,
            use_external_data_format=use_external_data,
            log_level="WARNING",
        )
    if not target.is_file():
        raise FP8QuantizationUnavailableError(
            f"ModelOpt did not create the expected FP8 ONNX artifact: {target}"
        )
    _sanitize_quantized_qdq_axes(target, use_external_data=use_external_data)
    return target


def quantize_onnx_int8_modelopt(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> Path:
    """Create a full-graph INT8 Q/DQ graph with ModelOpt.

    This is the TensorRT pure-INT8 attempt. Unsupported operators remain in
    FP16 at the graph boundary, while every ModelOpt-supported Conv/MatMul
    layer is calibrated as INT8. Runtime validation decides whether the result
    is safe; only then may the provider step down to FP8 or FP16.
    """

    try:
        from modelopt.onnx.quantization import quantize
    except Exception as exc:
        raise FP8QuantizationUnavailableError(
            f"INT8 ModelOpt ONNX quantization is unavailable: {type(exc).__name__}: {exc}"
        ) from exc

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")

    _input_name, calibration = _calibration_payload(source, calibration_data)
    from .migraphx_quantization import remove_onnx_with_external_data

    target.parent.mkdir(parents=True, exist_ok=True)
    remove_onnx_with_external_data(target)
    use_external_data = source.stat().st_size >= 1_800_000_000
    with activity_progress(f"Generating full INT8 Q/DQ graph: {target.name}"):
        quantize(
            str(source),
            quantize_mode="int8",
            calibration_data=calibration,
            calibration_method="max",
            calibration_eps=["cuda:0"],
            output_path=str(target),
            high_precision_dtype="fp16",
            dq_only=False,
            simplify=False,
            keep_intermediate_files=False,
            use_external_data_format=use_external_data,
            log_level="WARNING",
        )
    if not target.is_file():
        raise FP8QuantizationUnavailableError(
            f"ModelOpt did not create the expected INT8 ONNX artifact: {target}"
        )
    _sanitize_quantized_qdq_axes(target, use_external_data=use_external_data)
    return target
