"""MIGraphX-friendly ONNX quantization helpers.

MIGraphX's built-in ``quantize_int8`` calibrates every convolution and dot
input and quantizes the complete set in one pass.  That is too aggressive for
the transformer depth models used by D2S: every quantized activation shifts the
next layer's range, and the final depth map can lose its ordering even though
it remains finite.

For AMD we instead use ONNX Runtime's offline QLinear operator quantizer on
the genuinely float32 source graph. Only convolution layers are selected.
The resulting QLinearConv graph is parsed directly by MIGraphX, which preserves
a float boundary and lets MIGraphX fuse supported integer kernels while
leaving sensitive attention blocks in floating point.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from stereo_runtime.progress import activity_progress

QUANTIZABLE_CONV_OPS = ("Conv",)


class QuantizationUnavailableError(RuntimeError):
    """Raised when the optional offline quantizer cannot process a graph."""


def onnx_source_is_float32(path: str | Path) -> bool:
    """Return whether an ONNX graph is suitable as an FP32 quantization source.

    ONNX filenames alone are not trustworthy: some custom model wrappers can
    still emit autocast FP16 nodes into a file named ``model_fp32_*.onnx``.
    MIGraphX's quantizer must start from float32 weights and casts so the
    calibrated ranges describe the original graph rather than a half-precision
    approximation.
    """

    try:
        import onnx
    except Exception as exc:
        raise QuantizationUnavailableError(f"onnx is unavailable: {type(exc).__name__}: {exc}") from exc

    try:
        model = onnx.load(str(Path(path)), load_external_data=False)
    except Exception as exc:
        raise QuantizationUnavailableError(f"failed to load ONNX graph: {exc}") from exc

    half_types = {
        int(onnx.TensorProto.FLOAT16),
        int(onnx.TensorProto.BFLOAT16),
    }
    for initializer in model.graph.initializer:
        if int(initializer.data_type) in half_types:
            return False
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        for attribute in node.attribute:
            if attribute.name == "to" and int(attribute.i) in half_types:
                return False
    return True


def onnx_input_hw(path: str | Path) -> tuple[int, int]:
    """Return the static spatial input size from an ONNX graph."""

    try:
        import onnx
    except Exception as exc:
        raise QuantizationUnavailableError(f"onnx is unavailable: {type(exc).__name__}: {exc}") from exc

    model = onnx.load(str(Path(path)), load_external_data=False)
    if len(model.graph.input) != 1:
        raise QuantizationUnavailableError("ONNX graph must have exactly one input")
    dims = list(model.graph.input[0].type.tensor_type.shape.dim)
    if len(dims) < 4 or int(dims[-2].dim_value) <= 0 or int(dims[-1].dim_value) <= 0:
        raise QuantizationUnavailableError("ONNX input does not have static height and width")
    return int(dims[-2].dim_value), int(dims[-1].dim_value)


def _single_onnx_input_name(model: object) -> str:
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        names = [str(getattr(item, "name", "")) for item in inputs]
        raise QuantizationUnavailableError(
            "MIGraphX offline quantization expects one model input; "
            f"found {names}"
        )
    return str(inputs[0].name)


class _TensorCalibrationReader:
    """Small ONNX Runtime calibration reader backed by prepared tensors."""

    def __init__(self, input_name: str, samples: Sequence[torch.Tensor]) -> None:
        self._input_name = input_name
        self._samples = [sample.detach().cpu().numpy().astype(np.float32, copy=False) for sample in samples]
        self._index = 0

    def get_next(self):
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return {self._input_name: sample}

    def rewind(self) -> None:
        self._index = 0


def _import_quantizer():
    try:
        from onnxruntime.quantization import (
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except Exception as exc:
        raise QuantizationUnavailableError(
            "onnxruntime.quantization is required for AMD INT8 builds; "
            f"install onnxruntime: {type(exc).__name__}: {exc}"
        ) from exc
    return CalibrationMethod, QuantFormat, QuantType, quantize_static


def quantize_onnx_int8_for_migraphx(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: Sequence[torch.Tensor],
) -> Path:
    """Create an INT8 QLinearConv ONNX graph that MIGraphX can compile.

    The output keeps the pretrained model's float32 interface and quantizes
    only convolution operators. This is intentionally conservative: attention
    and normalization stay in float precision, while the depth head still
    receives integer convolution kernels.
    """

    if not calibration_data:
        raise ValueError("INT8 MIGraphX quantization requires calibration data")

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    if not onnx_source_is_float32(source):
        raise QuantizationUnavailableError(
            f"INT8 MIGraphX source is not a genuinely float32 ONNX graph: {source}"
        )

    import onnx

    model = onnx.load(str(source), load_external_data=False)
    # ONNX 1.22 emits IR v13 metadata by default, while the current CPU ONNX
    # Runtime quantization calibrator accepts up to IR v11.  The graph uses no
    # IR v12+ features in these exports, so lowering the wrapper metadata is
    # safe and keeps the build dependency compatible with onnx==1.22.0.
    model.ir_version = min(int(model.ir_version), 11)
    selected_ops = [
        op_type
        for op_type in QUANTIZABLE_CONV_OPS
        if any(node.op_type == op_type for node in model.graph.node)
    ]
    if not selected_ops:
        raise QuantizationUnavailableError(
            "INT8 MIGraphX requires at least one Conv node"
        )

    input_name = _single_onnx_input_name(model)
    reader = _TensorCalibrationReader(input_name, calibration_data)
    CalibrationMethod, QuantFormat, QuantType, quantize_static = _import_quantizer()

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with activity_progress(f"Quantizing MIGraphX INT8 QLinear graph: {target.name}"):
        quantize_static(
            model,
            str(temporary),
            reader,
            quant_format=QuantFormat.QOperator,
            per_channel=False,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=selected_ops,
            # Keep very small activation ranges representable on the depth
            # head's near-zero response instead of collapsing them to zero.
            extra_options={"MinimumRealRange": 1.0e-5},
        )
    temporary.replace(target)
    return target
