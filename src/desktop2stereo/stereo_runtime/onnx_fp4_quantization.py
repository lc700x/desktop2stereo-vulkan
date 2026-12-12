"""Native FP4/INT4 ONNX quantization adapters.

Only formats with a real GPU backend path are exposed. TensorRT supports FP4 and
INT4 layer precision flags, but quantized ONNX inputs must contain explicit Q/DQ
nodes. This module delegates INT4 Q/DQ generation to NVIDIA ModelOpt and keeps
host work limited to quantization/setup.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .precision import PrecisionMode
from .progress import activity_progress


class QuantizationUnavailableError(RuntimeError):
    """Raised when a native quantizer is unavailable for one precision."""


_PROTOBUF_EXTERNAL_DATA_THRESHOLD = 1_800_000_000


def _model_needs_external_data(model: Any) -> bool:
    total_bytes = sum(
        len(tensor.raw_data)
        for tensor in model.graph.initializer
    )
    return total_bytes >= _PROTOBUF_EXTERNAL_DATA_THRESHOLD


def modelopt_available() -> bool:
    return importlib.util.find_spec("modelopt") is not None and importlib.util.find_spec(
        "onnx_graphsurgeon"
    ) is not None


def quantization_available(precision: PrecisionMode) -> tuple[bool, str]:
    if precision == "int4":
        if not modelopt_available():
            return False, "INT4 requires nvidia-modelopt with ONNX extras."
        return True, "ModelOpt INT4 Q/DQ generation is available."
    if precision == "nvfp4":
        try:
            from modelopt.onnx.export.nvfp4_exporter import NVFP4QuantExporter  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - optional ModelOpt runtime probe
            return False, f"NVFP4 requires ModelOpt NVFP4 ONNX export support: {type(exc).__name__}: {exc}"
        return True, "ModelOpt NVFP4 weight-quantization export is available."
    if precision == "mxfp4":
        try:
            import onnx  # noqa: F401
            from modelopt.torch.quantization.qtensor import NVFP4QTensor  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - optional ONNX/ModelOpt runtime probe
            return False, f"MXFP4 requires ONNX float4 and ModelOpt E2M1 utilities: {type(exc).__name__}: {exc}"
        try:
            import tensorrt as trt

            major = int(str(trt.__version__).split(".", 1)[0])
        except Exception:  # noqa: BLE001 - non-NVIDIA environments do not expose TensorRT
            return False, "MXFP4 requires a TensorRT runtime that imports E8M0 block scales."
        if major <= 10:
            return False, (
                "TensorRT 10.x OnnxParser cannot import FLOAT8E8M0 block scales; "
                "MXFP4 stays hidden until a runtime with MXFP4 ONNX support is installed."
            )
        return True, "Native MXFP4 ONNX weight-quantization export is available."
    return False, f"{precision.upper()} is not an FP4-family quantization mode."


def _weight_candidates(model: Any) -> list[tuple[Any, int, Any]]:
    """Return (consumer node, input index, initializer) weight candidates.

    TensorRT FP4 is currently used as a weight-only path.  Only static matrix
    weights whose last dimension is block-aligned are converted; activations,
    attention math, normalization, and decoder outputs stay FP16.
    """

    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    candidates: list[tuple[Any, int, Any]] = []
    for node in model.graph.node:
        if node.op_type not in {"MatMul", "Gemm"}:
            continue
        if len(node.input) < 2:
            continue
        weight = initializers.get(node.input[1])
        if weight is None or len(weight.dims) != 2:
            continue
        candidates.append((node, 1, weight))
    return candidates


def _save_model(model: Any, target: Path) -> None:
    import onnx

    from .migraphx_quantization import remove_onnx_with_external_data

    target.parent.mkdir(parents=True, exist_ok=True)
    external_data = _model_needs_external_data(model)
    remove_onnx_with_external_data(target)
    if external_data:
        onnx.save_model(
            model,
            str(target),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=target.name + ".data",
            size_threshold=0,
        )
    else:
        onnx.save(model, str(target))


def quantize_onnx_nvfp4(source_onnx: str | Path, output_onnx: str | Path) -> Path:
    """Generate TensorRT NVFP4 weight Q/DQ from an FP16/FP32 ONNX graph."""

    available, reason = quantization_available("nvfp4")
    if not available:
        raise QuantizationUnavailableError(reason)
    import onnx
    from modelopt.onnx.export.nvfp4_exporter import NVFP4QuantExporter

    source = Path(source_onnx)
    target = Path(output_onnx)
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    model = onnx.load(str(source))
    candidates = [
        item for item in _weight_candidates(model)
        if int(item[2].dims[-1]) % 16 == 0
    ]
    if not candidates:
        raise QuantizationUnavailableError(
            "NVFP4 found no block-aligned static MatMul/Gemm weights in the ONNX graph."
        )
    for node, weight_index, weight in candidates:
        output_name = f"{weight.name}__nvfp4_qdq"
        model.graph.node.append(
            onnx.helper.make_node(
                "TRT_FP4QDQ",
                inputs=[weight.name],
                outputs=[output_name],
                name=f"{weight.name}__nvfp4_qdq_node",
                block_size=16,
            )
        )
        model.graph.value_info.append(
            onnx.helper.make_tensor_value_info(
                output_name,
                onnx.TensorProto.FLOAT,
                [int(dim) for dim in weight.dims],
            )
        )
        node.input[weight_index] = output_name
    model = NVFP4QuantExporter.process_model(model)
    _save_model(model, target)
    return target


def _encode_mxfp4_scale_block(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode one E2M1 block with an E8M0 scale."""

    amax = float(np.max(np.abs(block)))
    if amax == 0.0:
        exponent = np.int32(0)
        scale = np.float32(1.0)
    else:
        exponent = np.int32(np.ceil(np.log2(amax / 6.0)))
        exponent = np.clip(exponent, -127, 127)
        scale = np.float32(2.0**int(exponent))
    encoded = np.uint8(int(exponent) + 127)
    return scale, encoded


def quantize_onnx_mxfp4(source_onnx: str | Path, output_onnx: str | Path) -> Path:
    """Generate native MXFP4 weight Q/DQ (E2M1 weights, E8M0 block scales)."""

    available, reason = quantization_available("mxfp4")
    if not available:
        raise QuantizationUnavailableError(reason)
    import onnx
    from modelopt.onnx.export.nvfp4_exporter import _cast_fp4

    source = Path(source_onnx)
    target = Path(output_onnx)
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    model = onnx.load(str(source))
    candidates = [
        item for item in _weight_candidates(model)
        if int(item[2].dims[-1]) % 32 == 0
    ]
    if not candidates:
        raise QuantizationUnavailableError(
            "MXFP4 found no block-aligned static MatMul/Gemm weights in the ONNX graph."
        )
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    for node, weight_index, weight in candidates:
        value = onnx.numpy_helper.to_array(weight).astype(np.float32, copy=False)
        rows, columns = value.shape
        block_count = columns // 32
        blocks = value.reshape(rows, block_count, 32)
        scales = np.empty((rows, block_count), dtype=np.float32)
        encoded = np.empty((rows, block_count), dtype=np.uint8)
        for row in range(rows):
            for block_index in range(block_count):
                scale, scale_byte = _encode_mxfp4_scale_block(blocks[row, block_index])
                scales[row, block_index] = scale
                encoded[row, block_index] = scale_byte
        normalized = blocks / scales[:, :, None]
        packed = _cast_fp4(normalized.reshape(-1))
        packed_name = f"{weight.name}__mxfp4"
        scale_name = f"{weight.name}__mxfp4_e8m0_scale"
        dequant_name = f"{weight.name}__mxfp4_dequant"
        if packed_name in initializer_names or scale_name in initializer_names:
            raise QuantizationUnavailableError(f"MXFP4 name collision for weight {weight.name}")
        model.graph.initializer.extend(
            [
                onnx.helper.make_tensor(
                    name=packed_name,
                    data_type=onnx.TensorProto.FLOAT4E2M1,
                    dims=list(weight.dims),
                    vals=packed.tobytes(),
                    raw=True,
                ),
                onnx.helper.make_tensor(
                    name=scale_name,
                    data_type=onnx.TensorProto.FLOAT8E8M0,
                    dims=[rows, block_count],
                    vals=encoded.tobytes(),
                    raw=True,
                ),
            ]
        )
        model.graph.node.append(
            onnx.helper.make_node(
                "DequantizeLinear",
                inputs=[packed_name, scale_name],
                outputs=[dequant_name],
                name=f"{weight.name}__mxfp4_dequant_node",
                axis=-1,
                block_size=32,
            )
        )
        node.input[weight_index] = dequant_name
    # FP4 block quantization is specified by opset 23.
    for opset in model.opset_import:
        if opset.domain in {"", "ai.onnx"}:
            opset.version = max(opset.version, 23)
    _save_model(model, target)
    return target



def quantize_onnx_int4(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: Sequence[torch.Tensor],
) -> Path:
    """Generate a TensorRT-friendly INT4 W4A16 Q/DQ ONNX graph."""

    available, reason = quantization_available("int4")
    if not available:
        raise QuantizationUnavailableError(reason)
    if not calibration_data:
        raise ValueError("INT4 quantization requires calibration data")

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    from .migraphx_quantization import remove_onnx_with_external_data

    remove_onnx_with_external_data(target)
    arrays = [
        sample.detach().cpu().numpy().astype("float32", copy=False)
        for sample in calibration_data
    ]
    try:
        import onnx

        calibration_model = onnx.load(str(source))
        input_names = [value.name for value in calibration_model.graph.input]
        dense_names = [
            node.name
            for node in calibration_model.graph.node
            if node.op_type in {"MatMul", "Gemm"} and node.name
        ]
        # InfiniDepth's attention and output heads are sensitive to 4-bit
        # weight error. Keep only alternating MLP down-projection matrices in
        # INT4 and leave attention, projections, and depth output MatMuls in FP16.
        mlp_names = [name for name in dense_names if "/mlp/" in name.casefold()]
        if mlp_names:
            import re

            selected_mlp = []
            for name in mlp_names:
                match = re.search(r"/blocks\.(\d+)/mlp/w2/", name.casefold())
                if match and int(match.group(1)) % 2 == 0:
                    selected_mlp.append(name)
            selected_set = set(selected_mlp)
            nodes_to_exclude = [name for name in dense_names if name not in selected_set]
        else:
            nodes_to_exclude = []
    except Exception as exc:
        raise QuantizationUnavailableError(
            f"Unable to inspect ONNX input names for calibration: {type(exc).__name__}: {exc}"
        ) from exc
    if len(input_names) != 1:
        raise QuantizationUnavailableError(
            f"INT4 Q/DQ calibration currently requires one ONNX image input; found {len(input_names)}"
        )
    calibration_tensor = np.concatenate(arrays, axis=0)
    calibration = {input_names[0]: calibration_tensor}
    try:
        from modelopt.onnx.quantization import quantize
    except Exception as exc:
        raise QuantizationUnavailableError(
            f"ModelOpt ONNX quantization is unavailable: {type(exc).__name__}: {exc}"
        ) from exc
    with activity_progress(f"Generating TensorRT INT4 Q/DQ graph: {target.name}"):
        quantize(
            str(source),
            quantize_mode="int4",
            calibration_data=calibration,
            calibration_method="rtn_dq",
            calibration_eps=["cuda:0"],
            block_size=-1,
            nodes_to_exclude=nodes_to_exclude,
            output_path=str(target),
            high_precision_dtype="fp16",
            dq_only=False,
            simplify=False,
            keep_intermediate_files=False,
            log_level="WARNING",
        )
    if not target.is_file():
        raise QuantizationUnavailableError(
            f"ModelOpt did not create the expected INT4 ONNX artifact: {target}"
        )
    return target


def prepare_quantized_onnx(
    precision: PrecisionMode,
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: Sequence[torch.Tensor],
) -> Path:
    if precision == "int4":
        return quantize_onnx_int4(
            source_onnx,
            output_onnx,
            calibration_data=calibration_data,
        )
    if precision == "nvfp4":
        return quantize_onnx_nvfp4(source_onnx, output_onnx)
    if precision == "mxfp4":
        return quantize_onnx_mxfp4(source_onnx, output_onnx)
    available, reason = quantization_available(precision)
    if not available:
        raise QuantizationUnavailableError(reason)
    raise QuantizationUnavailableError(f"No ONNX quantizer is registered for {precision.upper()}")
